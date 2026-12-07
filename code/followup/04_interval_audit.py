#!/usr/bin/env python3
"""Reviewer comment 1, done properly: was any variant inside a training sequence?

03_holdout_audit.py assumed whole-chromosome splits. Only ChromBPNet uses those.
Enformer and Borzoi split the genome into fixed intervals, so the question is
per variant: does its position fall inside any interval the model trained on?

  Enformer  human_intervals.tsv (196,608 bp, train / valid / test), hg38.
            Genentech mirror of the Basenji2-derived Enformer split:
            https://huggingface.co/datasets/Genentech/enformer-data
  Borzoi    data/sequences_human.bed.gz, folds 0-7, hg38. All four replicates
            share test = fold3, valid = fold4 (calico/borzoi README); the rest
            is training. https://github.com/calico/borzoi
  ChromBPNet whole-chromosome folds; scored out-of-fold from per-fold
            predictions (modal_chrombpnet.py --per-fold) when available.

A variant is "never trained on" if its position lies in no training interval.
G9 is hg19 and is lifted to hg38 first; variants that fail liftover are dropped
from the subsets and counted.

    python 04_interval_audit.py --splits DIR [--repo DIR] [--boot 4000]
"""
import pathlib, argparse, gzip, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def intervals(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        df = pd.read_csv(fh, sep="\t", header=None, comment="#")
    if str(df.iloc[0, 1]) == "start":      # header row
        df = df.iloc[1:]
    df = df.iloc[:, :4]
    df.columns = ["chrom", "start", "end", "split"]
    df[["start", "end"]] = df[["start", "end"]].astype(int)
    return df


def overlaps(df, chrom, pos0):
    d = df[df.chrom == chrom]
    return set(d.split[(d.start <= pos0) & (d.end > pos0)])


def boot(fn, y, s, rng, B):
    y, s = np.asarray(y), np.asarray(s); out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        try:
            v = fn(y[i], s[i])
        except ValueError:
            continue
        if np.isfinite(v):
            out.append(v)
    return np.percentile(out, [2.5, 97.5])


def auroc(y, s):
    if len(np.unique(y)) < 2:
        raise ValueError
    return roc_auc_score(y, s)


def rho(y, s):
    return spearmanr(y, s).correlation


def report(label, fn, y, s, rng, B):
    m = s.notna() & y.notna()
    y, s = y[m], s[m]
    if len(y) < 10:
        print(f"    {label:34s} n={len(y):4d}  too few to score")
        return
    lo, hi = boot(fn, y.values, s.values, rng, B)
    print(f"    {label:34s} n={len(y):4d}  {fn(y.values, s.values):.3f}  [{lo:.3f}, {hi:.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--splits", required=True)
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    nb = os.path.join(a.repo, "neural_baselines")

    enf = intervals(os.path.join(a.splits, "enformer_human_intervals.tsv"))
    enf["train"] = enf.split == "train"
    bor = intervals(os.path.join(a.splits, "borzoi_sequences_human.bed.gz"))
    bor["train"] = ~bor.split.isin(["fold3", "fold4"])
    enf_tr, bor_tr = enf[enf.train], bor[bor.train]

    from pyliftover import LiftOver
    lo = LiftOver(os.path.join(a.splits, "hg19ToHg38.over.chain.gz"))

    # ---- G9: direction, AUROC -------------------------------------------
    g9 = pd.read_csv(os.path.join(a.repo, "g9_items.csv")).set_index("item_id")
    y9 = (g9.truth == "increase").astype(int)
    hg38 = {}
    for iid, r in g9.iterrows():
        h = lo.convert_coordinate(str(r.chrom), int(r.pos_hg19) - 1)
        hg38[iid] = (h[0][0], h[0][1]) if h else None
    failed = sum(v is None for v in hg38.values())

    def flags(tr, coords):
        return pd.Series({i: (None if c is None else bool(overlaps(tr, c[0], c[1])))
                          for i, c in coords.items()})

    print("=" * 72)
    print("G9  direction of chromatin accessibility  (AUROC, 95% bootstrap CI)")
    print("=" * 72)
    print(f"liftover hg19->hg38: {len(hg38) - failed}/{len(hg38)} ok, {failed} failed\n")
    summary = {}
    for name, tr, fn, col in [("Enformer", enf_tr, "g9_baseline_enformer.csv", "enformer_signed_delta"),
                              ("Borzoi",   bor_tr, "g9_baseline_borzoi.csv",   "borzoi_signed_delta")]:
        s = pd.read_csv(os.path.join(nb, fn)).set_index("item_id")[col].reindex(y9.index)
        f = flags(tr, hg38)
        seen, unseen = f[f == True].index, f[f == False].index
        print(f"  {name}: {len(seen)} variants inside a training interval, {len(unseen)} never trained on")
        report("all variants", auroc, y9, s, rng, a.boot)
        report("inside a training interval", auroc, y9.loc[seen], s.loc[seen], rng, a.boot)
        report("never trained on", auroc, y9.loc[unseen], s.loc[unseen], rng, a.boot)
        summary[f"G9_{name}"] = dict(n_seen=len(seen), n_unseen=len(unseen))
        print()

    pf = os.path.join(nb, "g9_baseline_chrombpnet_perfold.csv")
    sp = os.path.join(nb, "chrombpnet_fold_splits.json")
    if os.path.exists(pf) and os.path.exists(sp):
        d = pd.read_csv(pf).set_index("item_id").reindex(y9.index)
        splits = json.load(open(sp))
        test_of = {}
        for k, v in splits.items():
            fold = next((int(t[4:]) for t in k.replace(".", "/").split("/")
                         if t.startswith("fold") and t[4:].isdigit()), None)
            if fold is None:
                fold = next((int(t[5:]) for t in k.replace(".", "/").split("/")
                             if t.startswith("fold_") and t[5:].isdigit()), None)
            if isinstance(v, dict) and "test" in v and fold is not None:
                for c in v["test"]:
                    test_of[c] = fold
        print(f"  ChromBPNet: fold split files found: {sorted(splits)}")
        if not test_of:
            print("    could not find test chromosomes in the split files; skipping")
        else:
            oof = pd.Series({i: (d.at[i, f"logfc_fold{test_of[c]}"] if c in test_of else np.nan)
                             for i, c in d.chrom.items()})
            ens = d[[c for c in d.columns if c.startswith("logfc_fold")]].mean(axis=1)
            print(f"    test chromosomes per fold: "
                  + "; ".join(f"fold{f}: {','.join(sorted([c for c, x in test_of.items() if x == f], key=lambda z: (len(z), z)))}"
                              for f in sorted(set(test_of.values()))))
            report("5-fold ensemble (as published)", auroc, y9, ens, rng, a.boot)
            report("out-of-fold only (never seen)", auroc, y9, oof, rng, a.boot)
            summary["G9_ChromBPNet"] = dict(n_oof=int(oof.notna().sum()))
    else:
        print("  ChromBPNet: per-fold predictions not found; run\n"
              "    modal run modal_chrombpnet.py --evals G9 --per-fold")

    # ---- G12: magnitude, Spearman ------------------------------------------
    print()
    print("=" * 72)
    print("G12  magnitude of reporter effect  (Spearman rho, 95% bootstrap CI)")
    print("=" * 72)
    g12 = pd.read_csv(os.path.join(a.repo, "g12_items.csv")).set_index("item_id")
    y12 = g12.truth.astype(float)
    coords = {i: (str(r.chrom), int(r.pos) - 1) for i, r in g12.iterrows()}
    for name, tr, fn, col in [("Enformer", enf_tr, "g12_baseline_enformer.csv", "enformer_abs_delta"),
                              ("Borzoi",   bor_tr, "g12_baseline_borzoi.csv",   "borzoi_abs_delta")]:
        s = pd.read_csv(os.path.join(nb, fn)).set_index("item_id")[col].reindex(y12.index)
        f = flags(tr, coords)
        seen, unseen = f[f == True].index, f[f == False].index
        n_el = g12.loc[unseen, "element"].nunique() if len(unseen) else 0
        print(f"  {name}: {len(seen)} inside a training interval, {len(unseen)} never trained on "
              f"({n_el} distinct elements)")
        report("all variants", rho, y12, s, rng, a.boot)
        report("inside a training interval", rho, y12.loc[seen], s.loc[seen], rng, a.boot)
        report("never trained on", rho, y12.loc[unseen], s.loc[unseen], rng, a.boot)
        print()


if __name__ == "__main__":
    main()
