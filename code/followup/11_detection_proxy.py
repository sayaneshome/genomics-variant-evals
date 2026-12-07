#!/usr/bin/env python3
"""Detection proxy: can a predictor separate strongly replicated caQTLs from
weakly replicated ones?

Tehranchi et al. publish only significant caQTLs, so a true detection test
(effect vs no effect) cannot be built from their tables. This uses the
replication count instead: 500 caQTLs significant in >= 8 of 10 population
pools ("strong") against 500 significant in exactly 1 ("weak"), excluding
the 600 benchmark variants and thinned to >= 10 kb spacing. A weak caQTL
still has an effect, so this is graded detection, not detection proper.
Replication also depends on allele frequency and read depth, which are not
controlled here.

Predictors: ChromBPNet |logFC| (5-fold average, and out-of-fold only), and
phyloP100way at the variant (hg19).

    python 11_detection_proxy.py [--repo DIR]
"""
import pathlib, argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score


def boot(y, s, rng, B=4000):
    out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def paired(y, a, b, rng, B=10000):
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return roc_auc_score(y, a) - roc_auc_score(y, b), lo, hi, 2 * min((d <= 0).mean(), (d >= 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]))
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    it = pd.read_csv(os.path.join(a.repo, "g9d_items.csv")).set_index("item_id")
    cb = pd.read_csv(os.path.join(a.repo, "neural_baselines", "g9d_baseline_chrombpnet_perfold.csv")).set_index("item_id").reindex(it.index)
    ph = pd.read_csv(os.path.join(a.repo, "report_sources", "followup", "outputs", "g9d_phylop.csv")).set_index("item_id").reindex(it.index)
    splits = json.load(open(os.path.join(a.repo, "neural_baselines", "chrombpnet_fold_splits.json")))
    test_of = {c: int(k[5:]) for k, v in splits.items() for c in v["test"]}

    F = [f"logfc_fold{i}" for i in range(5)]
    ok = cb[F].notna().all(axis=1) & ph.phyloP100way.notna()
    print(f"items: {len(it)}  scored by both: {ok.sum()}  (strong {int(it.label[ok].sum())}, weak {int((1 - it.label[ok]).sum())})")
    it, cb, ph = it[ok], cb[ok], ph[ok]
    y = it.label.values
    M = cb[F].values
    ens = np.abs(M.mean(1))
    tf = cb.chrom.map(test_of).values
    oof = np.abs(M[np.arange(len(M)), tf.astype(int)])
    p = ph.phyloP100way.values.astype(float)

    print("\nAUROC, strong vs weak caQTL (0.5 = no separation)")
    for nm, s in [("ChromBPNet |logFC|, 5-fold average", ens),
                  ("ChromBPNet |logFC|, out-of-fold only", oof),
                  ("phyloP (conservation)", p)]:
        lo, hi = boot(y, s, rng)
        print(f"  {nm:40s} {roc_auc_score(y, s):.3f}  [{lo:.3f}, {hi:.3f}]")
    d, lo, hi, pv = paired(y, ens, p, rng)
    print(f"\npaired, ChromBPNet (average) - phyloP: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={pv:.4f}")
    print(f"\nmedian |logFC|: strong {np.median(ens[y == 1]):.3f}  weak {np.median(ens[y == 0]):.3f}")


if __name__ == "__main__":
    main()
