#!/usr/bin/env python3
"""Reviewer comment 1: can training/test overlap be ruled out?

It cannot be ruled out by assertion, only by checking which chromosomes each
model held out and recomputing the score on those alone. The three supervised
models publish their splits:

  ChromBPNet  the ENCODE bundle ships five folds, each a JSON naming the
              train / valid / test chromosomes. Fold 0's test set is the
              conventional choice.
  Enformer    Basenji-style split over fixed genomic intervals rather than
              whole chromosomes, published as sequences_human.bed.
  Borzoi      same framework, four cross-validation folds.

Supply whichever spec you have via --folds (a JSON of {model: {"test": [chr...]}})
and this recomputes each model's AUROC on held-out chromosomes only, next to the
full-set figure. A drop would indicate the headline benefits from seen loci; no
drop is the result worth publishing.

    python 03_holdout_audit.py --folds folds.json [--repo DIR]

Example folds.json:
  {"ChromBPNet": {"test": ["chr1","chr3","chr6"]},
   "Enformer":   {"test": ["chr11","chr12","chr13","chr14","chr15"]},
   "Borzoi":     {"test": ["chr11","chr12","chr13","chr14","chr15"]}}
"""
import pathlib, argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

MODELS = [("ChromBPNet", "g9_baseline_chrombpnet.csv", "chrombpnet_signed_delta"),
          ("Borzoi",     "g9_baseline_borzoi.csv",     "borzoi_signed_delta"),
          ("Enformer",   "g9_baseline_enformer.csv",   "enformer_signed_delta")]


def boot_ci(y, s, rng, B=4000):
    y, s = np.asarray(y), np.asarray(s); out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--folds", help="JSON mapping model -> {'test': [chromosomes]}")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    items = pd.read_csv(os.path.join(a.repo, "g9_items.csv")).set_index("item_id")
    y = (items["truth"] == "increase").astype(int)
    chrom = items["chrom"]
    print(f"{len(items)} variants across {chrom.nunique()} chromosomes")
    print("variants per chromosome:",
          ", ".join(f"{c}={n}" for c, n in chrom.value_counts().sort_index().items()))

    if not a.folds:
        print("\nNo --folds supplied, so only the per-chromosome breakdown is shown.")
        print("Fetch the split definitions first:")
        print("  ChromBPNet  the fold JSONs inside the ENCFF142IOR bundle already downloaded")
        print("  Enformer    https://storage.googleapis.com/basenji_barnyard/data/human/sequences.bed")
        print("  Borzoi      https://github.com/calico/borzoi  (data/sequences.bed per fold)")
        return

    folds = json.load(open(a.folds))
    print()
    for name, fn, col in MODELS:
        path = os.path.join(a.repo, "neural_baselines", fn)
        if not os.path.exists(path):
            print(f"{name}: no baseline file"); continue
        s = pd.read_csv(path).set_index("item_id")[col].dropna()
        idx = y.index.intersection(s.index)
        full = roc_auc_score(y.loc[idx], s.loc[idx])
        spec = folds.get(name)
        if not spec or "test" not in spec:
            print(f"{name:12s} full={full:.3f}   no test-chromosome list supplied")
            continue
        held = set(spec["test"])
        sub = [i for i in idx if chrom.loc[i] in held]
        if len(sub) < 30 or y.loc[sub].nunique() < 2:
            print(f"{name:12s} full={full:.3f}   only {len(sub)} held-out variants, too few to score")
            continue
        au = roc_auc_score(y.loc[sub], s.loc[sub])
        lo, hi = boot_ci(y.loc[sub], s.loc[sub], rng)
        delta = au - full
        print(f"{name:12s} full={full:.3f} (n={len(idx)})   held-out={au:.3f} "
              f"[{lo:.3f}, {hi:.3f}] (n={len(sub)})   change={delta:+.3f}")
    print("\nA held-out score close to the full-set score means the headline does not")
    print("depend on loci the model was trained on. A large drop means it does.")


if __name__ == "__main__":
    main()
