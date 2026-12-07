#!/usr/bin/env python3
"""Reviewer comment 2: the tissue-matching effect, tested properly.

The published version compared three *separate* confidence intervals, which is
the same mistake that was already corrected for the model-vs-model comparison.
All three readouts score the identical 600 variants, so the difference should be
resampled directly.

Also reports the track-count check: brain carries more tracks than the matched
readout and liver carries far fewer, so if track count drove the effect the
ordering would follow it. Run with --subsample to equalise track counts, which
requires re-scoring on Modal first (see the note printed at the end).

    python 01_tissue_paired.py [--repo DIR] [--boot 10000]
"""
import pathlib, argparse, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

TISSUES = [("Lymphoblastoid (matched)", "g9_baseline_enformer.csv",       32),
           ("Brain (mismatched)",       "g9_baseline_enformer_brain.csv", 43),
           ("Liver (mismatched)",       "g9_baseline_enformer_liver.csv",  8)]
COL = "enformer_signed_delta"


def load(repo):
    items = pd.read_csv(os.path.join(repo, "g9_items.csv")).set_index("item_id")
    y = (items["truth"] == "increase").astype(int)
    scores = {}
    for name, fn, ntr in TISSUES:
        d = pd.read_csv(os.path.join(repo, "neural_baselines", fn)).set_index("item_id")
        scores[name] = (d[COL], ntr)
    return y, scores


def paired_boot(y, a, b, B, rng):
    """Bootstrap the AUROC difference on the items both predictors scored."""
    idx = y.index.intersection(a.dropna().index).intersection(b.dropna().index)
    yv, av, bv = y.loc[idx].values, a.loc[idx].values, b.loc[idx].values
    obs = roc_auc_score(yv, av) - roc_auc_score(yv, bv)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2:
            continue
        d.append(roc_auc_score(yv[i], av[i]) - roc_auc_score(yv[i], bv[i]))
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return len(idx), obs, lo, hi, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    y, scores = load(a.repo)

    print("Marginal AUROC per readout tissue")
    for name, (s, ntr) in scores.items():
        idx = y.index.intersection(s.dropna().index)
        print(f"  {name:28s} tracks={ntr:3d}  n={len(idx)}  AUROC={roc_auc_score(y.loc[idx], s.loc[idx]):.3f}")

    print(f"\nPaired bootstrap of the difference ({a.boot:,} resamples of the same variants)")
    names = [t[0] for t in TISSUES]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n, obs, lo, hi, p = paired_boot(y, scores[names[i]][0], scores[names[j]][0], a.boot, rng)
            sig = "resolved" if (lo > 0 or hi < 0) else "not resolved"
            print(f"  {names[i]} - {names[j]}")
            print(f"      n={n}  diff={obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}  {sig}")

    print("\nTrack-count check (does track count order performance?)")
    rows = sorted(((ntr, roc_auc_score(y.loc[y.index.intersection(s.dropna().index)],
                                       s.loc[y.index.intersection(s.dropna().index)]), nm)
                   for nm, (s, ntr) in scores.items()), reverse=True)
    for ntr, au, nm in rows:
        print(f"  {ntr:3d} tracks -> AUROC {au:.3f}   {nm}")
    by_tracks = [r[2] for r in rows]
    by_auroc = [r[1] for r in sorted(((roc_auc_score(y.loc[y.index.intersection(s.dropna().index)],
                                                     s.loc[y.index.intersection(s.dropna().index)]), nm)
                                      for nm, (s, ntr) in scores.items()), reverse=True)]
    print(f"  ordering by track count: {by_tracks}")
    print(f"  ordering by AUROC:       {by_auroc}")
    print("  -> track count explains the result only if these two orderings agree.")

    print("\nTo equalise track counts, re-score with a fixed number of tracks per tissue:")
    print("  modal run modal_enformer.py --evals G9 --cell-type lcl   --max-tracks 8")
    print("  modal run modal_enformer.py --evals G9 --cell-type brain --max-tracks 8")
    print("  modal run modal_enformer.py --evals G9 --cell-type liver --max-tracks 8")
    print("  (requires a --max-tracks flag on the runner; it subsets the matched track list)")


if __name__ == "__main__":
    main()
