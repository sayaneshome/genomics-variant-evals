#!/usr/bin/env python3
"""Reviewer comment 3: how do the models do on an unselected variant set?

Task 2's 600 variants were chosen into four conservation-by-effect quadrants,
which is a deliberate stress test. The natural question is what the same models
score on variants drawn without that selection. `g12_unselected_reference_items.csv`
already holds such a set; it was built and never scored.

Phase 1 reports what the unselected set contains and how it differs from the
benchmark set. Phase 2 scores any model predictions that exist for it. If none
exist, it prints the Modal commands needed to generate them.

    python 02_unselected.py [--repo DIR]
"""
import pathlib, argparse, os, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr

PREDS = [("Enformer",   "g12u_baseline_enformer.csv",   "enformer_abs_delta"),
         ("Borzoi",     "g12u_baseline_borzoi.csv",     "borzoi_abs_delta"),
         ("ChromBPNet", "g12u_baseline_chrombpnet.csv",  "chrombpnet_abs_logfc"),
         ("Evo 2",      "g12u_baseline_evo2.csv",        "evo2_abs_delta_ll")]


def describe(un, sel):
    print(f"unselected set: n={len(un)}")
    for col, label in (("phyloP", "phyloP"), ("abs_effect", "|measured effect|"),
                       ("truth", "percentile label")):
        if col in un.columns:
            q = un[col].describe()[["mean", "25%", "50%", "75%"]]
            print(f"  {label:18s} mean={q['mean']:+.3f}  quartiles "
                  f"{q['25%']:+.3f} / {q['50%']:+.3f} / {q['75%']:+.3f}")
    if sel is not None and "phyloP" in un.columns and "phyloP" in sel.columns:
        print("\nhow the selection skewed the benchmark set:")
        print(f"  phyloP      unselected mean {un.phyloP.mean():+.3f}   benchmark mean {sel.phyloP.mean():+.3f}")
        if "abs_effect" in both_cols(un, sel):
            print(f"  |effect|    unselected mean {un.abs_effect.mean():+.3f}   benchmark mean {sel.abs_effect.mean():+.3f}")
        print("  The benchmark set is bimodal by construction; the unselected set should not be.")


def both_cols(a, b):
    return set(a.columns) & set(b.columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]))
    a = ap.parse_args()

    un = pd.read_csv(os.path.join(a.repo, "g12_unselected_reference_items.csv"))
    try:
        sel = pd.read_csv(os.path.join(a.repo, "g12_items.csv"))
    except Exception:
        sel = None
    print("=" * 64); print("PHASE 1  what the unselected set is"); print("=" * 64)
    describe(un, sel)

    truth_col = "truth" if "truth" in un.columns else None
    if truth_col is None:
        print("\nNo ground-truth column in the unselected file; it is an item list only.")

    print("\n" + "=" * 64); print("PHASE 2  model scores on it"); print("=" * 64)
    found = False
    un_idx = un.set_index("item_id") if "item_id" in un.columns else un
    for name, fn, col in PREDS:
        path = os.path.join(a.repo, "neural_baselines", fn)
        if not os.path.exists(path):
            print(f"  {name:12s} no predictions yet ({fn})"); continue
        found = True
        d = pd.read_csv(path).set_index("item_id")
        idx = un_idx.index.intersection(d[col].dropna().index)
        if truth_col:
            r = spearmanr(d.loc[idx, col], un_idx.loc[idx, truth_col])
            print(f"  {name:12s} n={len(idx):4d}  rho={r.statistic:+.3f}  p={r.pvalue:.3g}")
        else:
            print(f"  {name:12s} n={len(idx):4d}  (scored, but no truth column to correlate against)")

    if not found:
        print("\nNothing scored yet. Generate predictions first:")
        print("  modal run modal_enformer.py   --evals G12U")
        print("  modal run modal_borzoi.py     --evals G12U")
        print("  modal run modal_chrombpnet.py --evals G12U")
        print("  modal run modal_evo2.py       --evals G12U")
        print("\n(G12U is not yet a registered eval code. Add the unselected file to the")
        print(" item loader and to GENOME_BY_EVAL in common.py as hg38, then re-run.)")
    print("\nCompare whatever comes out against the benchmark figures:")
    print("  concordant half  Enformer +0.470  Borzoi +0.437  ChromBPNet +0.369  Evo 2 +0.048")
    print("  adversarial half Enformer +0.156  Borzoi +0.148  ChromBPNet +0.156  Evo 2 -0.082")
    print("  A natural set should land between the two halves if the quadrants are")
    print("  doing what they were designed to do.")


if __name__ == "__main__":
    main()
