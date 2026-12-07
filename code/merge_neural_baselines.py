"""
Merge neural-specialist scores back into the eval programme and rescore.

    python merge_neural_baselines.py

Run it from the project directory. Defaults assume the flat layout in which the
item CSVs, eval_harness.py and this script all sit side by side, specialist
outputs land in ./neural_baselines/, and results are written to
./neural_comparison/. Override with --items-dir / --baselines-dir / --out.

Reads whatever `neural_baselines/g*_baseline_{borzoi,evo2,spliceai,alphagenome}.csv`
files exist, scores each specialist on the SAME rows the LLM was scored on, and
writes:

  neural_comparison/neural_scores.json   per-eval specialist metrics
  neural_comparison/comparison.csv       one row per (eval, predictor)

The metric for each eval matches the one the LLM was scored with, so the two are
directly comparable. Metric choices are driven by the truth encoding that was
actually built:

  G3  categorical tissue      -> top-1 accuracy
  G4  continuous activity     -> Spearman WITHIN series (units differ across series)
  G5  binary pathogenic       -> AUROC
  G6  3-class + truth_moved   -> AUROC on "will it move at all"
  G7  categorical gene        -> top-1 accuracy
  G8  categorical TF          -> top-1 / top-5 accuracy
  G9  binary increase/decrease-> accuracy and AUROC on the signed delta
  G10 ordinal decile          -> Spearman (and the named/anonymised arm gap)
  G11 categorical gene        -> top-1 accuracy
  G12 continuous |effect|     -> Spearman, overall and per quadrant
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import eval_harness as H  # noqa: E402


def _spearman_within(df, group, x, y):
    """Fisher-z weighted mean of within-group Spearman - never pool raw units."""
    rows = []
    for g, sub in df.groupby(group):
        s = H.spearman_ci(sub[x], sub[y])
        if s["value"] is not None:
            rows.append((g, s["n"], s["value"], s["p"]))
    if not rows:
        return {"metric": "spearman_within", "n": 0, "value": None,
                "ci": [None, None], "p": None, "groups": {}}
    ns = np.array([r[1] for r in rows], float)
    rs = np.clip(np.array([r[2] for r in rows], float), -0.999, 0.999)
    z = np.arctanh(rs)
    w = np.maximum(ns - 3, 1)
    zbar = float(np.sum(w * z) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    return {"metric": "spearman_within", "n": int(ns.sum()),
            "value": float(np.tanh(zbar)),
            "ci": [float(np.tanh(zbar - 1.96 * se)), float(np.tanh(zbar + 1.96 * se))],
            "p": None,
            "groups": {str(r[0]): {"n": r[1], "rho": r[2], "p": r[3]} for r in rows}}




def _suffix_col(df, suffix):
    """Find a column ending in `suffix`, e.g. any <model>_abs_delta_ll.

    The DNA foundation models (evo2, hyenadna, caduceus, dnabert2) all emit the
    same quantities under their own prefix. Hardcoding `evo2_*` silently
    skipped every other one - the same bug class that dropped Borzoi-prefixed
    columns for Enformer and ChromBPNet.
    """
    for c in df.columns:
        if c.endswith(suffix):
            return c
    return None


def _pc(df, suffix):
    """Resolve a predictor-prefixed column, e.g. borzoi_pred_tf / enformer_pred_tf.

    The scorers used to hardcode `borzoi_*`, which silently skipped every other
    predictor emitting the same quantity under its own prefix.
    """
    for pref in ("borzoi", "enformer", "chrombpnet", "evo2", "ag"):
        c = f"{pref}_{suffix}"
        if c in df:
            return c
    return f"borzoi_{suffix}"


def score_one(gcode, items, base, predictor):
    """Return a list of metric dicts for one specialist on one eval."""
    out = []
    # The item set is authoritative for any column both tables carry (e.g. G10's
    # `arm`), so drop the duplicates from the specialist file before merging -
    # otherwise pandas suffixes them to arm_x/arm_y and the scorers miss them.
    dup = [c for c in base.columns if c != "item_id" and c in items.columns]
    d = items.merge(base.drop(columns=dup), on="item_id", how="inner")
    if not len(d):
        return out

    def add(name, m, extra=None):
        m = dict(m)
        m["slice_name"] = name
        if extra:
            m.update(extra)
        out.append(m)

    if gcode == "G3" and ("borzoi_pred_tissue" in d or "enformer_pred_tissue" in d):
        ok = d[_pc(d,"pred_tissue")].notna()
        add("top1", H.accuracy_ci(
            (d.loc[ok, _pc(d, "pred_tissue")] == d.loc[ok, "truth"]).tolist(),
            baseline_rate=1.0 / max(1, d["truth"].nunique())))

    elif gcode == "G4" and _suffix_col(d, "_ll") is not None:
        c = _suffix_col(d, "_ll")
        add("within_series", _spearman_within(d.dropna(subset=[c]),
                                              "series_id", c, "truth"))

    elif gcode == "G5":
        col = ("spliceai_delta_score" if "spliceai_delta_score" in d
               # Pangolin uses the same +/-50 bp gain/loss convention, so its
               # delta score is directly comparable to SpliceAI's.
               else "pangolin_delta_score" if "pangolin_delta_score" in d
               else "evo2_abs_delta_ll" if "evo2_abs_delta_ll" in d
               else "ag_abs_delta" if "ag_abs_delta" in d
               else _suffix_col(d, "_abs_delta_ll"))
        if col:
            s = d.dropna(subset=[col])
            add(f"auroc[{col}]", H.auroc_ci(s["truth"].astype(int), s[col]))

    elif gcode == "G6":
        col = ("spliceai_delta_score" if "spliceai_delta_score" in d
               # Pangolin uses the same +/-50 bp gain/loss convention, so its
               # delta score is directly comparable to SpliceAI's.
               else "pangolin_delta_score" if "pangolin_delta_score" in d
               else "evo2_abs_delta_ll" if "evo2_abs_delta_ll" in d
               else "ag_abs_delta" if "ag_abs_delta" in d
               else _suffix_col(d, "_abs_delta_ll"))
        if col and "truth_moved" in d:
            s = d.dropna(subset=[col])
            add(f"auroc_moved[{col}]",
                H.auroc_ci(s["truth_moved"].astype(int), s[col]))

    elif gcode in ("G7", "G11") and ("borzoi_pred_gene" in d or "enformer_pred_gene" in d):
        s = d[d[_pc(d,"pred_gene")].notna()]
        n_cand = (s["n_candidates"] if "n_candidates" in s else s.get("n_cand"))
        chance = float(np.mean(1.0 / np.maximum(n_cand, 1))) if n_cand is not None else None
        add("top1", H.accuracy_ci((s[_pc(s,"pred_gene")] == s["truth"]).tolist(),
                                  baseline_rate=chance))

    elif gcode == "G8" and ("borzoi_pred_tf" in d or "enformer_pred_tf" in d):
        s = d[d[_pc(d,"pred_tf")].notna()]
        add("top1", H.accuracy_ci((s[_pc(s,"pred_tf")] == s["truth"]).tolist()))
        if _pc(s,"pred_tf_top5") in s:
            hit = [str(t) in str(v).split("|")
                   for t, v in zip(s["truth"], s[_pc(s,"pred_tf_top5")])]
            add("top5", H.accuracy_ci(hit))
        for tier, sub in s.groupby("truth_tier"):
            add(f"top1[{tier}]", H.accuracy_ci(
                (sub[_pc(sub, "pred_tf")] == sub["truth"]).tolist()))

    elif gcode == "G9":
        dcol = ("borzoi_pred_direction" if "borzoi_pred_direction" in d
                else "enformer_pred_direction" if "enformer_pred_direction" in d
                else "chrombpnet_pred_direction" if "chrombpnet_pred_direction" in d
                else None)
        if dcol:
            s = d[d[dcol].notna()]
            add("accuracy", H.accuracy_ci(
                (s[dcol] == s["truth"]).tolist(),
                baseline_rate=0.5))
        col = ("borzoi_signed_delta" if "borzoi_signed_delta" in d
               else "enformer_signed_delta" if "enformer_signed_delta" in d
               else "chrombpnet_signed_delta" if "chrombpnet_signed_delta" in d
               # AlphaGenome: prefer the DNase track delta (accessibility is
               # what G9 measures); fall back to its RNA delta.
               else "ag_dnase_signed_delta" if "ag_dnase_signed_delta" in d
               else "ag_signed_delta" if "ag_signed_delta" in d else None)
        if col:
            s = d.dropna(subset=[col])
            add(f"auroc[{col}]",
                H.auroc_ci((s["truth"] == "increase").astype(int), s[col]))

    elif gcode == "G10" and ("evo2_ll" in d or "esm2_sensitivity" in d
                             or _suffix_col(d, "_ll") is not None):
        # ESM-2 reports mutational sensitivity: HIGHER means less tolerant, and
        # truth 0 is the most-constrained decile, so a working score is
        # negatively correlated - same orientation as the phyloP control.
        col = ("evo2_ll" if "evo2_ll" in d
               else "esm2_sensitivity" if "esm2_sensitivity" in d
               else _suffix_col(d, "_ll"))
        s = d.dropna(subset=[col])
        add("overall", H.spearman_ci(s[col], s["truth"]))
        for arm, sub in s.groupby("arm"):
            add(f"arm[{arm}]", H.spearman_ci(sub[col], sub["truth"]))

    elif gcode == "G12":
        col = ("evo2_abs_delta_ll" if "evo2_abs_delta_ll" in d
               else "borzoi_abs_delta" if "borzoi_abs_delta" in d
               else "enformer_abs_delta" if "enformer_abs_delta" in d
               else "chrombpnet_abs_logfc" if "chrombpnet_abs_logfc" in d
               else "ag_abs_delta" if "ag_abs_delta" in d
               else _suffix_col(d, "_abs_delta_ll"))
        if col:
            s = d.dropna(subset=[col])
            add("overall", H.spearman_ci(s[col], s["truth"]))
            if "quadrant" in s:
                adv = s[s["quadrant"].isin(
                    ["conserved_but_tolerated", "unconserved_but_damaging"])]
                con = s[s["quadrant"].isin(
                    ["conserved_and_damaging", "unconserved_and_tolerated"])]
                if len(adv) > 8:
                    add("adversarial", H.spearman_ci(adv[col], adv["truth"]))
                if len(con) > 8:
                    add("concordant", H.spearman_ci(con[col], con["truth"]))

    for m in out:
        m["predictor"] = predictor
        m["eval"] = gcode
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-dir", default=HERE,
                    help="directory holding g*_items.csv (default: this script's directory)")
    ap.add_argument("--baselines-dir", default="neural_baselines")
    ap.add_argument("--out", default="neural_comparison")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    all_metrics = []
    for path in sorted(glob.glob(os.path.join(args.baselines_dir, "g*_baseline_*.csv"))):
        fn = os.path.basename(path)
        gcode, predictor = fn.split("_baseline_")[0].upper(), fn.split("_baseline_")[1][:-4]
        ip = os.path.join(args.items_dir, f"{gcode.lower()}_items.csv")
        if not os.path.exists(ip):
            print(f"[skip] {fn}: no item set at {ip}")
            continue
        items = pd.read_csv(ip)
        base = pd.read_csv(path)
        ms = score_one(gcode, items, base, predictor)
        if not ms:
            print(f"[skip] {fn}: no scorer matched its columns "
                  f"({list(base.columns)[:6]} ...)")
        for m in ms:
            print(f"{gcode:4s} {predictor:12s} {m['slice_name']:28s} "
                  f"{m['metric']:16s} n={m['n']:5d} "
                  f"value={m['value']}")
        all_metrics.extend(ms)

    if not all_metrics:
        print("nothing scored - are there files in "
              f"{args.baselines_dir}/ named g*_baseline_*.csv ?")
        return

    with open(os.path.join(args.out, "neural_scores.json"), "w") as fh:
        json.dump(all_metrics, fh, indent=1, default=str)
    df = pd.DataFrame([{k: v for k, v in m.items() if k != "groups"}
                       for m in all_metrics])
    df.to_csv(os.path.join(args.out, "comparison.csv"), index=False)
    print(f"\nwrote {args.out}/neural_scores.json and comparison.csv "
          f"({len(df)} metric rows)")


if __name__ == "__main__":
    main()
