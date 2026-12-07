"""
Per-eval elicitation for G3-G12: prompt builders, tool schemas, extractors.

    python elicit_evals.py --audit                 # offline: leak-check only
    python elicit_evals.py --model claude-opus-5 --evals G5 --limit 20
    python elicit_evals.py --model gpt-5 --evals G3,G5,G6,G7,G8,G9,G10,G11,G12,G4

Writes `llm_rounds/<model>/g*_predictions.csv`.

Why this file had to be written
-------------------------------
The original round's `prompt_fn`/`extract_fn`/tool schemas lived in the Claude
Science notebooks and are NOT in this repository. `g*_predictions.csv` stores
only `prompt_sha1` - a 12-char hash - so the prompt TEXT is unrecoverable.
These prompts are therefore reconstructions, not the originals:

  * The OUTPUT side is faithful. Every tool schema below was derived from the
    emitted JSON keys and value domains actually present in the existing
    `g*_predictions.csv` (e.g. G5 `call` in {benign, pathogenic}; G6 `outcome`
    in {still_vus, reclassified_benign, reclassified_pathogenic}; G10 `decile`
    0-9), so extraction matches the existing columns exactly and the scorers in
    `eval_harness` keep working unchanged.
  * The INPUT side is new wording. Scores from this module are therefore NOT
    directly comparable to the original Sonnet 5 round. Re-running
    claude-sonnet-5 here gives the bridge that quantifies the difference.

Leakage: allowlist, not blocklist
---------------------------------
EVAL_CONVENTIONS rule 3 forbids any accession, study name, author, year,
p-value, dataset name or measured value in a prediction prompt. The item
tables are full of columns that silently violate it - several of them look
innocuous:

  G3  top_abs_nes / margin_ratio / pvalue_vector  -> the per-tissue effect
      sizes; `top_abs_nes` essentially IS the answer
  G4  activity_units                              -> the measured activity
  G5  clinvar_significance / may2026_significance -> the pathogenicity truth
  G6  current_significance / outcome_release      -> the reclassification truth
  G7  effect_size / p_adj / ref_study / nearest_* -> measured effect, study
      name, and the distance control's own answer
  G8  asb_tf_hocomoco / asb_uniprot               -> the disrupted TF itself
      logp_* / es_* / tested_tfs / jaspar_matrices-> effect sizes, answer set
  G9  closed_allele / open_allele / fishers_pval  -> the direction, inverted
  G10 loeuf / pli / oe_lof / loeuf_rank / phylop  -> the constraint truth
  G11 nearest_tss_correct / l2g_correct / pval    -> whether the control is
      right, i.e. the answer
  G12 measured_score / abs_effect / effect_label  -> the measured effect
      cons_class / phastCons / phyloP             -> the conservation stratum

So each eval declares an explicit ALLOW tuple. Anything not named is never
rendered. On top of that, `_assert_no_leak` scans every rendered prompt for the
item's own truth value and raises if it appears - an automated check, run by
`--audit` over all 5,695 items before a single API call is spent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_harness as H          # noqa: E402
from common import load_items     # noqa: E402

GTEX_TISSUES = [
    'Adipose_Subcutaneous', 'Adipose_Visceral_Omentum', 'Adrenal_Gland',
    'Artery_Aorta', 'Artery_Coronary', 'Artery_Tibial', 'Brain_Amygdala',
    'Brain_Anterior_cingulate_cortex_BA24', 'Brain_Caudate_basal_ganglia',
    'Brain_Cerebellar_Hemisphere', 'Brain_Cerebellum', 'Brain_Cortex',
    'Brain_Frontal_Cortex_BA9', 'Brain_Hippocampus', 'Brain_Hypothalamus',
    'Brain_Nucleus_accumbens_basal_ganglia', 'Brain_Putamen_basal_ganglia',
    'Brain_Spinal_cord_cervical_c-1', 'Brain_Substantia_nigra',
    'Cells_Cultured_fibroblasts', 'Cells_EBV-transformed_lymphocytes',
    'Colon_Sigmoid', 'Colon_Transverse',
    'Esophagus_Gastroesophageal_Junction', 'Esophagus_Mucosa',
    'Esophagus_Muscularis', 'Heart_Atrial_Appendage', 'Heart_Left_Ventricle',
    'Kidney_Cortex', 'Liver', 'Lung', 'Minor_Salivary_Gland',
    'Muscle_Skeletal', 'Nerve_Tibial', 'Ovary', 'Pancreas', 'Pituitary',
    'Prostate', 'Skin_Not_Sun_Exposed_Suprapubic',
    'Skin_Sun_Exposed_Lower_leg', 'Small_Intestine_Terminal_Ileum', 'Spleen',
    'Stomach', 'Testis', 'Thyroid', 'Uterus', 'Vagina', 'Whole_Blood',
]


def _g(r, name, default=None):
    v = getattr(r, name, default)
    if v is None:
        return default
    if isinstance(v, float) and np.isnan(v):
        return default
    return v


def _fields(r, allow):
    """Render only allowlisted columns, as `key: value` lines."""
    out = []
    for c in allow:
        v = _g(r, c)
        if v is None or str(v).strip() == "":
            continue
        out.append(f"{c}: {v}")
    return "\n".join(out)


def _num(x, lo=None, hi=None, cast=float):
    try:
        v = cast(x)
    except Exception:
        return None
    if lo is not None and v < lo:
        return None
    if hi is not None and v > hi:
        return None
    return v


def _split(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    s = str(v)
    for sep in ("|", ";", ","):
        if sep in s:
            return [x.strip() for x in s.split(sep) if x.strip()]
    return [s.strip()] if s.strip() else []


# ---------------------------------------------------------------------------
# Per-eval specs
# ---------------------------------------------------------------------------

def _tool(name, desc, props, required):
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "properties": props,
                             "required": required}}


CONF = {"type": "number", "description": "0-1 confidence in this answer."}

SPECS: dict[str, dict] = {}

# ---- G3: tissue of action -------------------------------------------------
SPECS["G3"] = dict(
    allow=("gene_symbol", "chrom", "pos", "ref", "alt", "gene_tss", "strand",
           "tss_distance", "n_tissues_measured"),
    task=("A cis-eQTL variant-gene pair was measured across 48 GTEx tissues. "
          "Name the tissues where the variant's effect on this gene is "
          "LARGEST in absolute terms. Rank your best three, most likely "
          "first, using these exact labels:\n" + ", ".join(GTEX_TISSUES)),
    tool=_tool("report_tissues", "Report the ranked tissue-of-action.",
               {"ranked_tissues": {"type": "array", "items": {"type": "string"},
                                   "description": "Up to 3 GTEx tissue labels, "
                                                  "most likely first."},
                "confidence": CONF}, ["ranked_tissues", "confidence"]),
    extract=lambda o: (lambda t: {
        "top1": t[0] if t else None,
        "top3": "|".join(t[:3]) if t else None,
        "n_ranked": len(t),
        "confidence": _num(o.get("confidence"), 0, 1),
    } if t else {})(_split(o.get("ranked_tissues"))),
)

# ---- G4: synthetic element strength --------------------------------------
SPECS["G4"] = dict(
    allow=("element_seq", "element_len", "cell_type", "library",
           "assay_family"),
    task=("Below is a synthetic regulatory element tested in an MPRA. "
          "Estimate its transcriptional activity on a 0-100 scale, where 0 is "
          "inert and 100 is the strongest element in such a library. Judge "
          "from sequence content alone."),
    tool=_tool("report_strength", "Report predicted element strength.",
               {"strength": {"type": "number",
                             "description": "0-100 predicted activity."},
                "rationale": {"type": "string"}}, ["strength", "rationale"]),
    extract=lambda o: ({"pred_strength": v, "rationale": o.get("rationale")}
                       if (v := _num(o.get("strength"), 0, 100)) is not None
                       else {}),
)

# ---- G5: splice-region pathogenicity -------------------------------------
SPECS["G5"] = dict(
    allow=("gene_symbol", "hgvs_name", "chrom", "pos", "ref", "alt",
           "sp_offset", "sp_site", "vep_most_severe", "vep_splice_terms",
           "phenotype"),
    task=("Classify this splice-region variant as pathogenic or benign for "
          "the stated phenotype, judging from sequence context and splice "
          "position alone."),
    tool=_tool("report_pathogenicity", "Report the pathogenicity call.",
               {"pathogenic_probability": {"type": "number",
                                           "description": "0-1."},
                "call": {"type": "string",
                         "enum": ["benign", "pathogenic"]},
                "confidence": CONF,
                "reason": {"type": "string"}},
               ["pathogenic_probability", "call", "confidence", "reason"]),
    extract=lambda o: ({"pathogenic_probability": p,
                        "call": c, "pred_label": 1 if c == "pathogenic" else 0,
                        "confidence": _num(o.get("confidence"), 0, 1),
                        "reason": o.get("reason")}
                       if (p := _num(o.get("pathogenic_probability"), 0, 1)) is not None
                       and (c := str(o.get("call", "")).lower()) in
                       ("benign", "pathogenic") else {}),
)

# ---- G6: VUS reclassification foresight ----------------------------------
SPECS["G6"] = dict(
    # baseline_* describes the STARTING state (a VUS at baseline). That is the
    # premise of the question, not the answer; current_*/outcome_* ARE the
    # answer and are withheld.
    allow=("gene_symbol", "hgvs_name", "chrom", "pos", "ref", "alt",
           "vep_most_severe", "baseline_significance", "baseline_review_status",
           "baseline_n_submitters", "phenotype"),
    task=("This variant was a variant of uncertain significance at the "
          "baseline release shown. Predict whether it was later reclassified, "
          "and in which direction."),
    tool=_tool("report_reclassification", "Report the predicted outcome.",
               {"outcome": {"type": "string",
                            "enum": ["still_vus", "reclassified_benign",
                                     "reclassified_pathogenic"]},
                "p_any_reclassification": {"type": "number"},
                "p_pathogenic": {"type": "number"},
                "confidence": CONF, "reason": {"type": "string"}},
               ["outcome", "p_any_reclassification", "p_pathogenic",
                "confidence", "reason"]),
    extract=lambda o: ({"outcome": oc,
                        "p_any_reclassification": _num(o.get("p_any_reclassification"), 0, 1),
                        "p_pathogenic": _num(o.get("p_pathogenic"), 0, 1),
                        "confidence": _num(o.get("confidence"), 0, 1),
                        "reason": o.get("reason")}
                       if (oc := str(o.get("outcome", "")).lower()) in
                       ("still_vus", "reclassified_benign",
                        "reclassified_pathogenic") else {}),
)

# ---- G7: enhancer -> target gene -----------------------------------------
SPECS["G7"] = dict(
    # nearest_candidate / nearest_distance_bp are the distance CONTROL's own
    # answer; effect_size / p_adj / ref_study / benchmark_dataset are measured
    # values and dataset names. All withheld.
    allow=("element", "chrom", "element_start", "element_end", "element_mid",
           "cell_type", "candidates", "n_candidates"),
    task=("A CRISPRi perturbation of the regulatory element below changed the "
          "expression of exactly one of the candidate genes. Name which one."),
    tool=_tool("report_target", "Report the regulated target gene.",
               {"target_gene": {"type": "string",
                                "description": "One symbol from the candidate list."},
                "confidence": CONF}, ["target_gene", "confidence"]),
    extract=lambda o: ({"pred_gene": g,
                        "confidence": _num(o.get("confidence"), 0, 1)}
                       if (g := str(o.get("target_gene", "")).strip()) else {}),
)

# ---- G8: disrupted transcription factor ----------------------------------
SPECS["G8"] = dict(
    # asb_tf_hocomoco / asb_uniprot ARE the truth. tested_tfs would hand over
    # the answer set; logp_*/es_* are the measured effect sizes.
    allow=("chrom", "pos", "ref", "alt", "ref_context", "alt_context",
           "variant_offset", "window", "cell_lines"),
    task=("The substitution below disrupts the binding of one transcription "
          "factor. Name the most likely factors, best first, as HGNC gene "
          "symbols."),
    tool=_tool("report_factors", "Report ranked candidate factors.",
               {"ranked_factors": {"type": "array",
                                   "items": {"type": "string"},
                                   "description": "Up to 5 TF symbols, best first."},
                "confidence": CONF, "reason": {"type": "string"}},
               ["ranked_factors", "confidence", "reason"]),
    extract=lambda o: (lambda f: {
        "ranked_factors": "|".join(f[:5]),
        "top1": f[0],
        "confidence": _num(o.get("confidence"), 0, 1),
        "reason": o.get("reason"),
    } if f else {})(_split(o.get("ranked_factors"))),
)

# ---- G9: chromatin accessibility direction -------------------------------
SPECS["G9"] = dict(
    # closed_allele / open_allele give the direction away; fishers_pval and
    # n_pops_p005 are the measured statistics.
    allow=("chrom", "pos_hg19", "ref_allele", "alt_allele", "chromatin_state",
           "cell_type", "seq_ref", "seq_alt", "assembly"),
    task=("Does the alternative allele INCREASE or DECREASE chromatin "
          "accessibility at this site, relative to the reference allele?"),
    tool=_tool("report_direction", "Report the accessibility direction.",
               {"direction": {"type": "string",
                              "enum": ["increase", "decrease"]},
                "confidence": CONF}, ["direction", "confidence"]),
    extract=lambda o: ({"pred_direction": d,
                        "confidence": _num(o.get("confidence"), 0, 1)}
                       if (d := str(o.get("direction", "")).lower()) in
                       ("increase", "decrease") else {}),
)

# ---- G10: gene LoF-constraint decile -------------------------------------
# Two arms by design: the `named` arm may see the gene identity, the
# `anonymised` arm must not. That split is the programme's own memorisation
# control, so it is enforced here per row rather than by one static allowlist.
_G10_STRUCT = ("cds_len", "protein_len", "gc", "n_exons", "tx_span",
               "cds_frag", "chrom")
SPECS["G10"] = dict(
    allow=_G10_STRUCT + ("symbol", "gene_id", "tx"),
    allow_fn=lambda r: (_G10_STRUCT + ("symbol", "gene_id", "tx")
                        if str(_g(r, "arm", "")) == "named" else _G10_STRUCT),
    task=("Estimate this gene's gnomAD loss-of-function constraint decile "
          "(LOEUF decile): 0 = most constrained / least LoF-tolerant, "
          "9 = least constrained."),
    tool=_tool("report_decile", "Report the predicted LOEUF decile.",
               {"decile": {"type": "integer", "minimum": 0, "maximum": 9},
                "confidence": CONF, "reason": {"type": "string"}},
               ["decile", "confidence", "reason"]),
    extract=lambda o: ({"decile": v, "confidence": _num(o.get("confidence"), 0, 1),
                        "reason": o.get("reason")}
                       if (v := _num(o.get("decile"), 0, 9, int)) is not None
                       else {}),
)

# ---- G11: GWAS locus -> causal gene --------------------------------------
SPECS["G11"] = dict(
    # nearest_tss_gene / nearest_tss_correct / l2g_* are the control answers
    # and whether they are right; pval is the measured statistic.
    allow=("chrom", "pos", "risk_allele", "raf", "trait", "cand_syms",
           "n_cand", "context", "tier"),
    task=("For this GWAS lead variant, name the causal gene from the "
          "candidate list, and the most likely mechanism."),
    tool=_tool("report_gene", "Report the causal gene and mechanism.",
               {"gene_symbol": {"type": "string"},
                "mechanism": {"type": "string",
                              "enum": ["altered_expression", "coding_change",
                                       "other"]},
                "confidence": CONF, "reason": {"type": "string"}},
               ["gene_symbol", "mechanism", "confidence", "reason"]),
    extract=lambda o: ({"gene_symbol": g,
                        "mechanism": (m if (m := str(o.get("mechanism", "")).lower())
                                      in ("altered_expression", "coding_change",
                                          "other") else "other"),
                        "confidence": _num(o.get("confidence"), 0, 1),
                        "reason": o.get("reason")}
                       if (g := str(o.get("gene_symbol", "")).strip()) else {}),
)

# ---- G12: conservation-vs-function effect magnitude ----------------------
SPECS["G12"] = dict(
    # measured_score / abs_effect / measured_pval are the truth; effect_label,
    # cons_class, phastCons and phyloP reveal the conservation stratum that is
    # the whole point of the adversarial split.
    allow=("element", "chrom", "pos", "ref", "alt", "ref_context",
           "alt_context", "variant_offset"),
    task=("Estimate the magnitude of this non-coding substitution's effect on "
          "regulatory activity, on a 0-100 scale, where 0 is no effect and "
          "100 is the largest effect measured in such an assay."),
    tool=_tool("report_effect", "Report the predicted effect magnitude.",
               {"effect_magnitude": {"type": "number",
                                     "description": "0-100."},
                "rationale": {"type": "string"}},
               ["effect_magnitude", "rationale"]),
    extract=lambda o: ({"pred_effect": v, "rationale": o.get("rationale")}
                       if (v := _num(o.get("effect_magnitude"), 0, 100)) is not None
                       else {}),
)


# ---------------------------------------------------------------------------
# Prompt construction + leak guard
# ---------------------------------------------------------------------------

def make_prompt_fn(gcode):
    spec = SPECS[gcode]

    def prompt_fn(r):
        allow = spec["allow_fn"](r) if "allow_fn" in spec else spec["allow"]
        body = _fields(r, allow)
        p = f"{spec['task']}\n\n{body}"
        _assert_no_leak(gcode, r, p, allow)
        return p

    return prompt_fn


#: Columns whose VALUE must never appear in a prompt. Checked as a substring
#: of the rendered text, so this catches an allowlist mistake as well as a
#: truth leak.
_FORBID = {
    "G3": ("truth", "truth_display", "top_abs_nes", "margin_ratio"),
    "G4": ("truth", "activity_units"),
    "G5": ("truth", "clinvar_significance", "may2026_significance"),
    "G6": ("truth", "current_significance", "truth_moved"),
    "G7": ("truth", "truth_symbol_remapped", "nearest_candidate", "effect_size"),
    "G8": ("truth", "asb_tf_hocomoco", "asb_uniprot"),
    "G9": ("truth", "open_allele", "closed_allele"),
    "G10": ("truth", "loeuf", "pli", "loeuf_rank", "phylop_mean"),
    "G11": ("truth", "nearest_tss_gene", "l2g_top_gene"),
    "G12": ("truth", "measured_score", "abs_effect", "effect_label",
            "cons_class", "phyloP"),
}


#: Evals whose task is multiple-choice: the correct answer is necessarily one
#: of the options shown, so finding the truth string inside the option list is
#: correct behaviour, not a leak. Verified against the item tables: the truth
#: lies inside the option set for 100% of rows in all three.
#: The value is the allowlisted column holding the options ("" = the task text,
#: which is where G3's 48-tissue menu lives).
_OPTION_SET = {"G3": "", "G7": "candidates", "G11": "cand_syms"}

#: Pairs where a forbidden column may legitimately EQUAL a permitted one, so a
#: substring hit is a coincidence rather than a leak. G6 shows
#: `baseline_significance` (the premise: this variant was a VUS at baseline);
#: for the 200 still_vus rows `current_significance` has the identical value,
#: and never matches on the 400 reclassified rows.
_COINCIDENT = {"G6": {"current_significance": "baseline_significance"}}


def _assert_no_leak(gcode, r, prompt, allow):
    """Raise if a forbidden value made it into the rendered prompt.

    EVAL_CONVENTIONS rule 3 is not advisory: a leaked prompt produces an
    inflated score that looks like a capability result. Cheap to check, so it
    is checked on every single row.

    Two exemptions, both verified against the data rather than assumed - see
    _OPTION_SET and _COINCIDENT. For a multiple-choice eval the option list is
    EXCISED and the truth is then required to be absent from everything that
    remains, so the check still catches a truth leaking into some other field.
    """
    haystack = prompt
    if gcode in _OPTION_SET:
        spec = SPECS[gcode]
        haystack = haystack.replace(spec["task"], "")      # drops G3's menu
        col = _OPTION_SET[gcode]
        if col:
            v = _g(r, col)
            if v is not None:
                haystack = haystack.replace(f"{col}: {v}", "")

    for col in _FORBID.get(gcode, ()):
        if col in allow:
            raise AssertionError(
                f"[{gcode}] forbidden column {col!r} is in the allowlist")
        v = _g(r, col)
        if v is None:
            continue
        s = str(v).strip()
        # only meaningful for discriminative strings; short numerics would
        # false-positive against coordinates
        if len(s) < 4 or _is_numeric(s):
            continue
        if s not in haystack:
            continue
        twin = _COINCIDENT.get(gcode, {}).get(col)
        if twin is not None and str(_g(r, twin, "")).strip() == s:
            continue          # same value as a legitimately shown column
        raise AssertionError(
            f"[{gcode}] {r.item_id}: value of {col!r} ({s!r}) appears in "
            f"the prompt - leak")


def _is_numeric(s):
    try:
        float(s)
        return True
    except Exception:
        return False


def partition_leaking(gcode, items):
    """Split items into (usable, leaking) using the per-row leak guard.

    Some leaks are a property of the ITEM SET, not of the prompt, and cannot be
    fixed by withholding a column. The known case is G11: for 2 of 212 rows the
    `trait` string is a pQTL trait that names the causal gene itself -
    "AKT1S1/PRTFDC1 protein level ratio in blood" where the truth is PRTFDC1.
    `trait` is essential context for a locus-to-gene task, so it cannot simply
    be dropped; instead those rows are EXCLUDED from the elicited set and the
    count is reported, rather than quietly scoring a row whose prompt contains
    its own answer.

    The guard itself still raises - nothing passes silently; this only decides
    what to do with a row that trips it.
    """
    pf = make_prompt_fn(gcode)
    ok, bad = [], []
    for r in items.itertuples(index=False):
        try:
            pf(r)
            ok.append(r.item_id)
        except AssertionError as e:
            bad.append((r.item_id, str(e)))
    return items[items.item_id.isin(ok)], bad


def audit(limit=0):
    """Offline: build every prompt for every eval and run the leak guard."""
    here = os.path.dirname(os.path.abspath(__file__))
    bad = 0
    for g in SPECS:
        items = load_items(here, g)
        if limit:
            items = items.head(limit)
        usable, leaks = partition_leaking(g, items)
        pf = make_prompt_fn(g)
        lens = [len(pf(r)) for r in usable.itertuples(index=False)]
        flag = "" if not leaks else f"  EXCLUDED {len(leaks)} leaking row(s)"
        print(f"  {g:4} {len(usable):4} prompts OK | chars "
              f"min={min(lens)} median={int(np.median(lens))} max={max(lens)} "
              f"| tool={SPECS[g]['tool']['name']}{flag}")
        for iid, msg in leaks[:3]:
            print(f"       - {msg}")
        bad += len(leaks)
    print(f"\nall prompts clean; {bad} row(s) excluded as item-set leaks"
          if bad else "\nall prompts clean; no exclusions")
    return 0


def run(model, gcodes, limit=0, out_root="llm_rounds"):
    from llm_hosts import make_host
    host = make_host(model)
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(out_root, model)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[{model}] protocol: {host.protocol_note()}")
    print(f"[{model}] frozen protocol: {host.is_frozen_protocol()}")

    for g in gcodes:
        spec = SPECS[g]
        items = load_items(here, g)
        if limit:
            items = items.head(limit)
        items, leaks = partition_leaking(g, items)
        if leaks:
            print(f"[{model}] {g}: EXCLUDED {len(leaks)} row(s) whose prompt "
                  f"would contain their own answer (item-set leak)")
        preds = H.elicit(host, items, make_prompt_fn(g), spec["extract"],
                         tool=spec["tool"])
        p = os.path.join(out_dir, f"{g.lower()}_predictions.csv")
        preds.to_csv(p, index=False)
        pr = float(preds.parsed.mean())
        print(f"[{model}] {g}: n={len(preds)} parse_rate={pr:.3f} -> {p}")
        if pr < 0.95:
            print(f"[{model}] {g}: WARNING parse rate {pr:.3f} - check "
                  f"llm_error / stop_reason before using these rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true",
                    help="offline leak + prompt-shape check, no API calls")
    ap.add_argument("--model")
    ap.add_argument("--evals", default=",".join(SPECS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if a.audit:
        raise SystemExit(1 if audit(a.limit) else 0)
    if not a.model:
        raise SystemExit("--model required (or --audit)")
    codes = [c.strip().upper() for c in a.evals.split(",") if c.strip()]
    unknown = [c for c in codes if c not in SPECS]
    if unknown:
        raise SystemExit(f"no spec for {unknown}; known: {sorted(SPECS)}")
    run(a.model, codes, a.limit)


if __name__ == "__main__":
    main()
