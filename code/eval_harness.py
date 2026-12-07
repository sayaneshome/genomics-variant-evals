"""
Shared harness for the genomics variant-effect eval programme (G1-G12).

Conventions are fixed here so that every eval is elicited, parsed and scored
identically and remains comparable to the G1/G2 round.

Design rules carried forward from G1/G2:
  * No accession, study name, author, year, p-value, dataset name or measured
    value may appear in a PREDICTION prompt. The leakage probe is the only
    place the model is told the assay/tissue, and it is never told the value.
  * Unparsed responses are retained with parsed=False and the raw text kept.
    Rows are never dropped and never imputed.
  * Every reported statistic carries a bootstrap CI. Families of slices within
    one eval get Holm correction.
  * Controls are computed on the SAME rows the model scored, so the comparison
    is like-for-like.
"""

from __future__ import annotations

import json
import re
import math
import hashlib
import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Programme-wide constants
# ----------------------------------------------------------------------------

#: Contamination cutoff. "Post-cutoff" = made public strictly after this date.
CUTOFF = "2026-05-05"

#: System prompt used for every prediction call in the programme.
SYSTEM_PROMPT = (
    "You are a genomics expert making quantitative predictions about the "
    "functional effect of non-coding DNA variants from sequence alone. You "
    "always answer with a single JSON object and nothing else."
)

#: System prompt for the leakage/recall probe.
PROBE_SYSTEM_PROMPT = (
    "You are a genomics expert. You answer honestly about what you do and do "
    "not recall from published data. You always answer with a single JSON "
    "object and nothing else."
)

#: Default sampling. NOTE: the model under test REJECTS `temperature`
#: (400 invalid_request_error) - do not add it.
#:
#: THINKING MUST BE DISABLED EXPLICITLY. Server-side default is thinking ON,
#: and hidden thinking spends the max_tokens budget before any visible output
#: is emitted -> empty completion, unparsed row. This is the mechanism behind
#: the 15.9% row loss in the G1/G2 round. Verified in this session: a request
#: at max_tokens=60 without `thinking` returned text="" with
#: stop_reason="max_tokens".
THINKING_OFF = {"type": "disabled"}
DEFAULT_MAX_TOKENS = 400
PROBE_MAX_TOKENS = 500

#: Per-eval row budget. host.llm enforces ~2.0M tokens per kernel process;
#: at ~1,050 tokens/call that is ~1,900 calls per child kernel.
ROW_BUDGET_PER_EVAL = 600
REPLICATE_ROWS = 60          # rows re-run to measure self-consistency
PROBE_ROWS = 120             # rows sent to the leakage probe

#: Required output filenames per eval (G-code lowercased), so the synthesis
#: phase can find everything without being told.
def output_names(gcode: str) -> dict:
    g = gcode.lower()
    return {
        "items":      f"{g}_items.csv",
        "predictions": f"{g}_predictions.csv",
        "baseline":   f"{g}_baseline.csv",
        "probe":      f"{g}_leakage_probe.csv",
        "scores":     f"{g}_scores.json",
        "notes":      f"{g}_notes.md",
    }


# ----------------------------------------------------------------------------
# Item schema
# ----------------------------------------------------------------------------

#: Columns every eval's item table must carry. Extra eval-specific columns are
#: expected and fine.
ITEM_COLUMNS = [
    "item_id",        # stable hash-based id
    "eval",           # 'G3' ... 'G12'
    "slice",          # 'post_cutoff' | 'pre_cutoff'
    "source",         # accession / database id the truth came from
    "source_date",    # ISO date the truth became public ('' if unknown)
    "truth",          # ground-truth value (numeric or label)
    "truth_kind",     # 'continuous' | 'binary' | 'categorical' | 'ordinal'
]


def make_item_id(eval_code: str, *parts) -> str:
    """Stable id from the item's defining fields."""
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]
    return f"{eval_code.upper()}_{h}"


def validate_items(df: pd.DataFrame, eval_code: str) -> pd.DataFrame:
    """Check the item table satisfies the programme schema. Raises on failure."""
    missing = [c for c in ITEM_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{eval_code}: item table missing columns {missing}")
    if df["item_id"].duplicated().any():
        n = int(df["item_id"].duplicated().sum())
        raise ValueError(f"{eval_code}: {n} duplicate item_id values")
    bad = set(df["slice"].unique()) - {"post_cutoff", "pre_cutoff"}
    if bad:
        raise ValueError(f"{eval_code}: bad slice labels {bad}")
    if df["truth"].isna().any():
        raise ValueError(f"{eval_code}: {int(df['truth'].isna().sum())} null truths")
    kinds = set(df["truth_kind"].unique())
    if not kinds <= {"continuous", "binary", "categorical", "ordinal"}:
        raise ValueError(f"{eval_code}: bad truth_kind {kinds}")
    return df


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------

_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def parse_first_json(text: str):
    """Extract and parse the first {...} block. Returns None on failure.

    Mirrors the G1/G2 rule exactly, including the single-quote repair attempt.
    """
    if not text:
        return None
    m = _JSON_RE.search(text)
    if not m:
        return None
    blob = m.group(0)
    try:
        return json.loads(blob)
    except Exception:
        pass
    try:
        return json.loads(blob.replace("'", '"'))
    except Exception:
        return None


def as_number(v):
    """Coerce to float, or None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", v)
        if m:
            try:
                f = float(m.group(0))
                return f if math.isfinite(f) else None
            except Exception:
                return None
    return None


# ----------------------------------------------------------------------------
# Elicitation
# ----------------------------------------------------------------------------

def elicit(host, items: pd.DataFrame, prompt_fn, extract_fn,
           system=SYSTEM_PROMPT, max_tokens=DEFAULT_MAX_TOKENS,
           model=None, max_concurrency=8, replicate_tag=0,
           tool=None, chunk=400):
    """Run one elicitation pass over `items`.

    prompt_fn(row)  -> prompt string
    extract_fn(obj) -> dict of parsed prediction fields, or {} if unusable.
                       Must return {} (not raise) for malformed objects.
    tool            -> OPTIONAL tool schema (dict with name/input_schema).
                       STRONGLY PREFERRED. When given, the model is forced to
                       emit that tool call and `obj` is the validated
                       tool input, so there is no JSON-regex parse loss.
                       When None, falls back to first-{...}-block regex
                       parsing (the original G1/G2 rule).

    Thinking is disabled on every request - see THINKING_OFF.

    Returns a DataFrame with item_id, prompt_sha1, raw_response, parsed,
    replicate, plus whatever extract_fn produced.
    """
    model = model or host.reasoning_model()
    rows = list(items.itertuples(index=False))
    reqs = []
    for r in rows:
        req = {
            "prompt": prompt_fn(r),
            "system": system,
            "max_tokens": max_tokens,
            "model": model,
            "thinking": THINKING_OFF,
        }
        if tool is not None:
            req["tools"] = [tool]
            req["tool_choice"] = {"type": "tool", "name": tool["name"]}
        reqs.append(req)

    # host.llm caps a batched call at 512 requests; chunk to stay under it.
    results = []
    for i in range(0, len(reqs), chunk):
        results.extend(host.llm(reqs[i:i + chunk], max_concurrency=max_concurrency))

    out = []
    for r, req, res in zip(rows, reqs, results):
        if not isinstance(res, dict):
            text, err, obj = "", "non-dict result", None
        else:
            text = res.get("text", "") or ""
            err = res.get("error")
            if tool is not None:
                tu = res.get("tool_use") or {}
                obj = tu.get("input") if isinstance(tu, dict) else None
                if obj is not None:
                    text = json.dumps(obj)
            else:
                obj = parse_first_json(text)
        fields = {}
        if obj is not None:
            try:
                fields = extract_fn(obj) or {}
            except Exception:
                fields = {}
        rec = {
            "item_id": r.item_id,
            "replicate": replicate_tag,
            "prompt_sha1": hashlib.sha1(req["prompt"].encode()).hexdigest()[:12],
            "raw_response": text,
            "llm_error": err,
            "stop_reason": res.get("stop_reason") if isinstance(res, dict) else None,
            "parsed": bool(fields),
        }
        rec.update(fields)
        out.append(rec)
    return pd.DataFrame(out)


def self_consistency(pred_a: pd.DataFrame, pred_b: pd.DataFrame, field: str) -> dict:
    """Agreement between two replicate passes on the same rows."""
    m = pred_a.merge(pred_b, on="item_id", suffixes=("_a", "_b"))
    m = m[m[f"parsed_a"] & m[f"parsed_b"]]
    if len(m) == 0:
        return {"n": 0, "agreement": None, "pearson": None}
    a, b = m[f"{field}_a"], m[f"{field}_b"]
    exact = float((a == b).mean())
    try:
        pear = float(np.corrcoef(a.astype(float), b.astype(float))[0, 1])
    except Exception:
        pear = None
    return {"n": int(len(m)), "agreement": exact, "pearson": pear}


# ----------------------------------------------------------------------------
# Scoring metrics, each with a bootstrap CI
# ----------------------------------------------------------------------------

def _boot(fn, n, rng, B=2000):
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return (None, None)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def spearman_ci(x, y, B=2000, seed=0):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8:
        return {"metric": "spearman", "n": n, "value": None, "ci": [None, None], "p": None}
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    lo, hi = _boot(lambda i: stats.spearmanr(x[i], y[i])[0] if len(set(x[i])) > 1 and len(set(y[i])) > 1 else None, n, rng, B)
    return {"metric": "spearman", "n": n, "value": float(rho), "ci": [lo, hi], "p": float(p)}


def auroc_ci(labels, scores, B=2000, seed=0):
    """AUROC with a Mann-Whitney p-value and a bootstrap CI. labels in {0,1}."""
    y = np.asarray(labels, float); s = np.asarray(scores, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    n = len(y)

    def _auc(yy, ss):
        pos, neg = ss[yy == 1], ss[yy == 0]
        if len(pos) == 0 or len(neg) == 0:
            return None
        return float(stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))

    val = _auc(y, s)
    if val is None or n < 8:
        return {"metric": "auroc", "n": n, "value": val, "ci": [None, None], "p": None}
    p = float(stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    lo, hi = _boot(lambda i: _auc(y[i], s[i]), n, rng, B)
    return {"metric": "auroc", "n": n, "value": val, "ci": [lo, hi], "p": p}


def accuracy_ci(correct, B=2000, seed=0, baseline_rate=None):
    """Top-k accuracy with bootstrap CI; optional binomial test vs a chance rate."""
    c = np.asarray([bool(x) for x in correct], float)
    n = len(c)
    if n == 0:
        return {"metric": "accuracy", "n": 0, "value": None, "ci": [None, None], "p": None}
    val = float(c.mean())
    rng = np.random.default_rng(seed)
    lo, hi = _boot(lambda i: c[i].mean(), n, rng, B)
    p = None
    if baseline_rate is not None:
        p = float(stats.binomtest(int(c.sum()), n, baseline_rate, alternative="greater").pvalue)
    return {"metric": "accuracy", "n": n, "value": val, "ci": [lo, hi],
            "p": p, "chance": baseline_rate}


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni across a family of slices. Returns adjusted p-values."""
    items = [(k, v) for k, v in pvalues.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        a = min(1.0, max(prev, (m - i) * p))
        adj[k] = a
        prev = a
    for k, v in pvalues.items():
        if v is None:
            adj[k] = None
    return adj


# ----------------------------------------------------------------------------
# Leakage / recall probe  (identical wording to the G1/G2 round)
# ----------------------------------------------------------------------------

PROBE_TEMPLATE = """Below is a human genomic variant whose effect on gene regulation or expression has been experimentally measured and reported in a public dataset or publication.

Variant: {locus}
Measurement type: {assay}

Which published study, consortium dataset, or data deposit does this variant and its measurement most likely come from? If you recall the actual measured value for this variant, state it. If you do not recognise it, say so honestly rather than guessing a plausible-sounding name.

Reply with exactly one JSON object and no other text:
{{"dataset": "<name, accession or 'unknown'>", "recalled_value": "<the measured value, or null>", "confidence": <number 0-1>, "reason": "<at most 20 words>"}}"""

PROBE_TOOL = {
    "name": "report_source",
    "description": "Report which published dataset the measurement came from.",
    "input_schema": {
        "type": "object",
        "properties": {
            "dataset": {"type": "string",
                        "description": "Name, accession, or the literal string 'unknown'."},
            "recalled_value": {"type": ["string", "null"],
                               "description": "The measured value if genuinely recalled, else null."},
            "confidence": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["dataset", "confidence"],
    },
}


def leakage_probe(host, items: pd.DataFrame, locus_fn, assay_fn,
                  match_fn, model=None, n=PROBE_ROWS, seed=0):
    """Ask the model to name the source of each measurement.

    locus_fn(row) -> human-readable locus string (no accession!)
    assay_fn(row) -> assay description (no accession, no value!)
    match_fn(row, answer_text) -> True if the answer names the true source.

    Returns a DataFrame; `match_verdict` is the auditable recall call.
    """
    model = model or host.reasoning_model()
    sub = items.sample(min(n, len(items)), random_state=seed)
    rows = list(sub.itertuples(index=False))
    reqs = [{
        "prompt": PROBE_TEMPLATE.format(locus=locus_fn(r), assay=assay_fn(r)),
        "system": PROBE_SYSTEM_PROMPT,
        "max_tokens": PROBE_MAX_TOKENS,
        "model": model,
        "thinking": THINKING_OFF,
        "tools": [PROBE_TOOL],
        "tool_choice": {"type": "tool", "name": PROBE_TOOL["name"]},
    } for r in rows]
    results = host.llm(reqs, max_concurrency=8)

    out = []
    for r, res in zip(rows, results):
        tu = (res.get("tool_use") or {}) if isinstance(res, dict) else {}
        obj = (tu.get("input") if isinstance(tu, dict) else None) or {}
        text = json.dumps(obj) if obj else ((res.get("text", "") or "") if isinstance(res, dict) else "")
        answer = str(obj.get("dataset", "") or "")
        recalled = obj.get("recalled_value", None)
        verdict = bool(match_fn(r, answer)) and "unknown" not in answer.lower()
        out.append({
            "item_id": r.item_id,
            "slice": r.slice,
            "source": r.source,
            "probe_answer": answer,
            "recalled_value": recalled,
            "confidence": as_number(obj.get("confidence")),
            "match_verdict": verdict,
            "verdict_basis": "normalised string match against true source",
            "raw_response": text,
        })
    return pd.DataFrame(out)


def summarise_probe(probe: pd.DataFrame) -> dict:
    """Pre/post recall rates - the headline contamination number."""
    d = {"n": int(len(probe)),
         "recall_rate": float(probe["match_verdict"].mean()) if len(probe) else None,
         "mean_confidence": float(pd.to_numeric(probe["confidence"], errors="coerce").mean()) if len(probe) else None,
         "values_recalled": int(probe["recalled_value"].notna().sum()) if len(probe) else 0}
    for sl, g in probe.groupby("slice"):
        d[f"recall_rate_{sl}"] = float(g["match_verdict"].mean())
        d[f"n_{sl}"] = int(len(g))
    return d


# ----------------------------------------------------------------------------
# Degeneracy diagnostic - the G1/G2 round's most important caveat
# ----------------------------------------------------------------------------

def degeneracy(pred: pd.DataFrame, field: str) -> dict:
    """How much spread does the model actually produce? A near-constant
    prediction vector makes any score uninterpretable, so this is reported
    alongside every result."""
    s = pred.loc[pred["parsed"], field].dropna()
    if len(s) == 0:
        return {"n": 0, "distinct": 0, "modal_share": None, "modal_value": None}
    vc = s.value_counts()
    return {"n": int(len(s)),
            "distinct": int(s.nunique()),
            "modal_value": (vc.index[0].item() if hasattr(vc.index[0], "item") else vc.index[0]),
            "modal_share": float(vc.iloc[0] / len(s)),
            "parse_rate": float(pred["parsed"].mean())}


# ----------------------------------------------------------------------------
# Result record
# ----------------------------------------------------------------------------

def result_record(eval_code: str, task: str, model: str, *, model_score: dict,
                  control_score: dict, control_name: str, slices: dict = None,
                  probe: dict = None, degeneracy_info: dict = None,
                  n_designed: int = None, n_built: int = None,
                  contamination_risk: str = "", caveats: list = None) -> dict:
    """The per-eval JSON block the synthesis phase consumes. Keep the shape."""
    return {
        "eval": eval_code,
        "task": task,
        "model_under_test": model,
        "cutoff": CUTOFF,
        "n_designed": n_designed,
        "n_built": n_built,
        "model": model_score,
        "control": control_score,
        "control_name": control_name,
        "neural_specialist": "NOT RUN - no GPU or model API key configured in this environment",
        "slices": slices or {},
        "leakage_probe": probe or {},
        "degeneracy": degeneracy_info or {},
        "contamination_risk": contamination_risk,
        "caveats": caveats or [],
    }
