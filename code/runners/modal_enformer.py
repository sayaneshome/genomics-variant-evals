"""
Enformer specialist baseline on Modal.

    modal run modal_enformer.py --evals G12,G9,G8,G3,G7

Run from the project directory (the one holding the g*_items.csv files).

Writes `neural_baselines/g*_baseline_enformer.csv` locally, one row per item,
in the schema `merge_neural_baselines.py` expects.

Why Enformer is here
--------------------
Two reasons, and the second is the better one:

1. Licensing. SpliceAI (CC BY-NC 4.0) and AlphaGenome (non-commercial Terms of
   Use) are both unusable under a commercial-use requirement. Enformer's code
   is MIT (`enformer-pytorch`) and the ported official weights
   (`EleutherAI/enformer-official-rough`) are CC-BY-4.0 - commercial use is
   permitted with attribution, the same footing as Borzoi.
2. It covers G3 better than Borzoi does. G3 grades against GTEx's 49
   fine-grained tissue IDs. Borzoi's GTEx tracks come from recount3 with only
   31 coarse organ labels, so 11 of the 49 match no track at all and 74/701
   items are unwinnable by construction. Enformer's CAGE/DNASE vocabulary
   resolves 42/49 on a first-pass map, rescuing 7 of those 11 - including five
   brain subregions and tibial artery. Measured, not assumed:
   `--dump-vocab` writes the table and `assert_tissue_coverage` enforces it.

What Enformer is asked, per eval
--------------------------------
G3  per-tissue CAGE delta at the target TSS -> argmax tissue
G7  in-silico scramble of the element -> CAGE delta at each candidate TSS
G8  variant delta across TF ChIP tracks -> argmax factor
G9  variant delta across DNase/ATAC tracks -> sign = open/close
G12 variant delta magnitude across all tracks -> continuous effect-size score

Note Enformer has NO RNA-seq head: there are 0 `RNA:` tracks in its 5,313.
Expression is represented by 638 CAGE tracks, so everywhere Borzoi reads an RNA
track this reads CAGE instead. That is the standard Enformer proxy for
expression, but it is a different measurement, so G3/G7 numbers are not
strictly interchangeable with Borzoi's - compare them as two predictors, not as
replicates.

Enformer geometry (fixed, not configurable): 196,608 bp one-hot input ->
(896 bins x 5313 human tracks) of 128 bp, covering the central 114,688 bp.
"""

from __future__ import annotations

import os
import glob
import json
import modal


def _with_items(img):
    """Mount ONLY the item CSVs at /items, one file at a time.

    Do NOT go back to `add_local_dir(".", "/items")`. Mounting the project
    directory wholesale makes the build non-deterministic: importing this
    module during the build writes `__pycache__/*.pyc` into the very tree
    Modal is hashing, and the build aborts with
    "<file> was modified during build process".
    """
    # This module is imported a second time INSIDE the container, where the
    # item CSVs live at /items and there is nothing to mount. Without this
    # guard that second import re-runs the glob against /root, finds no
    # g*_items.csv, raises, and the function crash-loops at startup with
    # "containers are repeatedly failing to start".
    if not modal.is_local():
        return img
    here = os.path.dirname(os.path.abspath(__file__))
    paths = sorted(glob.glob(os.path.join(here, "g*_items.csv")))
    if not paths:
        raise FileNotFoundError(
            f"no g*_items.csv beside {__file__} - run `modal run` from the "
            "project directory holding the item sets")
    for p in paths:
        img = img.add_local_file(p, f"/items/{os.path.basename(p)}")
    return img


APP_NAME = "genomics-eval-enformer"

cache = modal.Volume.from_name("genomics-eval-cache", create_if_missing=True)

image = _with_items(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget")
    .pip_install(
        # torch >= 2.6 is REQUIRED here, unlike the Borzoi image's 2.4.1.
        # `EleutherAI/enformer-official-rough` ships a pytorch_model.bin, so
        # loading goes through `torch.load`, and huggingface_hub now refuses
        # that on torch < 2.6 over CVE-2025-32434:
        #   ValueError: Due to a serious vulnerability issue in `torch.load` ...
        #   we now require users to upgrade torch to at least v2.6
        "torch==2.6.0",
        "numpy<2",             # same constraint as the Evo 2 image
        "pandas",
        "pyarrow",
        "pyfaidx",
        "enformer-pytorch",
    )
    .env({"EVAL_CACHE": "/cache", "HF_HOME": "/cache/hf"})
    .add_local_python_source("common")
)

app = modal.App(APP_NAME, image=image)

WINDOW = 196_608
N_BINS = 896
BIN = 128
CROP = (WINDOW - N_BINS * BIN) // 2          # 40,960 bp trimmed each side

#: Enformer's track metadata, published with Basenji. Same column layout and
#: same `KIND:description` convention as Borzoi's table, so one regex style
#: works for both.
TARGETS_URL = ("https://raw.githubusercontent.com/calico/basenji/master/"
               "manuscripts/cross2020/targets_human.txt")


def _bin_of(offset_in_window: int):
    """Input-window offset -> output bin index, or None if outside the crop."""
    b = (int(offset_in_window) - CROP) // BIN
    return int(b) if 0 <= b < N_BINS else None


# ---------------------------------------------------------------------------
# Track selection
# ---------------------------------------------------------------------------

def _tracks_df():
    """Enformer's 5,313-row human track table, cached in the volume."""
    import urllib.request
    import uuid
    import pandas as pd

    d = os.path.join(os.environ.get("EVAL_CACHE", "/cache"), "annotation")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "enformer_targets_human.txt")
    if not os.path.exists(p):
        # Atomic publish, for the same reason common.genome_path does it: with
        # starmap several containers share this volume and a half-written file
        # under the canonical name would be read as complete.
        tmp = f"{p}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
        try:
            print("[tracks] downloading Enformer target table ...", flush=True)
            urllib.request.urlretrieve(TARGETS_URL, tmp)
            os.replace(tmp, p)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    df = pd.read_csv(p, sep="\t")
    if len(df) != 5313:
        print(f"[tracks] WARNING: expected 5313 tracks, got {len(df)}", flush=True)
    return df.reset_index(drop=True)


def _text_col(df):
    """Concatenate the descriptive string columns so one regex can match them."""
    import pandas as pd
    from pandas.api import types as pdt
    # Select by "is this column text", NOT by `dtype == object` - pandas 3 and
    # pandas 2 with the pyarrow string backend type string columns as `str`.
    cols = [c for c in df.columns
            if not (pdt.is_numeric_dtype(df[c]) or pdt.is_bool_dtype(df[c])
                    or pdt.is_datetime64_any_dtype(df[c]))]
    if not cols:
        raise RuntimeError(
            f"no text columns in track table: "
            f"{[(c, str(df[c].dtype)) for c in df.columns]}")
    s = df[cols[0]].astype(str)
    for c in cols[1:]:
        s = s + " | " + df[c].astype(str)
    return s


def select_tracks(df, pattern: str):
    """Row indices whose description matches `pattern` (case-insensitive regex)."""
    import numpy as np
    hits = _text_col(df).str.contains(pattern, case=False, regex=True, na=False)
    return np.flatnonzero(hits.to_numpy())


#: GTEx tissue id -> regex over Enformer's CAGE/DNASE/ATAC descriptions.
#:
#: MUST cover the full 49-tissue keyspace of `g3_items.csv`. A tissue missing
#: here is a ground-truth label the scorer can never emit, which silently turns
#: those items into guaranteed misses and understates Enformer - the failure
#: that cost Borzoi 74/701 items on G3. `assert_tissue_coverage` raises instead.
#:
#: Enformer has no RNA head, so these match CAGE (expression) plus DNASE/ATAC
#: as a fallback for tissues with no CAGE library.
_K = r"(?:CAGE|DNASE|ATAC):.*"
GTEX_TO_ENFORMER = {
    "Adipose_Subcutaneous":                  _K + r"(subcutaneous adipose|adipose|preadipocyte)",
    "Adipose_Visceral_Omentum":              _K + r"(omentum|visceral adipose|adipose)",
    "Adrenal_Gland":                         _K + r"adrenal",
    "Artery_Aorta":                          _K + r"aorta",
    "Artery_Coronary":                       _K + r"coronary",
    "Artery_Tibial":                         _K + r"tibial artery",
    "Brain_Amygdala":                        _K + r"amygdala",
    "Brain_Anterior_cingulate_cortex_BA24":  _K + r"(cingulate|cingulate gyrus)",
    "Brain_Caudate_basal_ganglia":           _K + r"caudate",
    "Brain_Cerebellar_Hemisphere":           _K + r"(cerebellar hemisphere|cerebellum)",
    "Brain_Cerebellum":                      _K + r"cerebellum",
    "Brain_Cortex":                          _K + r"(cerebral cortex|frontal cortex|cortex)",
    "Brain_Frontal_Cortex_BA9":              _K + r"frontal cortex",
    "Brain_Hippocampus":                     _K + r"hippocamp",
    "Brain_Hypothalamus":                    _K + r"hypothalam",
    "Brain_Nucleus_accumbens_basal_ganglia": _K + r"accumbens",
    "Brain_Putamen_basal_ganglia":           _K + r"putamen",
    "Brain_Spinal_cord_cervical_c-1":        _K + r"spinal cord",
    "Brain_Substantia_nigra":                _K + r"(substantia nigra|nigra)",
    "Breast_Mammary_Tissue":                 _K + r"(breast|mammary)",
    "Cells_Cultured_fibroblasts":            _K + r"fibroblast",
    "Cells_EBV-transformed_lymphocytes":     _K + r"(lymphoblastoid|GM12878|B cell)",
    "Colon_Sigmoid":                         _K + r"(sigmoid colon|colon)",
    "Colon_Transverse":                      _K + r"(transverse colon|colon)",
    "Esophagus_Gastroesophageal_Junction":   _K + r"(gastroesophageal|esophagus)",
    "Esophagus_Mucosa":                      _K + r"(esophagus squamous|esophagus mucosa|esophagus)",
    "Esophagus_Muscularis":                  _K + r"(esophagus muscularis|esophagus)",
    "Heart_Atrial_Appendage":                _K + r"(atrium|atrial|right atrium)",
    "Heart_Left_Ventricle":                  _K + r"(left ventricle|ventricle|heart)",
    "Kidney_Cortex":                         _K + r"kidney",
    "Liver":                                 _K + r"(liver|hepatocyte|HepG2)",
    "Lung":                                  _K + r"lung",
    "Minor_Salivary_Gland":                  _K + r"salivary",
    "Muscle_Skeletal":                       _K + r"(skeletal muscle|myotube|muscle of leg)",
    "Nerve_Tibial":                          _K + r"tibial nerve",
    "Ovary":                                 _K + r"ovary",
    "Pancreas":                              _K + r"pancreas",
    "Pituitary":                             _K + r"pituitary",
    "Prostate":                              _K + r"prostate",
    "Skin_Not_Sun_Exposed_Suprapubic":       _K + r"(suprapubic|skin)",
    "Skin_Sun_Exposed_Lower_leg":            _K + r"(lower leg skin|skin of leg|skin)",
    "Small_Intestine_Terminal_Ileum":        _K + r"(ileum|small intestine)",
    "Spleen":                                _K + r"spleen",
    "Stomach":                               _K + r"(stomach|gastric)",
    "Testis":                                _K + r"testis",
    "Thyroid":                               _K + r"thyroid",
    "Uterus":                                _K + r"uterus",
    "Vagina":                                _K + r"vagina",
    "Whole_Blood":                           _K + r"(whole blood|blood|CD14|monocyte|neutrophil)",
}

#: Two of G3's 49 truth tissues cannot be expressed by Enformer at all, and are
#: deliberately left unmapped rather than fudged:
#:
#:   Brain_Anterior_cingulate_cortex_BA24 - "cingulate gyrus" appears in 12
#:     tracks, but ALL of them are CHIP:H3K* histone marks. There is no CAGE,
#:     DNase or ATAC library for it. Routing an expression argmax through a
#:     histone-mark track would be mixing assays to make the coverage number
#:     look better, which is exactly the bar-lowering EVAL_CONVENTIONS warns
#:     against.
#:   Brain_Hypothalamus - zero tracks of any kind in the 5,313.
#:
#: So G3 runs with --no-strict-coverage and its residual coverage is reported.
#: 47/49 is still a large improvement on Borzoi's 38/49.


def assert_tissue_coverage(items, tissue_idx, strict=True):
    """Fail the run if a ground-truth tissue can never be predicted.

    Mirrors modal_borzoi.assert_tissue_coverage. A tissue absent from the map,
    or whose regex matches zero tracks in this build, is an unwinnable item -
    not a model failure. Lower the bar only with --no-strict-coverage, and do
    not report that run's accuracy as Enformer's score.
    """
    truth = items["truth"].astype(str)
    unmapped = sorted(set(truth) - set(tissue_idx))
    if not unmapped:
        print(f"[coverage] OK - all {truth.nunique()} truth tissues predictable",
              flush=True)
        return
    n_bad = int(truth.isin(unmapped).sum())
    msg = (f"{n_bad}/{len(items)} items ({100.0 * n_bad / len(items):.1f}%) have "
           f"an unpredictable ground-truth tissue. Fix GTEX_TO_ENFORMER before "
           f"trusting the score. Unmapped: {unmapped}")
    if strict:
        print(f"[coverage] FATAL: {msg}", flush=True)
        raise RuntimeError(msg)
    print(f"[coverage] WARNING (non-strict): {msg}", flush=True)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class EnformerRunner:
    def __init__(self):
        import torch
        from enformer_pytorch import from_pretrained
        self.torch = torch
        print("[enformer] loading EleutherAI/enformer-official-rough ...", flush=True)
        self.model = from_pretrained(
            "EleutherAI/enformer-official-rough"
        ).cuda().eval()
        self.tracks = _tracks_df()
        print(f"[enformer] ready; {len(self.tracks)} tracks", flush=True)

    def predict(self, seq: str, track_idx=None):
        """(T,) or (T,896) prediction for one sequence, as numpy on CPU."""
        import numpy as np
        from common import one_hot
        t = self.torch
        # common.one_hot gives (4, L); Enformer wants (L, 4) float.
        x = t.from_numpy(one_hot(seq).T.copy())[None].cuda()
        with t.no_grad(), t.autocast("cuda", dtype=t.bfloat16):
            y = self.model(x, head="human")
        if isinstance(y, dict):               # older/newer API returns a dict
            y = y["human"]
        y = y[0].float().T                    # -> (tracks, bins)
        if track_idx is not None:
            y = y[t.as_tensor(np.asarray(track_idx), device=y.device)]
        return y.cpu().numpy()

    def ref_alt_delta(self, ref_seq, alt_seq, track_idx, bin_idx, flank_bins=1):
        """Mean signal over bins [bin-flank, bin+flank] for ref and alt."""
        lo, hi = max(0, bin_idx - flank_bins), min(N_BINS, bin_idx + flank_bins + 1)
        r = self.predict(ref_seq, track_idx)[:, lo:hi].mean(axis=1)
        a = self.predict(alt_seq, track_idx)[:, lo:hi].mean(axis=1)
        return r, a, (a - r)


# ---------------------------------------------------------------------------
# Per-eval scorers. Each returns a list of dicts (one row per item).
# ---------------------------------------------------------------------------

def score_g3(runner, items, fa, strict_coverage=True):
    """Per-tissue CAGE delta at the target TSS -> argmax tissue."""
    import numpy as np
    from common import fetch_window, apply_alt

    tdf = runner.tracks
    tissue_idx = {}
    for tis, pat in GTEX_TO_ENFORMER.items():
        idx = select_tracks(tdf, pat)
        if len(idx):
            tissue_idx[tis] = idx
    print(f"[G3] mapped {len(tissue_idx)}/{len(GTEX_TO_ENFORMER)} tissues to tracks",
          flush=True)
    assert_tissue_coverage(items, tissue_idx, strict=strict_coverage)

    names = list(tissue_idx)
    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "enformer_pred_tissue": None,
               "enformer_top_abs_delta": np.nan, "n_tied_at_top": 0,
               "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, r.pos, WINDOW)
            alt, ok = apply_alt(seq, off, r.ref, r.alt)
            rec["ref_ok"] = bool(ok)
            # score at the gene's TSS, not at the variant, when it is in range
            tss_off = off
            if getattr(r, "gene_tss", None) is not None and not (
                    isinstance(r.gene_tss, float) and np.isnan(r.gene_tss)):
                tss_off = off + (int(r.gene_tss) - int(r.pos))
            b = _bin_of(tss_off)
            if b is None:
                rec["note"] = "TSS outside crop"
                out.append(rec)
                continue
            all_idx = np.concatenate([tissue_idx[t] for t in names])
            ref_p = runner.predict(seq, all_idx)
            alt_p = runner.predict(alt, all_idx)
            lo, hi = max(0, b - 1), min(N_BINS, b + 2)
            d = alt_p[:, lo:hi].mean(axis=1) - ref_p[:, lo:hi].mean(axis=1)
            # split the concatenated delta vector back out per tissue
            per, k = {}, 0
            for t in names:
                w = len(tissue_idx[t])
                per[t] = float(np.mean(np.abs(d[k:k + w])))
                k += w
            vals = np.array([per[t] for t in names])
            top = float(vals.max())
            rec["enformer_pred_tissue"] = names[int(vals.argmax())]
            rec["enformer_top_abs_delta"] = top
            # tissues Enformer cannot separate tie exactly; a row with
            # n_tied_at_top > 1 was decided by iteration order, not the model.
            rec["n_tied_at_top"] = int(np.sum(vals >= top - 1e-12))
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[G3] {n}/{len(items)}", flush=True)
    return out


def score_g8(runner, items, fa):
    """Variant delta across TF ChIP tracks -> argmax factor."""
    import numpy as np
    import pandas as pd
    from common import fetch_window, apply_alt

    tdf = runner.tracks
    idx = select_tracks(tdf, r"CHIP:")
    desc = tdf["description"].astype(str).iloc[idx]
    # Enformer descriptions are "CHIP:<target>:<biosample>", e.g.
    # "CHIP:CTCF:MCF-7" or "CHIP:3xFLAG-ATF1:HEK293". Capture the TARGET only.
    #
    # An earlier version used `CHIP:([^\s]+)`, which stops at whitespace and so
    # captured "CTCF:MCF-7" - target glued to biosample. That can never equal a
    # truth label like "CTCF", and G8 scored exactly 0.000 on all 822 items.
    # Exact zero across every slice is a bug signature, not a result.
    fac = (desc.str.extract(r"CHIP:([^:]+):", expand=False)
               .str.replace(r"^(3xFLAG|eGFP|FLAG|HA)-", "", regex=True)
               .str.upper())
    # G8 asks for a transcription factor; drop the 33 histone-mark targets.
    is_hist = (fac.str.match(r"H[234][A-Z]?K?\d", na=False)
               | fac.isin(["H2AFZ", "H3F3A", "H3", "H4"]))
    groups = {}
    for pos, f, h in zip(idx, fac, is_hist):
        if isinstance(f, str) and not h and f not in (".", "NAN", ""):
            groups.setdefault(f, []).append(pos)
    print(f"[G8] {len(groups)} ChIP TF targets across {len(idx)} tracks", flush=True)
    # Report winnability: a truth TF with no track is an unwinnable item, the
    # same structural limit as G3's tissue vocabulary. Printed, not asserted,
    # so the scorer still produces the comparable rows.
    truth = set(items["truth"].astype(str).str.upper())
    miss = sorted(truth - set(groups))
    n_bad = int(items["truth"].astype(str).str.upper().isin(miss).sum())
    print(f"[G8] truth TF coverage {len(truth) - len(miss)}/{len(truth)}; "
          f"{n_bad}/{len(items)} items ({100.0 * n_bad / len(items):.1f}%) have "
          f"an unpredictable ground-truth factor", flush=True)
    if miss:
        print(f"[G8] unmapped factors: {miss}", flush=True)

    names = list(groups)
    all_idx = np.concatenate([np.asarray(groups[f]) for f in names])
    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "enformer_pred_tf": None,
               "enformer_pred_tf_top5": None, "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, r.pos, WINDOW)
            alt, ok = apply_alt(seq, off, r.ref, r.alt)
            rec["ref_ok"] = bool(ok)
            b = _bin_of(off)
            if b is None:
                rec["note"] = "variant outside crop"
                out.append(rec)
                continue
            _, _, d = runner.ref_alt_delta(seq, alt, all_idx, b)
            per, k = [], 0
            for f in names:
                w = len(groups[f])
                per.append(float(np.max(np.abs(d[k:k + w]))))
                k += w
            order = np.argsort(per)[::-1]
            rec["enformer_pred_tf"] = names[int(order[0])]
            rec["enformer_pred_tf_top5"] = "|".join(names[int(i)] for i in order[:5])
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[G8] {n}/{len(items)}", flush=True)
    return out


#: Accessibility-track selections by cell type. The ground truth is measured in
#: lymphoblastoid cells, so `lcl` is the matched readout. The others are
#: DELIBERATE MISMATCHES, used to test whether the models' performance comes
#: from cell-type proximity or merely from the architecture: same model, same
#: items, same variant - only the cell type of the readout track changes.
G9_CELLTYPES = {
    "lcl":    r"(DNASE|ATAC):.*(lymphoblastoid|GM12878|B cell)",
    "liver":  r"(DNASE|ATAC):.*(liver|hepato|HepG2)",
    "brain":  r"(DNASE|ATAC):.*(brain|cortex|cerebell|neuro)",
    "muscle": r"(DNASE|ATAC):.*(muscle|myotube|myoblast)",
    "all":    r"(DNASE|ATAC):",
}


def score_g9(runner, items, fa, cell_type: str = "lcl"):
    """DNase/ATAC delta -> sign gives open/close.

    `cell_type` selects which tissue's accessibility tracks are read. Anything
    other than "lcl" is a mismatch control (see G9_CELLTYPES).
    """
    import numpy as np
    from common import fetch_window, apply_alt

    pat = G9_CELLTYPES.get(cell_type, G9_CELLTYPES["lcl"])
    idx = select_tracks(runner.tracks, pat)
    if len(idx) == 0:
        idx = select_tracks(runner.tracks, G9_CELLTYPES["all"])
        print(f"[G9] no track matched cell_type={cell_type!r}; falling back to "
              f"all {len(idx)} accessibility tracks", flush=True)
    print(f"[G9] cell_type={cell_type} -> {len(idx)} accessibility tracks",
          flush=True)

    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "enformer_pred_direction": None,
               "enformer_signed_delta": np.nan, "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, r.pos_hg19, WINDOW)
            alt, ok = apply_alt(seq, off, r.ref_allele, r.alt_allele)
            rec["ref_ok"] = bool(ok)
            b = _bin_of(off)
            if b is None:
                rec["note"] = "variant outside crop"
                out.append(rec)
                continue
            _, _, d = runner.ref_alt_delta(seq, alt, idx, b)
            s = float(np.mean(d))
            rec["enformer_signed_delta"] = s
            # per-track deltas, so track subsets can be rescored offline
            rec["track_deltas"] = ";".join(f"{float(x):.6g}" for x in np.ravel(d))
            rec["enformer_pred_direction"] = "increase" if s > 0 else "decrease"
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[G9] {n}/{len(items)}", flush=True)
    return out


def score_variant_magnitude(runner, items, fa, gcode,
                            chrom_col="chrom", pos_col="pos",
                            ref_col="ref", alt_col="alt",
                            pattern=r"(CAGE|DNASE|ATAC):"):
    """Generic |delta| magnitude score - used for G12."""
    import numpy as np
    from common import fetch_window, apply_alt

    idx = select_tracks(runner.tracks, pattern)
    print(f"[{gcode}] {len(idx)} tracks match {pattern}", flush=True)
    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "enformer_abs_delta": np.nan,
               "enformer_max_abs_delta": np.nan, "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, getattr(r, chrom_col),
                                    getattr(r, pos_col), WINDOW)
            alt, ok = apply_alt(seq, off, getattr(r, ref_col), getattr(r, alt_col))
            rec["ref_ok"] = bool(ok)
            b = _bin_of(off)
            if b is None:
                rec["note"] = "variant outside crop"
                out.append(rec)
                continue
            _, _, d = runner.ref_alt_delta(seq, alt, idx, b)
            rec["enformer_abs_delta"] = float(np.mean(np.abs(d)))
            rec["enformer_max_abs_delta"] = float(np.max(np.abs(d)))
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[{gcode}] {n}/{len(items)}", flush=True)
    return out


def score_g7(runner, items, fa, tss):
    """Scramble the element -> CAGE delta at each candidate TSS -> argmax gene."""
    import numpy as np
    import random
    from common import fetch_window, parse_candidates

    idx = select_tracks(runner.tracks, r"CAGE:")
    print(f"[G7] {len(idx)} CAGE tracks", flush=True)
    sym2row = {r.symbol: r for r in tss.itertuples(index=False)}

    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "enformer_pred_gene": None,
               "n_candidates": 0, "note": ""}
        try:
            cands = parse_candidates(getattr(r, "candidates", None))
            rec["n_candidates"] = len(cands)
            if not cands:
                rec["note"] = "no candidates"
                out.append(rec)
                continue
            centre = int((int(r.start) + int(r.end)) // 2)
            seq, off = fetch_window(fa, r.chrom, centre, WINDOW)
            lo = max(0, off - (int(r.end) - int(r.start)) // 2)
            hi = min(len(seq), lo + (int(r.end) - int(r.start)))
            body = list(seq[lo:hi])
            random.Random(0).shuffle(body)
            scr = seq[:lo] + "".join(body) + seq[hi:]

            best, best_v = None, -np.inf
            for g in cands:
                row = sym2row.get(g)
                if row is None:
                    continue
                b = _bin_of(off + (int(row.tss) - centre))
                if b is None:
                    continue
                _, _, d = runner.ref_alt_delta(seq, scr, idx, b)
                v = float(np.mean(np.abs(d)))
                if v > best_v:
                    best, best_v = g, v
            if best is None:
                rec["note"] = "no candidate TSS resolvable in window"
            rec["enformer_pred_gene"] = best
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 10 == 0:
            print(f"[G7] {n}/{len(items)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Modal entrypoints
# ---------------------------------------------------------------------------

@app.function(volumes={"/cache": cache}, timeout=2 * 60 * 60)
def prepare_genome(assembly: str):
    """Fetch and index one assembly BEFORE the fan-out.

    `starmap` starts every eval at once and they all mount this one volume, so
    without a prewarm each container races to pull the same 3 GB genome.
    """
    from common import genome_path
    p = genome_path(assembly)
    cache.commit()
    return p


_NEEDS_TSS = {"G7", "G11"}


@app.function(volumes={"/cache": cache}, timeout=2 * 60 * 60)
def prepare_tss(assembly: str):
    from common import tss_table
    n = len(tss_table(assembly))
    cache.commit()
    return n


@app.function(volumes={"/cache": cache}, timeout=30 * 60)
def dump_vocab():
    """Return the track table as CSV text, for building/auditing the maps."""
    df = _tracks_df()
    return df.to_csv(index=False).encode()


def _prewarm(codes):
    from common import GENOME_BY_EVAL
    need = sorted({GENOME_BY_EVAL.get(c) for c in codes} - {None})
    if need:
        print(f"[prewarm] ensuring genomes: {', '.join(need)}", flush=True)
        for a, p in zip(need, prepare_genome.map(need)):
            print(f"[prewarm] {a} ready ({p})", flush=True)
    tss = sorted({GENOME_BY_EVAL.get(c) for c in codes if c in _NEEDS_TSS} - {None})
    if tss:
        print(f"[prewarm] ensuring TSS tables: {', '.join(tss)}", flush=True)
        for a, n in zip(tss, prepare_tss.map(tss)):
            print(f"[prewarm] TSS {a} ready ({n} symbols)", flush=True)


@app.function(gpu="H100", volumes={"/cache": cache}, timeout=10 * 60 * 60,
              memory=65536)
def run_eval(gcode: str, limit: int = 0, strict_coverage: bool = True,
             cell_type: str = "lcl"):
    import pandas as pd
    from common import (load_items, open_genome, tss_table, GENOME_BY_EVAL)

    items = load_items("/items", gcode)
    if limit:
        items = items.head(limit)
    print(f"[{gcode}] {len(items)} items", flush=True)

    assembly = GENOME_BY_EVAL.get(gcode)
    fa = open_genome(assembly) if assembly else None
    runner = EnformerRunner()

    if gcode == "G3":
        rows = score_g3(runner, items, fa, strict_coverage=strict_coverage)
    elif gcode == "G7":
        rows = score_g7(runner, items, fa, tss_table(assembly))
    elif gcode == "G8":
        rows = score_g8(runner, items, fa)
    elif gcode == "G9":
        rows = score_g9(runner, items, fa, cell_type=cell_type)
    elif gcode in ("G12", "G12U"):
        rows = score_variant_magnitude(runner, items, fa, gcode)
    else:
        raise ValueError(f"no Enformer scorer defined for {gcode}")

    cache.commit()
    return pd.DataFrame(rows).to_csv(index=False).encode()


@app.local_entrypoint()
def main(evals: str = "G12,G9,G8,G3", limit: int = 0,
         strict_coverage: bool = True, vocab: bool = False,
         cell_type: str = "lcl", tag: str = ""):
    out_dir = "neural_baselines"
    os.makedirs(out_dir, exist_ok=True)

    if vocab:
        blob = dump_vocab.remote()
        p = os.path.join(out_dir, "enformer_vocab.csv")
        with open(p, "wb") as fh:
            fh.write(blob)
        print(f"wrote {p}")
        return

    codes = [c.strip().upper() for c in evals.split(",") if c.strip()]
    _prewarm(codes)
    args = [(c, limit, strict_coverage, cell_type) for c in codes]
    for code, blob in zip(codes, run_eval.starmap(args)):
        suffix = "" if cell_type == "lcl" else f"_{cell_type}"
        p = os.path.join(out_dir, f"{code.lower()}_baseline_enformer{suffix}{tag}.csv")
        with open(p, "wb") as fh:
            fh.write(blob)
        print(f"wrote {p}")
