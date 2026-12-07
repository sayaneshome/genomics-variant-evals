"""
Borzoi specialist baseline on Modal.

    modal run modal_borzoi.py --evals G3,G7,G8,G9,G12

Run from the project directory (the one holding the g*_items.csv files).

Writes `neural_baselines/g*_baseline_borzoi.csv` locally, one row per item,
in the schema the eval harness expects (item_id + score columns).

What Borzoi is asked, per eval
------------------------------
G3  per-tissue signed RNA delta at the target TSS -> argmax tissue
G7  in-silico scramble of the element -> RNA delta at each candidate TSS -> argmax gene
G8  variant delta across TF ChIP tracks -> argmax factor
G9  variant delta across DNase/ATAC tracks in LCL -> sign = open/close
G11 in-silico mutagenesis at the lead SNP -> mean |RNA delta| per candidate TSS -> argmax gene
G12 variant delta magnitude across all tracks -> continuous effect-size score
G1  variant delta magnitude across CAGE/DNase tracks (if g1_items.csv is supplied)
G2  signed RNA delta at the target TSS in the matched tissue (if g2_items.csv is supplied)

Borzoi geometry (fixed, not configurable): 524,288 bp one-hot input ->
(7611 human tracks x 6144 bins) of 32 bp, covering the central 196,608 bp.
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
    "<file> was modified during build process". Per-file mounts also keep the
    predictions/scores/notes files out of the image.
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

APP_NAME = "genomics-eval-borzoi"

cache = modal.Volume.from_name("genomics-eval-cache", create_if_missing=True)

image = _with_items(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget")
    .pip_install(
        "torch==2.4.1",
        "numpy<2",
        "pandas",
        "pyarrow",
        "pyfaidx",
        "borzoi-pytorch",
    )
    .env({"EVAL_CACHE": "/cache", "HF_HOME": "/cache/hf"})
    .add_local_python_source("common")
)

app = modal.App(APP_NAME, image=image)

WINDOW = 524_288
N_BINS = 6_144
BIN = 32
CROP = (WINDOW - N_BINS * BIN) // 2          # 163,840 bp trimmed each side


def _bin_of(offset_in_window: int):
    """Input-window offset -> output bin index, or None if outside the crop."""
    b = (int(offset_in_window) - CROP) // BIN
    return int(b) if 0 <= b < N_BINS else None


# ---------------------------------------------------------------------------
# Track selection
# ---------------------------------------------------------------------------

def _tracks_df():
    """Borzoi's track metadata table, however this version exposes it."""
    import pandas as pd
    try:
        from borzoi_pytorch.pytorch_borzoi_model import TRACKS_DF
        if TRACKS_DF is not None and len(TRACKS_DF):
            return TRACKS_DF.reset_index(drop=True)
    except Exception as e:                       # pragma: no cover
        print(f"[tracks] TRACKS_DF import failed: {e}", flush=True)
    raise RuntimeError(
        "Could not load Borzoi track metadata. Inspect "
        "`import borzoi_pytorch; dir(borzoi_pytorch)` in the container."
    )


def _text_col(df):
    """Concatenate the descriptive string columns so one regex can match them."""
    import pandas as pd
    from pandas.api import types as pdt
    # Select by "is this column text", NOT by `dtype == object`. pandas 3 (and
    # pandas 2 with the pyarrow string backend, which `pyarrow` in this image
    # enables) gives string columns dtype `str`/StringDtype rather than
    # `object`. The old check then found zero columns and raised
    # "no text columns in track table" on a table that is mostly text:
    # ['index','identifier','file','clip','clip_soft','scale','sum_stat',
    #  'strand_pair','description'].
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


#: GTEx tissue id -> regex matching Borzoi RNA track descriptions.
#:
#: MUST cover the full 49-tissue keyspace of g3_items.csv `nes_vector`. Any
#: tissue missing here is a ground-truth label the scorer can never emit, which
#: silently converts those items into guaranteed misses and understates Borzoi.
#: An earlier 34-entry draft of this map made 142/701 items (20.3%) unwinnable
#: by construction - `assert_tissue_coverage` below now fails the run instead.
#:
#: Patterns are ordered most-specific-first within each organ so that, e.g.,
#: cerebellar hemisphere does not collapse into generic cerebellum. The two
#: skin depots are genuinely indistinguishable in Borzoi's track vocabulary and
#: are disambiguated by sun-exposure keyword with distinct fallbacks, so they
#: cannot silently tie.
GTEX_TO_BORZOI = {
    "Adipose_Subcutaneous": r"RNA:.*subcutaneous adipose",
    "Adipose_Visceral_Omentum": r"RNA:.*(omentum|visceral adipose)",
    "Adrenal_Gland": r"RNA:.*adrenal",
    "Artery_Aorta": r"RNA:.*aorta",
    "Artery_Coronary": r"RNA:.*coronary",
    "Artery_Tibial": r"RNA:.*tibial artery",
    "Brain_Amygdala": r"RNA:.*amygdala",
    "Brain_Anterior_cingulate_cortex_BA24": r"RNA:.*cingulate",
    "Brain_Caudate_basal_ganglia": r"RNA:.*caudate",
    "Brain_Cerebellar_Hemisphere": r"RNA:.*cerebellar hemisphere",
    "Brain_Cerebellum": r"RNA:.*cerebellum",
    "Brain_Cortex": r"RNA:.*(cortex|neocortex)",
    "Brain_Frontal_Cortex_BA9": r"RNA:.*frontal cortex",
    "Brain_Hippocampus": r"RNA:.*hippocamp",
    "Brain_Hypothalamus": r"RNA:.*hypothalam",
    "Brain_Nucleus_accumbens_basal_ganglia": r"RNA:.*accumbens",
    "Brain_Putamen_basal_ganglia": r"RNA:.*putamen",
    "Brain_Spinal_cord_cervical_c-1": r"RNA:.*spinal cord",
    "Brain_Substantia_nigra": r"RNA:.*(substantia nigra|nigra)",
    "Breast_Mammary_Tissue": r"RNA:.*(breast|mammary)",
    "Cells_Cultured_fibroblasts": r"RNA:.*fibroblast",
    "Cells_EBV-transformed_lymphocytes": r"RNA:.*(lymphoblast|GM12878|B.cell)",
    "Colon_Sigmoid": r"RNA:.*sigmoid colon",
    "Colon_Transverse": r"RNA:.*transverse colon",
    "Esophagus_Gastroesophageal_Junction": r"RNA:.*(gastroesophageal|esophagogastric)",
    "Esophagus_Mucosa": r"RNA:.*esophagus.*mucosa",
    "Esophagus_Muscularis": r"RNA:.*esophagus.*muscularis",
    "Heart_Atrial_Appendage": r"RNA:.*(atrial|right atrium)",
    "Heart_Left_Ventricle": r"RNA:.*ventricle",
    "Kidney_Cortex": r"RNA:.*kidney",
    "Liver": r"RNA:.*liver",
    "Lung": r"RNA:.*lung",
    "Minor_Salivary_Gland": r"RNA:.*salivary",
    "Muscle_Skeletal": r"RNA:.*skeletal muscle",
    "Nerve_Tibial": r"RNA:.*(tibial nerve|nerve)",
    "Ovary": r"RNA:.*ovary",
    "Pancreas": r"RNA:.*pancreas",
    "Pituitary": r"RNA:.*pituitary",
    "Prostate": r"RNA:.*prostate",
    "Skin_Not_Sun_Exposed_Suprapubic": r"RNA:.*(suprapubic|not sun exposed|skin.*lower leg)",
    "Skin_Sun_Exposed_Lower_leg": r"RNA:.*(sun exposed|skin.*leg|skin)",
    "Small_Intestine_Terminal_Ileum": r"RNA:.*(ileum|small intestine)",
    "Spleen": r"RNA:.*spleen",
    "Stomach": r"RNA:.*stomach",
    "Testis": r"RNA:.*testis",
    "Thyroid": r"RNA:.*thyroid",
    "Uterus": r"RNA:.*uterus",
    "Vagina": r"RNA:.*vagina",
    "Whole_Blood": r"RNA:.*blood",
}


def assert_tissue_coverage(items, tissue_idx, strict=True):
    """Fail loudly if ground-truth tissues cannot be predicted.

    Two distinct failures are checked:
      1. a truth label with no regex in GTEX_TO_BORZOI at all;
      2. a regex that matched zero Borzoi tracks in this build.
    Either makes those items unwinnable regardless of Borzoi's real signal, so
    the measured accuracy would understate the specialist. Returns the set of
    unscorable truth labels.
    """
    truths = set(map(str, items["truth"].unique()))
    unmapped = sorted(truths - set(GTEX_TO_BORZOI))
    unmatched = sorted(t for t in truths
                       if t in GTEX_TO_BORZOI and t not in tissue_idx)
    bad = set(unmapped) | set(unmatched)
    n_bad = int(items["truth"].astype(str).isin(bad).sum())

    if unmapped:
        print(f"[G3] FATAL: {len(unmapped)} truth tissues absent from "
              f"GTEX_TO_BORZOI: {unmapped}", flush=True)
    if unmatched:
        print(f"[G3] FATAL: {len(unmatched)} tissues whose regex matched no "
              f"Borzoi track: {unmatched}", flush=True)
    if bad:
        msg = (f"[G3] {n_bad}/{len(items)} items ({100*n_bad/len(items):.1f}%) "
               f"have an unpredictable ground-truth tissue. Fix GTEX_TO_BORZOI "
               f"before trusting the G3 specialist number.")
        if strict:
            raise RuntimeError(msg)
        print(msg, flush=True)
    else:
        print(f"[G3] tissue coverage OK: all {len(truths)} truth labels "
              f"are predictable", flush=True)
    return bad


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class BorzoiRunner:
    def __init__(self, replicate=0):
        import torch
        from borzoi_pytorch import Borzoi
        self.torch = torch
        print(f"[borzoi] loading replicate {replicate} ...", flush=True)
        self.model = Borzoi.from_pretrained(
            f"johahi/borzoi-replicate-{replicate}"
        ).cuda().eval()
        self.tracks = _tracks_df()
        print(f"[borzoi] ready; {len(self.tracks)} tracks", flush=True)

    def predict(self, seq: str, track_idx=None):
        """(T,) or (T,6144) prediction for one sequence. Returns numpy on CPU."""
        import numpy as np
        from common import one_hot
        t = self.torch
        x = t.from_numpy(one_hot(seq))[None].cuda()
        with t.no_grad(), t.autocast("cuda", dtype=t.bfloat16):
            y = self.model(x)
        y = y[0].float()
        if track_idx is not None:
            y = y[t.as_tensor(np.asarray(track_idx), device=y.device)]
        return y.cpu().numpy()

    def ref_alt_delta(self, ref_seq, alt_seq, track_idx, bin_idx, flank_bins=1):
        """Mean signal over bins [bin-flank, bin+flank] for ref and alt."""
        import numpy as np
        lo, hi = max(0, bin_idx - flank_bins), min(N_BINS, bin_idx + flank_bins + 1)
        r = self.predict(ref_seq, track_idx)[:, lo:hi].mean(axis=1)
        a = self.predict(alt_seq, track_idx)[:, lo:hi].mean(axis=1)
        return r, a, (a - r)


# ---------------------------------------------------------------------------
# Per-eval scorers. Each returns a list of dicts (one per item).
# ---------------------------------------------------------------------------

def score_g3(runner, items, fa, strict_coverage=True):
    """Per-tissue RNA delta at the target TSS -> argmax tissue."""
    import numpy as np
    from common import fetch_window, apply_alt

    tdf = runner.tracks
    tissue_idx = {}
    for tis, pat in GTEX_TO_BORZOI.items():
        idx = select_tracks(tdf, pat)
        if len(idx):
            tissue_idx[tis] = idx
    print(f"[G3] mapped {len(tissue_idx)}/{len(GTEX_TO_BORZOI)} tissues to tracks", flush=True)
    assert_tissue_coverage(items, tissue_idx, strict=strict_coverage)

    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "borzoi_pred_tissue": None,
               "borzoi_top_abs_delta": np.nan, "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, r.pos, WINDOW)
            alt, ok = apply_alt(seq, off, r.ref, r.alt)
            rec["ref_ok"] = bool(ok)
            tss_off = off + (int(r.gene_tss) - int(r.pos))
            b = _bin_of(tss_off)
            if b is None:
                rec["note"] = "TSS outside Borzoi output crop"
                out.append(rec); continue
            allidx = np.unique(np.concatenate(list(tissue_idx.values())))
            pos_of = {t: i for i, t in enumerate(allidx)}
            rr, aa, dd = runner.ref_alt_delta(seq, alt, allidx, b)
            per_tissue = {}
            for tis, idx in tissue_idx.items():
                sel = [pos_of[i] for i in idx]
                per_tissue[tis] = float(np.mean(dd[sel]))
            best = max(per_tissue, key=lambda k: abs(per_tissue[k]))
            top = abs(per_tissue[best])
            # Tissues Borzoi cannot distinguish (identical matching track sets)
            # produce identical deltas; record the tie width so a lucky
            # first-key argmax is not mistaken for a prediction.
            tied = [k for k, v in per_tissue.items() if abs(abs(v) - top) < 1e-12]
            rec["borzoi_pred_tissue"] = best
            rec["borzoi_top_abs_delta"] = top
            rec["n_tied_at_top"] = len(tied)
            rec["tied_tissues"] = "|".join(sorted(tied)) if len(tied) > 1 else ""
            rec["borzoi_delta_vector"] = json.dumps(
                {k: round(v, 6) for k, v in per_tissue.items()})
        except Exception as e:
            rec["note"] = f"{type(e).__name__}: {e}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[G3] {n}/{len(items)}", flush=True)
    return out


def score_g7(runner, items, fa, tss):
    """Scramble the element; RNA delta at each candidate TSS -> argmax gene."""
    import numpy as np
    from common import fetch_window, parse_candidates

    rng = np.random.default_rng(0)
    rna = select_tracks(runner.tracks, r"RNA:")
    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "borzoi_pred_gene": None,
               "borzoi_top_abs_delta": np.nan, "n_scored": 0, "note": ""}
        try:
            mid = int(r.element_mid)
            seq, off = fetch_window(fa, r.chrom, mid, WINDOW)
            s, e = int(r.element_start), int(r.element_end)
            lo = off + (s - mid)
            hi = off + (e - mid)
            lo, hi = max(0, lo), min(WINDOW, hi)
            if hi <= lo:
                rec["note"] = "element outside window"; out.append(rec); continue
            elem = list(seq[lo:hi])
            rng.shuffle(elem)
            mut = seq[:lo] + "".join(elem) + seq[hi:]

            cands = parse_candidates(getattr(r, "candidates", ""))
            deltas = {}
            for g in cands:
                row = tss[tss.symbol == g]
                if not len(row):
                    continue
                gt = int(row.tss.iloc[0])
                b = _bin_of(off + (gt - mid))
                if b is None:
                    continue
                rr, aa, dd = runner.ref_alt_delta(seq, mut, rna, b)
                deltas[g] = float(np.mean(np.abs(dd)))
            if deltas:
                best = max(deltas, key=lambda k: deltas[k])
                rec["borzoi_pred_gene"] = best
                rec["borzoi_top_abs_delta"] = deltas[best]
                rec["n_scored"] = len(deltas)
                rec["borzoi_delta_vector"] = json.dumps(
                    {k: round(v, 6) for k, v in deltas.items()})
            else:
                rec["note"] = "no candidate TSS resolvable in window"
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 10 == 0:
            print(f"[G7] {n}/{len(items)}", flush=True)
    return out


def score_g8(runner, items, fa):
    """Variant delta across TF ChIP tracks -> argmax factor."""
    import re
    import numpy as np
    from common import fetch_window, apply_alt

    tdf = runner.tracks
    text = _text_col(tdf)
    chip = select_tracks(tdf, r"CHIP:")
    # factor name = the token after 'CHIP:' in the description
    fac = {}
    for i in chip:
        m = re.search(r"CHIP:\s*([A-Za-z0-9_.\-]+)", str(text.iloc[i]), re.I)
        if m:
            fac.setdefault(m.group(1).upper(), []).append(i)
    print(f"[G8] {len(fac)} ChIP factors across {len(chip)} tracks", flush=True)

    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "borzoi_pred_tf": None,
               "borzoi_pred_tf_top5": None, "borzoi_top_abs_delta": np.nan,
               "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, r.pos, WINDOW)
            alt, ok = apply_alt(seq, off, r.ref, r.alt)
            rec["ref_ok"] = bool(ok)
            b = _bin_of(off)
            if b is None:
                rec["note"] = "variant outside crop"; out.append(rec); continue
            allidx = np.unique(np.concatenate([np.asarray(v) for v in fac.values()]))
            pos_of = {t: i for i, t in enumerate(allidx)}
            rr, aa, dd = runner.ref_alt_delta(seq, alt, allidx, b)
            per_tf = {f: float(np.mean(np.abs(dd[[pos_of[i] for i in idx]])))
                      for f, idx in fac.items()}
            rank = sorted(per_tf, key=lambda k: per_tf[k], reverse=True)
            rec["borzoi_pred_tf"] = rank[0]
            rec["borzoi_pred_tf_top5"] = "|".join(rank[:5])
            rec["borzoi_top_abs_delta"] = per_tf[rank[0]]
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[G8] {n}/{len(items)}", flush=True)
    return out


def score_g9(runner, items, fa):
    """DNase/ATAC delta in LCL -> sign gives increase/decrease."""
    import numpy as np
    from common import fetch_window, apply_alt

    idx = select_tracks(runner.tracks, r"(DNASE|ATAC):.*(GM12878|lymphoblast|B.cell)")
    if len(idx) == 0:
        idx = select_tracks(runner.tracks, r"(DNASE|ATAC):")
        print("[G9] no LCL-specific accessibility track; using all DNase/ATAC", flush=True)
    print(f"[G9] {len(idx)} accessibility tracks", flush=True)

    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "borzoi_signed_delta": np.nan,
               "borzoi_pred_direction": None, "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, getattr(r, "pos_hg19"), WINDOW)
            alt, ok = apply_alt(seq, off, r.ref_allele, r.alt_allele)
            rec["ref_ok"] = bool(ok)
            b = _bin_of(off)
            if b is None:
                rec["note"] = "variant outside crop"; out.append(rec); continue
            rr, aa, dd = runner.ref_alt_delta(seq, alt, idx, b)
            d = float(np.mean(dd))
            rec["borzoi_signed_delta"] = d
            rec["borzoi_pred_direction"] = "increase" if d > 0 else "decrease"
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[G9] {n}/{len(items)}", flush=True)
    return out


def score_g11(runner, items, fa, tss):
    """In-silico mutagenesis at the lead SNP -> mean |RNA delta| per candidate TSS."""
    import numpy as np
    from common import fetch_window, parse_candidates

    rna = select_tracks(runner.tracks, r"RNA:")
    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "borzoi_pred_gene": None,
               "borzoi_top_abs_delta": np.nan, "n_scored": 0, "note": ""}
        try:
            pos = int(r.pos)
            seq, off = fetch_window(fa, r.chrom, pos, WINDOW)
            base = seq[off]
            muts = [b for b in "ACGT" if b != base]
            cands = parse_candidates(getattr(r, "cand_syms", ""))
            acc = {}
            for mb in muts:
                alt = seq[:off] + mb + seq[off + 1:]
                for g in cands:
                    row = tss[tss.symbol == g]
                    if not len(row):
                        continue
                    b = _bin_of(off + (int(row.tss.iloc[0]) - pos))
                    if b is None:
                        continue
                    rr, aa, dd = runner.ref_alt_delta(seq, alt, rna, b)
                    acc.setdefault(g, []).append(float(np.mean(np.abs(dd))))
            per_gene = {g: float(np.mean(v)) for g, v in acc.items()}
            if per_gene:
                best = max(per_gene, key=lambda k: per_gene[k])
                rec["borzoi_pred_gene"] = best
                rec["borzoi_top_abs_delta"] = per_gene[best]
                rec["n_scored"] = len(per_gene)
                rec["borzoi_delta_vector"] = json.dumps(
                    {k: round(v, 6) for k, v in per_gene.items()})
            else:
                rec["note"] = "no candidate TSS resolvable in window"
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 5 == 0:
            print(f"[G11] {n}/{len(items)}", flush=True)
    return out


def score_variant_magnitude(runner, items, fa, gcode,
                            chrom_col="chrom", pos_col="pos",
                            ref_col="ref", alt_col="alt",
                            pattern=r"(RNA|CAGE|DNASE|ATAC):"):
    """Generic |delta| magnitude score - used for G12 and G1."""
    import numpy as np
    from common import fetch_window, apply_alt

    idx = select_tracks(runner.tracks, pattern)
    print(f"[{gcode}] {len(idx)} tracks match {pattern}", flush=True)
    out = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "borzoi_abs_delta": np.nan,
               "borzoi_max_abs_delta": np.nan, "ref_ok": None, "note": ""}
        try:
            seq, off = fetch_window(fa, getattr(r, chrom_col), getattr(r, pos_col), WINDOW)
            alt, ok = apply_alt(seq, off, getattr(r, ref_col), getattr(r, alt_col))
            rec["ref_ok"] = bool(ok)
            b = _bin_of(off)
            if b is None:
                rec["note"] = "variant outside crop"; out.append(rec); continue
            rr, aa, dd = runner.ref_alt_delta(seq, alt, idx, b)
            rec["borzoi_abs_delta"] = float(np.mean(np.abs(dd)))
            rec["borzoi_max_abs_delta"] = float(np.max(np.abs(dd)))
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        out.append(rec)
        if n % 25 == 0:
            print(f"[{gcode}] {n}/{len(items)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Modal entrypoints
# ---------------------------------------------------------------------------

@app.function(gpu="H100", volumes={"/cache": cache}, timeout=10 * 60 * 60,
              memory=65536)
def run_eval(gcode: str, limit: int = 0, replicate: int = 0,
             strict_coverage: bool = True) -> bytes:
    import pandas as pd
    from common import (load_items, open_genome, GENOME_BY_EVAL, tss_table)

    gcode = gcode.upper()
    items = load_items("/items", gcode)
    if limit:
        items = items.head(limit)
    print(f"[{gcode}] {len(items)} items", flush=True)

    assembly = GENOME_BY_EVAL.get(gcode, "hg38")
    fa = open_genome(assembly)
    runner = BorzoiRunner(replicate=replicate)

    if gcode == "G3":
        rows = score_g3(runner, items, fa, strict_coverage=strict_coverage)
    elif gcode == "G7":
        rows = score_g7(runner, items, fa, tss_table(assembly))
    elif gcode == "G8":
        rows = score_g8(runner, items, fa)
    elif gcode == "G9":
        rows = score_g9(runner, items, fa)
    elif gcode == "G11":
        rows = score_g11(runner, items, fa, tss_table(assembly))
    elif gcode in ("G12", "G12U"):
        rows = score_variant_magnitude(runner, items, fa, gcode)
    elif gcode == "G1":
        rows = score_variant_magnitude(runner, items, fa, "G1")
    elif gcode == "G2":
        rows = score_variant_magnitude(runner, items, fa, "G2", pattern=r"RNA:")
    else:
        raise ValueError(f"no Borzoi scorer defined for {gcode}")

    cache.commit()
    return pd.DataFrame(rows).to_csv(index=False).encode()


@app.function(volumes={"/cache": cache}, timeout=2 * 60 * 60)
def prepare_genome(assembly: str):
    """Fetch and index one assembly BEFORE the fan-out.

    `starmap` starts every eval at once and they all mount this one volume, so
    without a prewarm each container races to pull the same 3 GB genome. One
    container doing it first turns that into a cache hit for the rest.
    """
    from common import genome_path
    p = genome_path(assembly)
    cache.commit()
    return p


#: Evals whose scorer needs the GENCODE TSS table (G7/G11 argmax over candidate
#: genes). Warmed up front for the same reason as the genomes.
_NEEDS_TSS = {"G7", "G11"}


@app.function(volumes={"/cache": cache}, timeout=2 * 60 * 60)
def prepare_tss(assembly: str):
    from common import tss_table
    n = len(tss_table(assembly))
    cache.commit()
    return n


def _prewarm(codes, skip: bool = False):
    """Ensure every assembly these evals need is in the volume before fan-out."""
    from common import GENOME_BY_EVAL
    if skip:
        return
    need = sorted({GENOME_BY_EVAL.get(c) for c in codes} - {None})
    if not need:
        return
    print(f"[prewarm] ensuring genomes: {', '.join(need)}", flush=True)
    for a, p in zip(need, prepare_genome.map(need)):
        print(f"[prewarm] {a} ready ({p})", flush=True)

    # G7/G11 also parse a GENCODE GTF into a TSS parquet - another shared
    # cache entry several containers would otherwise race to build.
    tss = sorted({GENOME_BY_EVAL.get(c) for c in codes if c in _NEEDS_TSS} - {None})
    if tss:
        print(f"[prewarm] ensuring TSS tables: {', '.join(tss)}", flush=True)
        for a, n in zip(tss, prepare_tss.map(tss)):
            print(f"[prewarm] TSS {a} ready ({n} symbols)", flush=True)


@app.local_entrypoint()
def main(evals: str = "G3,G7,G8,G9,G12", limit: int = 0, replicate: int = 0,
         strict_coverage: bool = True, tag: str = ""):
    out_dir = "neural_baselines"
    os.makedirs(out_dir, exist_ok=True)
    codes = [c.strip().upper() for c in evals.split(",") if c.strip()]
    _prewarm(codes)
    args = [(c, limit, replicate, strict_coverage) for c in codes]
    for code, blob in zip(codes, run_eval.starmap(args)):
        p = os.path.join(out_dir, f"{code.lower()}_baseline_borzoi{tag}.csv")
        with open(p, "wb") as fh:
            fh.write(blob)
        print(f"wrote {p}")
