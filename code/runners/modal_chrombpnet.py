"""
ChromBPNet specialist baseline on Modal.

    modal run modal_chrombpnet.py --evals G9,G12

Run from the project directory (the one holding the g*_items.csv files).

Writes `neural_baselines/g*_baseline_chrombpnet.csv` locally, one row per item.

Why ChromBPNet is here
----------------------
Licence: **MIT** (`kundajelab/chrombpnet`), and the trained models used here are
the ENCODE-released GM12878 ATAC-seq bundle (experiment ENCSR389HIH, trained on
ENCSR637XSC), downloaded from the ENCODE portal. Commercially usable.

It is the most *cell-type-matched* predictor in this programme for G9. G9's
ground truth is Tehranchi 2019 pooled-LCL allelic ATAC-seq; GM12878 is an LCL,
and these are ATAC models. Borzoi and Enformer answer G9 from whichever of
their thousands of tracks happen to look LCL-ish; ChromBPNet answers it from a
model trained on exactly that assay in exactly that cell type, at base
resolution.

Scope - deliberately narrow
---------------------------
G9   signed log fold-change in predicted ATAC counts -> sign = open/close
G12  |log fold-change| as a variant effect-size magnitude

ChromBPNet is NOT run on G3, G7, G8 or G11, and that is a limitation of the
model, not an oversight:
  * it has no tissue panel - it is one cell type, so G3's argmax-over-49-tissues
    is not expressible;
  * it predicts accessibility only, never a TF identity, so G8's argmax-over-TF
    is not expressible (naming the factor would require the TF-MODISCO
    contribution-score pipeline, a different piece of work);
  * it has no gene/expression head, so G7 and G11 are not expressible.

Assembly note: unlike a coordinate-based API, ChromBPNet consumes raw sequence,
so it is assembly-agnostic. G9's items carry `pos_hg19` and `common.py` maps G9
to hg19, so the sequence context is fetched from hg19 and is correct as-is. No
liftover is needed or performed.

Geometry (fixed): 2,114 bp one-hot input -> (1000 profile logits, 1 logcount).
Five folds are averaged; the bias-corrected `chrombpnet_nobias` model is used,
which the bundle's own README marks "use for all biological discovery".
"""

from __future__ import annotations

import os
import glob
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


APP_NAME = "genomics-eval-chrombpnet"

cache = modal.Volume.from_name("genomics-eval-cache", create_if_missing=True)

image = _with_items(
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("curl", "tar")
    .pip_install(
        # Same TF/Keras pinning as the SpliceAI image, and for the same reason:
        # keras must match the TensorFlow minor version or these bundled .h5
        # models fail to load under Keras 3.
        "tensorflow==2.15.0",
        "keras==2.15.0",
        "numpy<2",
        "pandas",
        "pyarrow",
        "pyfaidx",
    )
    .env({"EVAL_CACHE": "/cache", "TF_CPP_MIN_LOG_LEVEL": "3"})
    .add_local_python_source("common")
)

app = modal.App(APP_NAME, image=image)

WINDOW = 2_114          # ChromBPNet's fixed input length
PROFILE_LEN = 1_000     # profile head output width
N_FOLDS = 5

#: ENCODE GM12878 ATAC-seq ChromBPNet bundle (ENCSR389HIH / ENCSR637XSC).
MODEL_URL = ("https://www.encodeproject.org/files/ENCFF142IOR/"
             "@@download/ENCFF142IOR.tar.gz")
MODEL_DIR = "/cache/chrombpnet/gm12878_atac"
ENCID = "ENCSR637XSC"


def _ensure_models():
    """Download+extract the ENCODE model bundle into the volume, once."""
    import subprocess
    import uuid

    os.makedirs(MODEL_DIR, exist_ok=True)
    probe = os.path.join(
        MODEL_DIR, f"fold_0/model.chrombpnet_nobias.fold_0.{ENCID}.h5")
    if os.path.exists(probe):
        return
    tgz = os.path.join(MODEL_DIR, "models.tar.gz")
    if not os.path.exists(tgz):
        # Atomic publish - several containers share this volume under starmap,
        # and a half-written file under the canonical name reads as complete.
        tmp = f"{tgz}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
        print("[chrombpnet] downloading ENCODE model bundle ...", flush=True)
        try:
            subprocess.run(["curl", "-sL", "--retry", "3", "-o", tmp, MODEL_URL],
                           check=True)
            os.replace(tmp, tgz)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    print("[chrombpnet] extracting ...", flush=True)
    subprocess.run(["tar", "-xzf", tgz, "-C", MODEL_DIR], check=True)


def _softmax(x):
    """Row-wise softmax, exactly as the model bundle's README specifies."""
    import numpy as np
    n = x - np.mean(x, axis=1, keepdims=True)
    return np.exp(n) / np.sum(np.exp(n), axis=1, keepdims=True)


class ChromBPNetRunner:
    def __init__(self, folds=N_FOLDS):
        import tensorflow as tf
        from tensorflow.keras.utils import get_custom_objects
        from tensorflow.keras.models import load_model

        _ensure_models()
        # The bundle's .h5 files reference `tf` inside Lambda layers, so it has
        # to be registered as a custom object before load_model.
        get_custom_objects().update({"tf": tf})

        self.tf = tf
        self.models = []
        for i in range(folds):
            p = os.path.join(
                MODEL_DIR, f"fold_{i}/model.chrombpnet_nobias.fold_{i}.{ENCID}.h5")
            if not os.path.exists(p):
                print(f"[chrombpnet] WARNING: missing {p}", flush=True)
                continue
            self.models.append(load_model(p, compile=False))
        if not self.models:
            raise RuntimeError(f"no chrombpnet_nobias models found in {MODEL_DIR}")
        print(f"[chrombpnet] ready; {len(self.models)} folds "
              f"(bias-corrected GM12878 ATAC)", flush=True)

    def predict(self, seqs):
        """[(logits (N,1000), logcounts (N,)) averaged over folds] for sequences."""
        import numpy as np
        from common import one_hot
        # common.one_hot gives (4, L); ChromBPNet wants (N, 2114, 4).
        x = np.stack([one_hot(s).T for s in seqs]).astype("float32")
        logits, counts = [], []
        for m in self.models:
            out = m.predict(x, verbose=0)
            logits.append(np.asarray(out[0]))
            counts.append(np.asarray(out[1]).reshape(len(seqs)))
        return np.mean(logits, axis=0), np.mean(counts, axis=0)

    def predict_counts_per_fold(self, seqs):
        """(n_folds, N) predicted log counts, one row per fold, not averaged."""
        import numpy as np
        from common import one_hot
        x = np.stack([one_hot(s).T for s in seqs]).astype("float32")
        return np.stack([np.asarray(m.predict(x, verbose=0)[1]).reshape(len(seqs))
                         for m in self.models])


def _jsd(p, q):
    """Jensen-Shannon divergence between two probability profiles."""
    import numpy as np
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(a * np.log2(a / b))
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def score_variants(runner, items, gcode, chrom_col, pos_col, ref_col, alt_col, fa):
    import numpy as np
    from common import fetch_window, apply_alt

    rows = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "ref_ok": None, "note": "",
               "chrombpnet_logfc": np.nan, "chrombpnet_abs_logfc": np.nan,
               "chrombpnet_jsd": np.nan,
               "chrombpnet_pred_direction": None,
               "chrombpnet_signed_delta": np.nan}
        try:
            seq, off = fetch_window(fa, getattr(r, chrom_col),
                                    getattr(r, pos_col), WINDOW)
            alt, ok = apply_alt(seq, off, getattr(r, ref_col), getattr(r, alt_col))
            rec["ref_ok"] = bool(ok)
            if len(alt) != len(seq):          # SNVs only; indels change length
                raise ValueError("non-SNV: length changed")

            logits, counts = runner.predict([seq, alt])
            # log fold-change of total predicted ATAC counts. Positive means the
            # alternate allele is predicted MORE accessible, which is exactly
            # G9's "increase" label.
            logfc = float(counts[1] - counts[0])
            rec["chrombpnet_logfc"] = logfc
            rec["chrombpnet_abs_logfc"] = abs(logfc)
            rec["chrombpnet_signed_delta"] = logfc
            rec["chrombpnet_pred_direction"] = "increase" if logfc > 0 else "decrease"
            prof = _softmax(logits)
            rec["chrombpnet_jsd"] = _jsd(prof[0], prof[1])
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        rows.append(rec)
        if n % 25 == 0:
            print(f"[{gcode}] {n}/{len(items)}", flush=True)
    return rows


@app.function(volumes={"/cache": cache}, timeout=2 * 60 * 60)
def prepare_genome(assembly: str):
    """Fetch and index the assembly BEFORE the fan-out.

    `starmap` starts every eval at once and they all mount this one volume, so
    without a prewarm each container races to pull the same 3 GB genome.
    """
    from common import genome_path
    p = genome_path(assembly)
    cache.commit()
    return p


@app.function(volumes={"/cache": cache}, timeout=2 * 60 * 60)
def prepare_models():
    """Fetch the model bundle once, before the fan-out races for it."""
    _ensure_models()
    cache.commit()
    return MODEL_DIR


def _prewarm(codes):
    from common import GENOME_BY_EVAL
    need = sorted({GENOME_BY_EVAL.get(c) for c in codes} - {None})
    if need:
        print(f"[prewarm] ensuring genomes: {', '.join(need)}", flush=True)
        for a, p in zip(need, prepare_genome.map(need)):
            print(f"[prewarm] {a} ready ({p})", flush=True)
    print("[prewarm] ensuring ChromBPNet models ...", flush=True)
    print(f"[prewarm] models ready ({prepare_models.remote()})", flush=True)


@app.function(gpu="A10G", volumes={"/cache": cache}, timeout=8 * 60 * 60,
              memory=32768)
def run_eval(gcode: str, limit: int = 0) -> bytes:
    import pandas as pd
    from common import load_items, open_genome, GENOME_BY_EVAL

    gcode = gcode.upper()
    items = load_items("/items", gcode)
    if limit:
        items = items.head(limit)
    print(f"[{gcode}] {len(items)} items", flush=True)

    assembly = GENOME_BY_EVAL.get(gcode) or "hg38"
    if gcode == "G9":
        print("[G9] hg19 sequence context - ChromBPNet consumes raw sequence, "
              "so no liftover is needed", flush=True)
    fa = open_genome(assembly)
    runner = ChromBPNetRunner()

    if gcode == "G9":
        rows = score_variants(runner, items, "G9", "chrom", "pos_hg19",
                              "ref_allele", "alt_allele", fa)
    elif gcode in ("G12", "G12U"):
        rows = score_variants(runner, items, gcode, "chrom", "pos",
                              "ref", "alt", fa)
    else:
        raise ValueError(
            f"no ChromBPNet scorer for {gcode} - it is one cell type with an "
            "accessibility head only; see this module's docstring")

    cache.commit()
    return pd.DataFrame(rows).to_csv(index=False).encode()


@app.function(gpu="A10G", volumes={"/cache": cache}, timeout=2 * 60 * 60,
              memory=32768)
def run_per_fold(gcode: str = "G9"):
    """Per-fold signed logFC, for the held-out chromosome audit. The averaged
    score in run_eval mixes folds that did and did not train on each locus;
    this keeps them apart so each fold can be scored on its own test set."""
    import json, glob
    import pandas as pd
    import numpy as np
    from common import load_items, open_genome, GENOME_BY_EVAL, fetch_window, apply_alt
    gcode = gcode.upper()
    items = load_items("/items", gcode)
    cols = {"G9": ("chrom", "pos_hg19", "ref_allele", "alt_allele"),
            "G12": ("chrom", "pos", "ref", "alt")}[gcode]
    fa = open_genome(GENOME_BY_EVAL.get(gcode) or "hg38")
    runner = ChromBPNetRunner()
    rows = []
    for r in items.itertuples(index=False):
        rec = {"item_id": r.item_id, "chrom": getattr(r, cols[0]), "note": ""}
        try:
            seq, off = fetch_window(fa, rec["chrom"], getattr(r, cols[1]), WINDOW)
            alt, ok = apply_alt(seq, off, getattr(r, cols[2]), getattr(r, cols[3]))
            if len(alt) != len(seq):
                raise ValueError("non-SNV: length changed")
            c = runner.predict_counts_per_fold([seq, alt])
            for i in range(c.shape[0]):
                rec[f"logfc_fold{i}"] = float(c[i, 1] - c[i, 0])
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        rows.append(rec)
    # Split definitions shipped inside the ENCODE bundle, read verbatim.
    splits = {}
    for p in sorted(glob.glob(os.path.join(MODEL_DIR, "**", "*.json"), recursive=True)):
        try:
            with open(p) as fh:
                splits[os.path.relpath(p, MODEL_DIR)] = json.load(fh)
        except Exception as ex:
            splits[os.path.relpath(p, MODEL_DIR)] = f"unreadable: {ex}"
    return pd.DataFrame(rows).to_csv(index=False).encode(), json.dumps(splits)


@app.function(gpu="A10G", volumes={"/cache": cache}, timeout=3 * 60 * 60,
              memory=32768)
def run_detect(gcode: str = "G9D", start: int = 0, end: int = 0):
    """Per-fold logFC for items given as open/closed alleles (no ref/alt).
    The genome base decides which allele is the reference."""
    import numpy as np
    import pandas as pd
    from common import load_items, open_genome, GENOME_BY_EVAL, fetch_window
    items = load_items("/items", gcode)
    if end:
        items = items.iloc[start:end]
    fa = open_genome(GENOME_BY_EVAL.get(gcode) or "hg19")
    runner = ChromBPNetRunner()
    rows = []
    for n, r in enumerate(items.itertuples(index=False), 1):
        rec = {"item_id": r.item_id, "chrom": r.chrom, "note": ""}
        try:
            seq, off = fetch_window(fa, r.chrom, int(r.pos_hg19), WINDOW)
            base = seq[off].upper()
            if base == r.open:
                alt_base = r.closed
            elif base == r.closed:
                alt_base = r.open
            else:
                raise ValueError(f"genome base {base} matches neither allele")
            alt = seq[:off] + alt_base + seq[off + 1:]
            c = runner.predict_counts_per_fold([seq, alt])
            for i in range(c.shape[0]):
                rec[f"logfc_fold{i}"] = float(c[i, 1] - c[i, 0])
            rec["ref_is_open"] = base == r.open
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
        rows.append(rec)
        if n % 100 == 0:
            print(f"[{gcode}:{start}] {n}/{len(items)}", flush=True)
    blob = pd.DataFrame(rows).to_csv(index=False).encode()
    # also persist to the volume, so a dropped local client loses nothing
    os.makedirs("/cache/detect", exist_ok=True)
    with open(f"/cache/detect/{gcode.lower()}_{start}.csv", "wb") as fh:
        fh.write(blob)
    cache.commit()
    return blob


@app.local_entrypoint()
def main(evals: str = "G9,G12", limit: int = 0, per_fold: bool = False,
         detect: bool = False):
    out_dir = "neural_baselines"
    os.makedirs(out_dir, exist_ok=True)
    codes = [c.strip().upper() for c in evals.split(",") if c.strip()]
    _prewarm(codes)
    if detect:
        import io
        import pandas as pd
        for code in codes:
            chunks = [(code, i, i + 200) for i in range(0, 1000, 200)]
            parts = [pd.read_csv(io.BytesIO(b)) for b in run_detect.starmap(chunks)]
            p = os.path.join(out_dir, f"{code.lower()}_baseline_chrombpnet_perfold.csv")
            pd.concat(parts).to_csv(p, index=False)
            print(f"wrote {p}")
        return
    if per_fold:
        for code in codes:
            blob, splits = run_per_fold.remote(code)
            p = os.path.join(out_dir, f"{code.lower()}_baseline_chrombpnet_perfold.csv")
            with open(p, "wb") as fh:
                fh.write(blob)
            with open(os.path.join(out_dir, "chrombpnet_fold_splits.json"), "w") as fh:
                fh.write(splits)
            print(f"wrote {p} and chrombpnet_fold_splits.json")
        return
    for code, blob in zip(codes, run_eval.starmap([(c, limit) for c in codes])):
        p = os.path.join(out_dir, f"{code.lower()}_baseline_chrombpnet.csv")
        with open(p, "wb") as fh:
            fh.write(blob)
        print(f"wrote {p}")
