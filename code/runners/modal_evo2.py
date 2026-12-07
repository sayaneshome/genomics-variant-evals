"""
Evo 2 specialist baseline on Modal.

    modal run modal_evo2.py --evals G5,G6,G8,G12 --window 8192

Run from the project directory (the one holding the g*_items.csv files).

Writes `neural_baselines/g*_baseline_evo2.csv` locally.

Scoring semantics
-----------------
Variant evals (G1, G2, G3, G5, G6, G8, G9, G12 — the keys of VARIANT_COLS below;
G11 is Borzoi-only because its item set carries no ref/alt allele):
    delta_ll = mean-token log-likelihood(alt window) - log-likelihood(ref window)
    A damaging / disruptive variant is expected to LOWER the likelihood, so
    `evo2_abs_delta_ll` is the magnitude score and `evo2_delta_ll` the signed one.
G4 (synthetic elements): mean-token log-likelihood of the designed element.
    Evo 2 is the natural specialist here - Borzoi needs genomic context that a
    synthetic 70-230 bp element does not have.
G10 (gene constraint): log-likelihood of the coding fragment. Note this is a
    weak proxy for constraint and is reported as such - Evo 2 has no notion of
    population allele frequency, which is what LOEUF measures.

Window policy: a genomic window of `--window` bp centred on the variant is
pulled from the assembly. Items that ship their own `ref_context`/`alt_context`
(G8, G12 at 301/201 bp; G9 at 201 bp) can be scored on those instead with
`--use-item-context`, which is faster and keeps G9 off the hg19 download.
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

APP_NAME = "genomics-eval-evo2"

cache = modal.Volume.from_name("genomics-eval-cache", create_if_missing=True)

# Evo 2 needs a CUDA *devel* base: it compiles flash-attn and transformer-engine
# against nvcc at install time. This image takes ~30-45 min to build the first
# time; it is cached afterwards. Run `modal build modal_evo2.py`
# once before the real run so the build is not on the critical path.
image = _with_items(
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install("git", "build-essential", "ninja-build", "cmake")
    .pip_install("packaging", "wheel", "setuptools", "ninja")
    .pip_install("torch==2.6.0")
    # flash-attn must be installed EXPLICITLY. `pip install evo2` pulls in
    # vortex, whose `vortex/ops/attn_interface.py` does a hard
    # `import flash_attn_2_cuda` - the compiled CUDA extension inside the
    # flash-attn package - but nothing in the evo2 dependency chain actually
    # installs flash-attn. `pip freeze` in the built image showed evo2==0.6.0
    # and torch==2.6.0 with no flash-attn at all, and every GPU call died with
    #     ModuleNotFoundError: No module named 'flash_attn_2_cuda'
    # --no-build-isolation makes its CUDA extensions compile against the
    # torch==2.6.0 already in the image instead of pulling their own copy.
    # This is the step that makes the image build take ~30-45 min.
    # Pinned, and the pin is load-bearing. Unpinned pip takes flash-attn
    # 2.8.x, which assumes the C++11 ABI that PyTorch only switched its Linux
    # wheels to in torch 2.7. Compiled against the torch==2.6.0 above (ABI=0)
    # it builds fine and then fails at import with
    #   ImportError: flash_attn_2_cuda...so: undefined symbol:
    #   _ZN3c105ErrorC2ENS_14SourceLocationENSt7__cxx1112basic_string...
    # (that mangled name is c10::Error::Error(SourceLocation, std::__cxx11::
    # string) - the new-ABI spelling libtorch 2.6 does not export).
    # 2.7.4.post1 is the last series that follows torch's own ABI setting.
    # If torch is ever moved to >=2.7, raise this pin in the same commit.
    .pip_install("flash-attn==2.7.4.post1", extra_options="--no-build-isolation")
    .pip_install("evo2", extra_options="--no-build-isolation")
    .pip_install("pandas", "pyarrow", "pyfaidx", "numpy<2")
    .env({
        "EVAL_CACHE": "/cache",
        "HF_HOME": "/cache/hf",
        "TORCH_HOME": "/cache/torch",
    })
    .add_local_python_source("common")
)

app = modal.App(APP_NAME, image=image)


class Evo2Runner:
    def __init__(self, model_name="evo2_7b", batch=8):
        from evo2 import Evo2
        print(f"[evo2] loading {model_name} (first load hydrates weights) ...", flush=True)
        self.model = Evo2(model_name)
        self.batch = batch
        print("[evo2] ready", flush=True)

    def score(self, seqs):
        """Mean per-token log-likelihood for each sequence."""
        import numpy as np
        out = []
        for i in range(0, len(seqs), self.batch):
            chunk = [s.upper().replace("N", "A") for s in seqs[i:i + self.batch]]
            ll = self.model.score_sequences(chunk)
            out.extend([float(x) for x in np.asarray(ll).ravel()])
            if (i // self.batch) % 5 == 0:
                print(f"[evo2] {min(i + self.batch, len(seqs))}/{len(seqs)}", flush=True)
        return out


# ---------------------------------------------------------------------------
# Window assembly
# ---------------------------------------------------------------------------

VARIANT_COLS = {
    # gcode: (chrom, pos, ref, alt, ref_ctx, alt_ctx, ctx_offset)
    "G1":  ("chrom", "pos", "ref", "alt", "ref_context", "alt_context", "variant_offset"),
    "G2":  ("chrom", "pos", "ref", "alt", "ref_context", "alt_context", "variant_offset"),
    "G3":  ("chrom", "pos", "ref", "alt", None, None, None),
    "G5":  ("chrom", "pos", "ref", "alt", None, None, None),
    "G6":  ("chrom", "pos", "ref", "alt", None, None, None),
    "G8":  ("chrom", "pos", "ref", "alt", "ref_context", "alt_context", "variant_offset"),
    "G9":  ("chrom", "pos_hg19", "ref_allele", "alt_allele", "seq_ref", "seq_alt", None),
    "G12": ("chrom", "pos", "ref", "alt", "ref_context", "alt_context", "variant_offset"),
}
VARIANT_COLS["G12U"] = VARIANT_COLS["G12"]


def build_pairs(items, gcode, fa, window, use_item_context):
    """Return (ref_seqs, alt_seqs, meta) aligned to items."""
    from common import fetch_window, apply_alt

    cc, pc, rc, ac, rctx, actx, coff = VARIANT_COLS[gcode]
    refs, alts, meta = [], [], []
    for r in items.itertuples(index=False):
        rec = {"item_id": r.item_id, "ref_ok": None, "note": "", "source": "genome"}
        try:
            if use_item_context and rctx and actx:
                rs = str(getattr(r, rctx))
                as_ = str(getattr(r, actx))
                rec["source"] = "item_context"
                if not rs or rs == "nan":
                    raise ValueError("empty item context")
            else:
                seq, off = fetch_window(fa, getattr(r, cc), getattr(r, pc), window)
                as_, ok = apply_alt(seq, off, getattr(r, rc), getattr(r, ac))
                rs = seq
                rec["ref_ok"] = bool(ok)
        except Exception as ex:
            rec["note"] = f"{type(ex).__name__}: {ex}"
            rs, as_ = "", ""
        refs.append(rs); alts.append(as_); meta.append(rec)
    return refs, alts, meta


# ---------------------------------------------------------------------------
# Modal entrypoints
# ---------------------------------------------------------------------------

@app.function(gpu="H100", volumes={"/cache": cache}, timeout=10 * 60 * 60,
              memory=65536)
def run_eval(gcode: str, window: int = 8192, limit: int = 0,
             model_name: str = "evo2_7b", use_item_context: bool = False) -> bytes:
    import numpy as np
    import pandas as pd
    from common import load_items, open_genome, GENOME_BY_EVAL

    gcode = gcode.upper()
    items = load_items("/items", gcode)
    if limit:
        items = items.head(limit)
    print(f"[{gcode}] {len(items)} items", flush=True)

    runner = Evo2Runner(model_name=model_name)

    # --- sequence-likelihood evals -----------------------------------------
    if gcode == "G4":
        seqs = [str(s) for s in items["element_seq"]]
        ll = runner.score(seqs)
        df = pd.DataFrame({"item_id": items["item_id"].values,
                           "evo2_ll": ll,
                           "evo2_len": [len(s) for s in seqs]})
        return df.to_csv(index=False).encode()

    if gcode == "G10":
        seqs = [str(s) for s in items["cds_frag"]]
        ll = runner.score(seqs)
        df = pd.DataFrame({"item_id": items["item_id"].values,
                           "evo2_ll": ll,
                           "evo2_len": [len(s) for s in seqs],
                           "arm": items["arm"].values})
        return df.to_csv(index=False).encode()

    # --- variant evals ------------------------------------------------------
    if gcode not in VARIANT_COLS:
        raise ValueError(f"no Evo 2 scorer defined for {gcode}")

    assembly = GENOME_BY_EVAL.get(gcode, "hg38")
    fa = None if use_item_context else open_genome(assembly)
    refs, alts, meta = build_pairs(items, gcode, fa, window, use_item_context)

    ok = [i for i, (a, b) in enumerate(zip(refs, alts)) if a and b]
    ll_ref = np.full(len(refs), np.nan)
    ll_alt = np.full(len(refs), np.nan)
    if ok:
        rr = runner.score([refs[i] for i in ok])
        aa = runner.score([alts[i] for i in ok])
        for j, i in enumerate(ok):
            ll_ref[i], ll_alt[i] = rr[j], aa[j]

    df = pd.DataFrame(meta)
    df["evo2_ll_ref"] = ll_ref
    df["evo2_ll_alt"] = ll_alt
    df["evo2_delta_ll"] = ll_alt - ll_ref
    df["evo2_abs_delta_ll"] = np.abs(ll_alt - ll_ref)
    df["window_bp"] = [len(s) if s else 0 for s in refs]
    cache.commit()
    return df.to_csv(index=False).encode()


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


@app.local_entrypoint()
def main(evals: str = "G5,G6,G8,G12", window: int = 8192, limit: int = 0,
         model_name: str = "evo2_7b", use_item_context: bool = False):
    out_dir = "neural_baselines"
    os.makedirs(out_dir, exist_ok=True)
    codes = [c.strip().upper() for c in evals.split(",") if c.strip()]
    # --use-item-context reads sequence straight off the item table, so there
    # is no genome to fetch in that mode.
    _prewarm(codes, skip=use_item_context)
    args = [(c, window, limit, model_name, use_item_context) for c in codes]
    for code, blob in zip(codes, run_eval.starmap(args)):
        p = os.path.join(out_dir, f"{code.lower()}_baseline_evo2.csv")
        with open(p, "wb") as fh:
            fh.write(blob)
        print(f"wrote {p}")
