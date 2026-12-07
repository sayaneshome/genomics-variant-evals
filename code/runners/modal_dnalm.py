"""
DNA foundation-model baselines on Modal (HyenaDNA, Caduceus, DNABERT-2).

    modal run modal_dnalm.py --dnalm hyenadna --evals G5,G6,G12
    modal run modal_dnalm.py --dnalm dnabert2 --evals G4,G10
    modal run modal_dnalm.py --dnalm caduceus --evals G5,G6,G12

Run from the project directory (the one holding the g*_items.csv files).
Writes `neural_baselines/g*_baseline_<dnalm>.csv`.

What these are, and how they differ from the models already run
---------------------------------------------------------------
Borzoi, Enformer and ChromBPNet are SUPERVISED track predictors: trained on
labelled experimental output (RNA, CAGE, DNase, ChIP), so they can be asked
"what is the signal here". The models in this file are self-supervised DNA
language models - DNA foundation models - trained only to model sequence. They
can be asked exactly one thing: how likely is this sequence. A variant effect
is then the change in that likelihood.

That puts them in the same role as Evo 2 (already run), and gives them the same
hard limits: a likelihood delta has no assay, no tissue and no direction, so
these models can score effect MAGNITUDE but cannot name a tissue (G3), a
transcription factor (G8) or a target gene (G7, G11), and cannot give a signed
open/close call (G9). That is a property of the model class, not an omission.

Licences - all permissive, all verified at the WEIGHTS not just the repo
-----------------------------------------------------------------------
  HyenaDNA   LongSafari/hyenadna-medium-160k-seqlen-hf     BSD-3-Clause
  Caduceus   kuleshov-group/caduceus-ps_seqlen-131k_...    Apache-2.0
  DNABERT-2  zhihan1996/DNABERT-2-117M                     Apache-2.0
             (its HF card metadata declares no licence, but the repo ships an
             Apache-2.0 LICENSE file - checked, because unstated weights are a
             risk and not a green light)

  EXCLUDED: Nucleotide Transformer (InstaDeep) - CC-BY-NC-SA 4.0, commercial
  use not permitted. Not run.

All three require `trust_remote_code=True`: the architectures live in the model
repos, not in `transformers`. That executes third-party code from the repo, so
it happens inside the Modal container and nowhere else.

Scoring
-------
Two kinds, recorded per row in `score_kind` so they are never silently mixed:

  causal_ll            HyenaDNA is autoregressive - mean next-token log-prob,
                       the same quantity Evo 2 reports.
  masked_pll_1pass     Caduceus and DNABERT-2 are masked LMs. A true
                       pseudo-log-likelihood needs one forward pass per
                       position; this uses the single-pass approximation
                       (read log p(observed token) at every position from one
                       unmasked forward). The ESM-2 G10 run in this programme
                       showed the exact masked-marginal version is far more
                       expensive and buys little, so the cheap form is used and
                       labelled honestly rather than called a true PLL.

DNABERT-2 is BPE-tokenised, so a single-nucleotide substitution can change the
tokenisation of the whole window. Its delta is therefore a whole-window
likelihood difference, which is well defined, rather than a per-position score.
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
    # g*_items.csv, raises, and the function crash-loops at startup.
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


APP_NAME = "genomics-eval-dnalm"

cache = modal.Volume.from_name("genomics-eval-cache", create_if_missing=True)

#: Registry. `window` is the per-model default context in bp - DNABERT-2's BPE
#: vocabulary compresses ~5 bp/token against a 512-token limit, so it gets a
#: much smaller window than the two character-level models.
DNALMS = {
    "hyenadna": dict(
        repo="LongSafari/hyenadna-medium-160k-seqlen-hf",
        kind="causal", window=8192, licence="BSD-3-Clause"),
    "caduceus": dict(
        repo="kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
        kind="masked", window=8192, licence="Apache-2.0"),
    "dnabert2": dict(
        repo="zhihan1996/DNABERT-2-117M",
        kind="masked", window=2048, licence="Apache-2.0"),
}

image = _with_items(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        # torch >= 2.6: these load through transformers/huggingface_hub, which
        # refuses `torch.load` on torch < 2.6 over CVE-2025-32434 (the same
        # constraint that bit the Enformer image).
        "torch==2.6.0",
        "transformers",
        "einops",            # HyenaDNA and DNABERT-2 remote code need it
        "numpy<2",
        "pandas",
        "pyarrow",
        "pyfaidx",
    )
    .env({"EVAL_CACHE": "/cache", "HF_HOME": "/cache/hf",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common")
)

#: Caduceus is Mamba-based: its remote code hard-imports `mamba_ssm`, whose
#: CUDA kernels compile against nvcc, so it needs a CUDA *devel* base rather
#: than debian_slim. Same pattern as the Evo 2 image's flash-attn.
image_mamba = _with_items(
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install("packaging", "wheel", "setuptools", "ninja")
    .pip_install("torch==2.6.0")
    .pip_install("causal-conv1d", extra_options="--no-build-isolation")
    .pip_install("mamba-ssm", extra_options="--no-build-isolation")
    .pip_install("transformers", "einops", "numpy<2", "pandas", "pyarrow",
                 "pyfaidx")
    .env({"EVAL_CACHE": "/cache", "HF_HOME": "/cache/hf",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common")
)

#: DNABERT-2's bundled remote code predates transformers' meta-device lazy
#: init and dies with "Tensor on device meta is not on the expected device
#: cpu!" on current versions - even with low_cpu_mem_usage=False. Pinning the
#: era it was written against is the fix; torch is pinned down to match, and
#: the old huggingface_hub has no CVE-2025-32434 torch.load gate so torch 2.4
#: is fine here.
image_legacy = _with_items(
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "torch==2.4.1",
        "transformers==4.33.3",
        "tokenizers<0.14",
        "huggingface_hub<0.18",
        "einops", "numpy<2", "pandas", "pyarrow", "pyfaidx",
    )
    .env({"EVAL_CACHE": "/cache", "HF_HOME": "/cache/hf",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common")
)

#: Which image each model needs.
IMAGE_OF = {"hyenadna": "default", "caduceus": "mamba", "dnabert2": "legacy"}

app = modal.App(APP_NAME, image=image)

#: Evals a likelihood-only model can express. Variant evals get a ref/alt
#: delta; sequence evals get a single likelihood.
VARIANT_EVALS = {"G5", "G6", "G8", "G9", "G12"}
SEQUENCE_EVALS = {"G4", "G10"}

#: Which item columns carry the variant for each eval.
VCOLS = {
    "G5":  ("chrom", "pos", "ref", "alt"),
    "G6":  ("chrom", "pos", "ref", "alt"),
    "G8":  ("chrom", "pos", "ref", "alt"),
    "G9":  ("chrom", "pos_hg19", "ref_allele", "alt_allele"),
    "G12": ("chrom", "pos", "ref", "alt"),
}
#: Which item column carries the sequence for the sequence evals.
SCOLS = {"G4": "element_seq", "G10": "cds_frag"}


class DnaLmRunner:
    def __init__(self, name: str):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
        spec = DNALMS[name]
        self.name, self.spec = name, spec
        self.kind = spec["kind"]
        self.torch = torch
        print(f"[{name}] loading {spec['repo']} ({spec['licence']}) ...",
              flush=True)
        self.tok = AutoTokenizer.from_pretrained(spec["repo"],
                                                 trust_remote_code=True)

        # DNABERT-2's bundled bert_layers.py reads `config.pad_token_id`
        # (line 42) but current transformers no longer sets that attribute on
        # its custom BertConfig, so loading dies with
        #   AttributeError: 'BertConfig' object has no attribute 'pad_token_id'
        # Supply it from the tokenizer rather than pinning an old transformers.
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(spec["repo"], trust_remote_code=True)
        if getattr(cfg, "pad_token_id", None) is None:
            pad = getattr(self.tok, "pad_token_id", None)
            cfg.pad_token_id = 3 if pad is None else pad
            print(f"[{name}] patched config.pad_token_id={cfg.pad_token_id} "
                  f"(absent in this transformers version)", flush=True)
        self._cfg = cfg
        if self.kind == "causal":
            self.model = AutoModelForCausalLM.from_pretrained(
                spec["repo"], config=cfg, trust_remote_code=True)
        else:
            # Caduceus / DNABERT-2 expose a base encoder; the LM head is not
            # always registered under AutoModelForMaskedLM in their remote
            # code, so load the base model and use its logits when present.
            from transformers import AutoModelForMaskedLM
            try:
                self.model = AutoModelForMaskedLM.from_pretrained(
                    spec["repo"], config=cfg, trust_remote_code=True,
                    low_cpu_mem_usage=False)
                self.has_head = True
            except Exception as e:
                print(f"[{name}] no MaskedLM head ({type(e).__name__}); "
                      f"falling back to base encoder + embedding score",
                      flush=True)
                self.model = AutoModel.from_pretrained(
                    spec["repo"], config=cfg, trust_remote_code=True,
                    low_cpu_mem_usage=False)
                self.has_head = False
        self.model = self.model.cuda().eval()
        print(f"[{name}] ready; kind={self.kind}", flush=True)

    def score(self, seq: str) -> float:
        """Scalar sequence score. Higher = more likely under the model."""
        import numpy as np
        t = self.torch
        seq = seq.upper()
        enc = self.tok(seq, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        with t.no_grad():
            out = self.model(input_ids=ids)
        logits = getattr(out, "logits", None)

        if logits is None:
            # No LM head: fall back to the mean-pooled embedding NORM, which is
            # NOT a likelihood. Flagged via score_kind so it is never compared
            # against a likelihood column as if it were one.
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return float(h.float().mean(dim=1).norm().cpu())

        lp = t.log_softmax(logits.float(), dim=-1)[0]
        if self.kind == "causal":
            # next-token prediction: logits at position i predict token i+1
            tgt = ids[0, 1:]
            got = lp[:-1].gather(-1, tgt[:, None]).squeeze(-1)
        else:
            # single-pass masked approximation: read log p(observed token)
            tgt = ids[0]
            got = lp.gather(-1, tgt[:, None]).squeeze(-1)
        return float(got.mean().cpu())

    def score_kind(self) -> str:
        if self.kind == "causal":
            return "causal_ll"
        return "masked_pll_1pass" if getattr(self, "has_head", True) \
            else "embedding_norm_NOT_a_likelihood"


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


def _prewarm(codes):
    from common import GENOME_BY_EVAL
    need = sorted({GENOME_BY_EVAL.get(c) for c in codes
                   if c in VARIANT_EVALS} - {None})
    if not need:
        return
    print(f"[prewarm] ensuring genomes: {', '.join(need)}", flush=True)
    for a, p in zip(need, prepare_genome.map(need)):
        print(f"[prewarm] {a} ready ({p})", flush=True)


def _run_body(dnalm: str, gcode: str, limit: int = 0, window: int = 0) -> bytes:
    import numpy as np
    import pandas as pd
    from common import (load_items, open_genome, fetch_window, apply_alt,
                        GENOME_BY_EVAL)

    gcode = gcode.upper()
    spec = DNALMS[dnalm]
    win = window or spec["window"]
    items = load_items("/items", gcode)
    if limit:
        items = items.head(limit)
    print(f"[{gcode}] {len(items)} items | window={win}bp", flush=True)

    runner = DnaLmRunner(dnalm)
    kind = runner.score_kind()
    m = dnalm

    rows = []
    if gcode in SEQUENCE_EVALS:
        col = SCOLS[gcode]
        for n, r in enumerate(items.itertuples(index=False), 1):
            rec = {"item_id": r.item_id, "note": "", "score_kind": kind,
                   f"{m}_ll": np.nan, f"{m}_len": 0}
            try:
                s = str(getattr(r, col))
                rec[f"{m}_ll"] = runner.score(s)
                rec[f"{m}_len"] = len(s)
            except Exception as ex:
                rec["note"] = f"{type(ex).__name__}: {ex}"
            rows.append(rec)
            if n % 50 == 0:
                print(f"[{gcode}] {n}/{len(items)}", flush=True)
        # G10 carries the named/anonymised arm; the merge groups on it.
        if "arm" in items.columns:
            arm = dict(zip(items.item_id, items.arm))
            for rec in rows:
                rec["arm"] = arm.get(rec["item_id"])
    else:
        cc, pc, rc, ac = VCOLS[gcode]
        fa = open_genome(GENOME_BY_EVAL.get(gcode) or "hg38")
        for n, r in enumerate(items.itertuples(index=False), 1):
            rec = {"item_id": r.item_id, "ref_ok": None, "note": "",
                   "score_kind": kind, "window_bp": win,
                   f"{m}_ll_ref": np.nan, f"{m}_ll_alt": np.nan,
                   f"{m}_delta_ll": np.nan, f"{m}_abs_delta_ll": np.nan}
            try:
                seq, off = fetch_window(fa, getattr(r, cc), getattr(r, pc), win)
                alt, ok = apply_alt(seq, off, getattr(r, rc), getattr(r, ac))
                rec["ref_ok"] = bool(ok)
                a = runner.score(seq)
                b = runner.score(alt)
                rec[f"{m}_ll_ref"] = a
                rec[f"{m}_ll_alt"] = b
                rec[f"{m}_delta_ll"] = b - a
                rec[f"{m}_abs_delta_ll"] = abs(b - a)
            except Exception as ex:
                rec["note"] = f"{type(ex).__name__}: {ex}"
            rows.append(rec)
            if n % 50 == 0:
                print(f"[{gcode}] {n}/{len(items)}", flush=True)

    cache.commit()
    return pd.DataFrame(rows).to_csv(index=False).encode()



# Three thin wrappers so each model gets the image it needs; the body is shared.
_FN_KW = dict(gpu="A10G", volumes={"/cache": cache}, timeout=10 * 60 * 60,
              memory=32768)


@app.function(image=image, **_FN_KW)
def run_default(dnalm: str, gcode: str, limit: int = 0, window: int = 0):
    return _run_body(dnalm, gcode, limit, window)


@app.function(image=image_mamba, **_FN_KW)
def run_mamba(dnalm: str, gcode: str, limit: int = 0, window: int = 0):
    return _run_body(dnalm, gcode, limit, window)


@app.function(image=image_legacy, **_FN_KW)
def run_legacy(dnalm: str, gcode: str, limit: int = 0, window: int = 0):
    return _run_body(dnalm, gcode, limit, window)


_RUNNERS = {"default": run_default, "mamba": run_mamba, "legacy": run_legacy}


@app.local_entrypoint()
def main(dnalm: str = "hyenadna", evals: str = "G5,G6,G12",
         limit: int = 0, window: int = 0):
    if dnalm not in DNALMS:
        raise SystemExit(f"--dnalm must be one of {sorted(DNALMS)}")
    out_dir = "neural_baselines"
    os.makedirs(out_dir, exist_ok=True)
    codes = [c.strip().upper() for c in evals.split(",") if c.strip()]
    bad = [c for c in codes if c not in VARIANT_EVALS | SEQUENCE_EVALS]
    if bad:
        raise SystemExit(
            f"{bad}: a likelihood-only DNA LM cannot express these. It has no "
            f"assay, tissue or direction - see this module's docstring. "
            f"Supported: {sorted(VARIANT_EVALS | SEQUENCE_EVALS)}")
    _prewarm(codes)
    fn = _RUNNERS[IMAGE_OF[dnalm]]
    print(f"[{dnalm}] image={IMAGE_OF[dnalm]}", flush=True)
    args = [(dnalm, c, limit, window) for c in codes]
    for code, blob in zip(codes, fn.starmap(args)):
        p = os.path.join(out_dir, f"{code.lower()}_baseline_{dnalm}.csv")
        with open(p, "wb") as fh:
            fh.write(blob)
        print(f"wrote {p}")
