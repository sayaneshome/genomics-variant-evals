"""
Shared utilities for the neural specialist baselines (Borzoi / Evo 2 / SpliceAI).

This module is imported inside the Modal containers AND locally, so it must stay
dependency-light: numpy + pandas only at import time. pyfaidx is imported lazily
inside the genome helpers.

Item-set contract
-----------------
Every eval's `g*_items.csv` carries the harness columns
(item_id, eval, slice, source, source_date, truth, truth_kind) plus eval-specific
columns. The per-eval column map below is derived from the ACTUAL built item
sets, not from the design document - check ITEM_SPEC before changing anything.
"""

from __future__ import annotations

import os
import gzip
import urllib.request
import uuid
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Genome assets
# ---------------------------------------------------------------------------

CACHE = os.environ.get("EVAL_CACHE", "/cache")

GENOME_URLS = {
    "hg38": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
    "hg19": "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz",
}

#: Which assembly each eval's coordinates are in. G9 is hg19 (pos_hg19) because
#: its ground truth (Tehranchi 2019 pooled-LCL allelic ATAC) was published on
#: hg19; everything else was built on GRCh38.
GENOME_BY_EVAL = {
    "G1": "hg38", "G2": "hg38", "G3": "hg38", "G4": None,  # G4 is synthetic sequence
    "G5": "hg38", "G6": "hg38", "G7": "hg38", "G8": "hg38",
    "G9": "hg19", "G10": "hg38", "G11": "hg38", "G12": "hg38",
    "G12U": "hg38",  # G12 items left out by quadrant selection (reviewer check)
    "G9D": "hg19",   # strong vs weak caQTLs from Tehranchi supp. 2 (detection proxy)
}


def genome_path(assembly: str) -> str:
    """Path to an uncompressed, faidx-indexed genome in the Modal volume.

    Downloads and decompresses on first use (~3 GB each, a few minutes). The
    volume persists across runs, so this is a one-time cost per assembly.
    """
    import pyfaidx

    d = os.path.join(CACHE, "genomes")
    os.makedirs(d, exist_ok=True)
    fa = os.path.join(d, f"{assembly}.fa")

    # Every temp file below carries a per-process unique suffix, and every
    # publish is an atomic os.replace onto the canonical name.
    #
    # The previous version downloaded straight to the FINAL `<fa>.gz` path and
    # decompressed through a FIXED `<fa>.tmp`. `starmap` fans the evals out
    # across several containers that all mount this one volume, so container B
    # would see container A's half-written `.gz`, take the `os.path.exists`
    # branch that skips the download, and gunzip a truncated file:
    #     EOFError: Compressed file ended before the end-of-stream marker
    # Two containers also raced on the same `.tmp`. With unique temps a
    # concurrent reader sees either no file or a complete one - never a
    # partial. Worst case now is a duplicated download, not a corrupt genome.
    uniq = f".{os.getpid()}.{uuid.uuid4().hex[:8]}.part"

    if not os.path.exists(fa):
        gz_tmp = fa + ".gz" + uniq
        fa_tmp = fa + uniq
        try:
            print(f"[genome] downloading {assembly} ...", flush=True)
            urllib.request.urlretrieve(GENOME_URLS[assembly], gz_tmp)
            print(f"[genome] decompressing {assembly} ...", flush=True)
            with gzip.open(gz_tmp, "rb") as fin, open(fa_tmp, "wb") as fout:
                while True:
                    chunk = fin.read(1 << 24)
                    if not chunk:
                        break
                    fout.write(chunk)
            os.replace(fa_tmp, fa)
        finally:
            for tmp in (gz_tmp, fa_tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    if not os.path.exists(fa + ".fai"):
        print(f"[genome] indexing {assembly} ...", flush=True)
        # Build the index under a unique name and move it into place, so a
        # concurrent reader never opens a half-written .fai.
        fai_tmp = fa + ".fai" + uniq
        try:
            pyfaidx.Faidx(fa, indexname=fai_tmp)
            os.replace(fai_tmp, fa + ".fai")
        except TypeError:
            # older pyfaidx without `indexname`
            pyfaidx.Faidx(fa)
        finally:
            try:
                os.remove(fai_tmp)
            except OSError:
                pass
    return fa


_FASTA_CACHE: dict = {}


def open_genome(assembly: str):
    import pyfaidx
    if assembly not in _FASTA_CACHE:
        _FASTA_CACHE[assembly] = pyfaidx.Fasta(
            genome_path(assembly), sequence_always_upper=True, as_raw=True
        )
    return _FASTA_CACHE[assembly]


def norm_chrom(fa, chrom) -> str:
    """Match the FASTA's chromosome naming ('chr1' vs '1')."""
    c = str(chrom)
    if c in fa:
        return c
    for cand in (f"chr{c}", c.replace("chr", "")):
        if cand in fa:
            return cand
    raise KeyError(f"chromosome {chrom!r} not in genome")


def fetch_window(fa, chrom, pos_1based: int, length: int):
    """Sequence of `length` bp centred on pos. Returns (seq, offset_of_pos).

    Pads with N at contig edges so the returned length is always exact.
    """
    c = norm_chrom(fa, chrom)
    n = len(fa[c])
    half = length // 2
    start = int(pos_1based) - 1 - half     # 0-based inclusive
    end = start + length                   # 0-based exclusive
    left_pad = max(0, -start)
    right_pad = max(0, end - n)
    s = fa[c][max(0, start):min(n, end)]
    seq = ("N" * left_pad) + str(s) + ("N" * right_pad)
    assert len(seq) == length, (len(seq), length)
    return seq, half


def apply_alt(seq: str, offset: int, ref: str, alt: str, strict: bool = False):
    """Substitute `alt` for `ref` at `offset`. Returns (alt_seq, ref_ok).

    ref_ok reports whether the genome actually carries the stated ref allele -
    the G1 round found a third of one series reported on the opposite strand, so
    this is checked and recorded rather than assumed.
    """
    ref, alt = str(ref).upper(), str(alt).upper()
    obs = seq[offset:offset + len(ref)]
    ok = (obs == ref)
    if strict and not ok:
        raise ValueError(f"ref mismatch: genome has {obs!r}, item says {ref!r}")
    out = seq[:offset] + alt + seq[offset + len(ref):]
    return out, ok


COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def revcomp(s: str) -> str:
    return s.translate(COMPLEMENT)[::-1]


# ---------------------------------------------------------------------------
# One-hot encoding (Borzoi convention: ACGT channels, N -> all zeros)
# ---------------------------------------------------------------------------

_LUT = np.zeros((256, 4), dtype=np.float32)
for _i, _b in enumerate("ACGT"):
    _LUT[ord(_b), _i] = 1.0
    _LUT[ord(_b.lower()), _i] = 1.0


def one_hot(seq: str) -> np.ndarray:
    """(4, L) float32 one-hot."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return _LUT[arr].T.copy()


# ---------------------------------------------------------------------------
# Item-set spec - the authoritative map of which columns each eval provides
# ---------------------------------------------------------------------------

ITEM_SPEC = {
    "G3":  dict(kind="variant", chrom="chrom", pos="pos", ref="ref", alt="alt",
                extra=["gene_symbol", "gene_tss", "strand", "nes_vector", "truth"]),
    "G4":  dict(kind="sequence", seq="element_seq",
                extra=["cell_type", "series_id", "truth"]),
    "G5":  dict(kind="variant", chrom="chrom", pos="pos", ref="ref", alt="alt",
                extra=["gene_symbol", "sp_offset", "truth"]),
    "G6":  dict(kind="variant", chrom="chrom", pos="pos", ref="ref", alt="alt",
                extra=["gene_symbol", "truth", "truth_moved"]),
    "G7":  dict(kind="element", chrom="chrom", start="element_start",
                end="element_end", mid="element_mid",
                extra=["cell_type", "candidates", "truth", "truth_tss"]),
    "G8":  dict(kind="variant", chrom="chrom", pos="pos", ref="ref", alt="alt",
                ref_ctx="ref_context", alt_ctx="alt_context", ctx_off="variant_offset",
                extra=["truth", "truth_tier", "jaspar_matrices"]),
    "G9":  dict(kind="variant", chrom="chrom", pos="pos_hg19",
                ref="ref_allele", alt="alt_allele",
                ref_ctx="seq_ref", alt_ctx="seq_alt",
                extra=["cell_type", "truth", "open_allele"]),
    "G10": dict(kind="gene", extra=["symbol", "cds_frag", "chrom", "truth", "arm"]),
    "G11": dict(kind="variant", chrom="chrom", pos="pos", ref=None, alt=None,
                extra=["cand_syms", "truth", "nearest_tss_gene", "trait"]),
    "G12": dict(kind="variant", chrom="chrom", pos="pos", ref="ref", alt="alt",
                ref_ctx="ref_context", alt_ctx="alt_context", ctx_off="variant_offset",
                extra=["truth", "quadrant", "phyloP"]),
}
ITEM_SPEC["G12U"] = ITEM_SPEC["G12"]


# ---------------------------------------------------------------------------
# GENCODE TSS lookup (needed by G7 / G11, whose items name candidate genes by
# symbol rather than by coordinate)
# ---------------------------------------------------------------------------

GENCODE_URLS = {
    "hg38": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
            "gencode.v44.basic.annotation.gtf.gz",
    "hg19": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
            "GRCh37_mapping/gencode.v44lift37.basic.annotation.gtf.gz",
}


def tss_table(assembly: str = "hg38") -> pd.DataFrame:
    """symbol -> canonical TSS. Cached as parquet in the volume.

    One row per gene symbol: the most 5' TSS across that symbol's transcripts
    on its own strand.
    """
    d = os.path.join(CACHE, "annotation")
    os.makedirs(d, exist_ok=True)
    pq = os.path.join(d, f"tss_{assembly}.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)

    # Same atomicity rule as genome_path: unique temp, atomic publish. The
    # previous version fetched straight to the shared `gencode_<asm>.gtf.gz`,
    # so a second container saw the partial file, skipped the download and
    # died in the parse loop below with
    #     EOFError: Compressed file ended before the end-of-stream marker
    uniq = f".{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    gz = os.path.join(d, f"gencode_{assembly}.gtf.gz")
    if not os.path.exists(gz):
        print(f"[gencode] downloading {assembly} ...", flush=True)
        gz_tmp = gz + uniq
        try:
            urllib.request.urlretrieve(GENCODE_URLS[assembly], gz_tmp)
            os.replace(gz_tmp, gz)
        finally:
            try:
                os.remove(gz_tmp)
            except OSError:
                pass

    rows = []
    with gzip.open(gz, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "transcript":
                continue
            attr = f[8]
            i = attr.find('gene_name "')
            if i < 0:
                continue
            sym = attr[i + 11:attr.find('"', i + 11)]
            strand = f[6]
            tss = int(f[3]) if strand == "+" else int(f[4])
            rows.append((sym, f[0], strand, tss))

    df = pd.DataFrame(rows, columns=["symbol", "chrom", "strand", "tss"])
    # most 5' TSS per symbol, on that gene's own strand
    plus = df[df.strand == "+"].groupby(["symbol", "chrom", "strand"], as_index=False)["tss"].min()
    minus = df[df.strand == "-"].groupby(["symbol", "chrom", "strand"], as_index=False)["tss"].max()
    out = pd.concat([plus, minus], ignore_index=True).drop_duplicates("symbol", keep="first")
    # Publish the parquet atomically too - a reader hitting the
    # `os.path.exists(pq)` fast path above must never get a partial file.
    pq_tmp = pq + uniq
    try:
        out.to_parquet(pq_tmp, index=False)
        os.replace(pq_tmp, pq)
    finally:
        try:
            os.remove(pq_tmp)
        except OSError:
            pass
    print(f"[gencode] {len(out)} symbols cached", flush=True)
    return out


def parse_candidates(val) -> list:
    """G7 `candidates` / G11 `cand_syms` are delimited symbol lists."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    for sep in ("|", ";", ","):
        if sep in s:
            return [x.strip() for x in s.split(sep) if x.strip()]
    return [s]


def load_items(items_dir: str, gcode: str) -> pd.DataFrame:
    p = os.path.join(items_dir, f"{gcode.lower()}_items.csv")
    df = pd.read_csv(p)
    if "item_id" not in df.columns:
        raise ValueError(f"{p}: no item_id column")
    return df


def write_scores(df: pd.DataFrame, out_dir: str, gcode: str, model: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{gcode.lower()}_baseline_{model}.csv")
    df.to_csv(p, index=False)
    print(f"[out] {p}  ({len(df)} rows)", flush=True)
    return p
