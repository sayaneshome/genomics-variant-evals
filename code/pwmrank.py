"""Full-collection PWM delta-score scan, vectorised over variants.

The G8 control. For every JASPAR CORE vertebrate matrix the ref and alt
context are scored at every placement that overlaps the substitution, on
both strands, in log2-odds units against a uniform background with a
frequency-space pseudocount (pwmtools.load_jaspar). Factors are then ranked
by the largest absolute score change they suffer.

Only placements where ref or alt clears an exact p-value threshold are
counted (pwmtools.motif_thresholds), so a 5-bp matrix that matches noise
every few hundred bp cannot dominate the ranking of a long motif. ref and
alt are always compared at the SAME placement and strand, so the delta
isolates the substitution.
"""
from __future__ import annotations

import numpy as np

import pwmtools

IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def onehot_matrix(seqs):
    """(N, L, 4) one-hot. Non-ACGT characters become all-zero rows."""
    n, L = len(seqs), len(seqs[0])
    oh = np.zeros((n, L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s.upper()):
            k = IDX.get(ch)
            if k is not None:
                oh[i, j, k] = 1.0
    return oh


def _placement_scores(oh, pwm, starts):
    """(N, n_starts) scores for a fixed set of window start offsets."""
    stack = np.stack([oh[:, s:s + pwm.shape[0], :] for s in starts], axis=1)
    return np.einsum("nplb,lb->np", stack, pwm.astype(np.float32))


def scan_collection(ref_seqs, alt_seqs, offset, motifs, thresholds, progress=None):
    """Per-variant, per-motif maximum |score change|.

    All contexts must share the same length and the same variant `offset`.

    Returns (delta_abs, delta_signed, motif_ids) where the delta arrays are
    (N, n_motifs); the signed value is the change of the placement that
    achieved the maximum |change|.
    """
    oh_ref, oh_alt = onehot_matrix(ref_seqs), onehot_matrix(alt_seqs)
    ctx_len = oh_ref.shape[1]
    n = oh_ref.shape[0]
    mids = [m[0] for m in motifs]
    d_abs = np.zeros((n, len(motifs)), dtype=np.float32)
    d_sgn = np.zeros((n, len(motifs)), dtype=np.float32)

    for mi, (mid, _name, pwm) in enumerate(motifs):
        cutoff = thresholds.get(mid)
        if cutoff is None:          # matrix too short to reach the p-value
            continue
        L = pwm.shape[0]
        starts = [s for s in range(offset - L + 1, offset + 1)
                  if s >= 0 and s + L <= ctx_len]
        if not starts:
            continue
        best_abs = np.zeros(n, dtype=np.float32)
        best_sgn = np.zeros(n, dtype=np.float32)
        for p in (pwm, pwm[::-1, ::-1]):            # + and - strand
            sr = _placement_scores(oh_ref, p, starts)
            sa = _placement_scores(oh_alt, p, starts)
            keep = np.maximum(sr, sa) >= cutoff
            d = np.where(keep, sa - sr, 0.0).astype(np.float32)
            k = np.argmax(np.abs(d), axis=1)
            cand = d[np.arange(n), k]
            take = np.abs(cand) > best_abs
            best_abs = np.where(take, np.abs(cand), best_abs)
            best_sgn = np.where(take, cand, best_sgn)
        d_abs[:, mi] = best_abs
        d_sgn[:, mi] = best_sgn
        if progress and mi % 100 == 0:
            progress(mi, len(motifs))
    return d_abs, d_sgn, mids


def rank_factors(d_abs, mids, motif_to_symbols, topn=10, min_delta=1e-9):
    """Collapse the motif-level deltas to a ranked list of factor symbols.

    A factor's score is the largest |delta| of any matrix that represents it
    (composite matrices such as FOS::JUN count for every component), which is
    the natural read of "which factor's binding is most changed".
    """
    n = d_abs.shape[0]
    out = []
    for i in range(n):
        agg = {}
        row = d_abs[i]
        nz = np.nonzero(row > min_delta)[0]
        for j in nz:
            for s in motif_to_symbols[mids[j]]:
                if row[j] > agg.get(s, (0.0, None))[0]:
                    agg[s] = (float(row[j]), mids[j])
        ranked = sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]
        out.append([(s, v[0], v[1]) for s, v in ranked])
    return out
