"""The conductivity contrast at a head mesh's interfaces, and at the reported peak.

Backs the recovery-paper results on the share of nodes at an interface and of gray-matter
tetrahedra with a contrast above 2; how many ``harmonic`` peaks sit in each contrast bin and
whether any sits inside a single tissue; and how far stratifying the peak displacements by that
contrast moves them.

A node's contrast is the largest over the smallest conductivity among its incident tetrahedra,
the factor by which the normal component of E jumps there; 1 means the node is inside one tissue.
A tetrahedron takes the largest contrast among its nodes. Fractions are per subject, summarised
by their median over the cohort.

The peaks come from ``recovery_in_practice``, which must have run on this machine. A pair is filed
under the contrast at its ``harmonic`` peak element. The stratified figure is, for each rule
against ``harmonic``, the median displacement among pairs in the most populated bin less the
median over all pairs.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _measure, _run

EDGES = (1.0, 2.0, 5.0, 20.0, 100.0)
BINS = ("1", "(1, 2]", "(2, 5]", "(5, 20]", "(20, 100]", "> 100")


def _bin(contrast: np.ndarray) -> np.ndarray:
    return np.searchsorted(EDGES, contrast, side="left")


def _contrast(subject) -> tuple[np.ndarray, np.ndarray]:
    """Per-node and per-tetrahedron contrast."""
    import cupy as cp
    import cupyx

    from cunibs.fem import TISSUE_CONDUCTIVITY

    ctx = subject.context
    lut = cp.zeros(max(TISSUE_CONDUCTIVITY) + 1)
    lut[list(TISSUE_CONDUCTIVITY)] = cp.asarray(list(TISSUE_CONDUCTIVITY.values()))
    sigma = cp.repeat(lut[ctx.tet_tags], 4)
    lo = cp.full(ctx.n_nodes, cp.inf)
    hi = cp.zeros(ctx.n_nodes)
    cupyx.scatter_min(lo, ctx.tet_nodes.ravel(), sigma)
    cupyx.scatter_max(hi, ctx.tet_nodes.ravel(), sigma)
    node = hi / lo
    return cp.asnumpy(node), cp.asnumpy(node[ctx.tet_nodes].max(axis=1))


def run(ctx: _run.Context) -> dict:
    from cunibs import Subject

    payoff = ctx.result("recovery_in_practice")
    if payoff is None:
        raise RuntimeError("run recovery_in_practice on this machine first")
    subjects = ctx.data.subjects[:2] if ctx.quick else ctx.data.subjects
    per_subject, peaks = [], []
    for sid in subjects:
        subject = Subject.from_mesh(ctx.data.mesh(sid))
        node, tet = _contrast(subject)
        gm = subject.mesh.tet_tags == _data.GRAY_MATTER
        per_subject.append(
            {
                "nodes_mixed": float(np.mean(node > 1)),
                "gm_tets_above_2": float(np.mean(tet[gm] > 2)),
            }
        )
        for case in (c for c in payoff["cases"] if c["subject"] == sid):
            peak = case["modes"]["harmonic"]["peak_element"]
            peaks.append({"case": case, "bin": BINS[_bin(tet[peak])]})
        subject.free()
        _measure.free_pools()

    cohort = {
        key: _fields.quantiles([row[key] for row in per_subject])
        for key in ("nodes_mixed", "gm_tets_above_2")
    }
    counts = {b: sum(p["bin"] == b for p in peaks) for b in BINS}
    dominant = max(counts, key=counts.get)
    stratified = {}
    for mode in ("raw", "spr_global", "spr_tissue"):
        shift = np.array(
            [
                np.linalg.norm(
                    np.subtract(
                        p["case"]["modes"][mode]["peak_mm"],
                        p["case"]["modes"]["harmonic"]["peak_mm"],
                    )
                )
                for p in peaks
            ]
        )
        in_bin = np.array([p["bin"] == dominant for p in peaks])
        stratified[f"{mode}__vs__harmonic"] = {
            "difference_mm": float(np.median(shift[in_bin]) - np.median(shift)),
        }
    return {
        "cohort": cohort,
        "harmonic_peaks": {
            "n": len(peaks),
            "by_bin": counts,
            "dominant_bin": dominant,
            "inside_one_tissue": counts["1"],
        },
        "stratified": stratified,
    }
