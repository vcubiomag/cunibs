"""The conductivity contrast at a head mesh's interfaces, and at the reported peak.

Backs the recovery-paper results on the share of nodes at an interface and of gray-matter
tetrahedra with a contrast above 2; how many ``harmonic`` peaks sit in each contrast bin and
whether any sits inside a single tissue; and how far stratifying the peak displacements by that
contrast moves them.

A node's contrast is the largest over the smallest conductivity among its incident tetrahedra,
the factor by which the normal component of E jumps there; 1 means the node is inside one tissue.
A tetrahedron takes the largest contrast among its nodes. Fractions are per subject, summarised
by their median over the cohort.

The peaks come from ``recovery_in_practice``, which must have run. A pair is filed under the
contrast at its ``harmonic`` peak element. The stratified figure is, for each rule against
``harmonic``, the median displacement among pairs in the most populated bin less the median over
all pairs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from benchmarks import _data, _exact, _fields, _run

if TYPE_CHECKING:
    from cunibs import HeadMesh

EDGES = (1.0, 2.0, 5.0, 20.0, 100.0)
BINS = ("1", "(1, 2]", "(2, 5]", "(5, 20]", "(20, 100]", "> 100")


def _bin(contrast: np.ndarray) -> np.ndarray:
    return np.searchsorted(EDGES, contrast, side="left")


def _contrast(mesh: HeadMesh) -> tuple[np.ndarray, np.ndarray]:
    """Per-node and per-tetrahedron contrast."""
    corners = mesh.tet_nodes.ravel()
    sigma = np.repeat(_exact.sigma_of(mesh.tet_tags), 4)
    lo, hi = np.full(mesh.n_nodes, np.inf), np.zeros(mesh.n_nodes)
    np.minimum.at(lo, corners, sigma)
    np.maximum.at(hi, corners, sigma)
    node = hi / lo
    return node, node[mesh.tet_nodes].max(axis=1)


def run(ctx: _run.Context) -> dict:
    payoff = ctx.require("recovery_in_practice")
    subjects = ctx.data.subjects[:2] if ctx.quick else ctx.data.subjects
    per_subject, peaks = [], []
    for sid in subjects:
        with ctx.data.subject(sid) as subject:
            # The element numbers of the recorded peaks are in the order the subject solves in.
            mesh = subject.mesh
        node, tet = _contrast(mesh)
        gm = mesh.tet_tags == _data.GRAY_MATTER
        per_subject.append(
            {
                "nodes_mixed": float(np.mean(node > 1)),
                "gm_tets_above_2": float(np.mean(tet[gm] > 2)),
            }
        )
        for case in (c for c in payoff["cases"] if c["subject"] == sid):
            peak = case["modes"]["harmonic"]["peak_element"]
            peaks.append({"case": case, "bin": BINS[_bin(tet[peak])]})

    cohort = {
        key: _fields.quantiles([row[key] for row in per_subject])
        for key in ("nodes_mixed", "gm_tets_above_2")
    }
    counts = {b: sum(p["bin"] == b for p in peaks) for b in BINS}
    dominant = max(BINS, key=lambda b: counts[b])
    stratified = {}
    for mode in ("raw", "spr_global", "spr_tissue"):
        modes = [p["case"]["modes"] for p in peaks]
        shift = np.array(
            [_fields.distance(m[mode]["peak_mm"], m["harmonic"]["peak_mm"]) for m in modes]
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
