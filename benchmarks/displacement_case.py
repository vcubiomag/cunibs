"""The cortical field and each recovery rule's peak in one pair where nodal SPR moves the peak far.

Backs fig_displacement(b) of the recovery paper and the nodal-SPR peak displacement quoted beside
it. The pair comes from recovery_in_practice's cohort: of the pairs at T7, where the panel's view
shows the stimulated side, the one whose ``spr_global`` peak lies farthest from ``harmonic``'s
while the ``raw`` and ``spr_tissue`` peaks stay within ``NEAR_MM`` of it, so the panel shows one
rule's peak on another part of the cortex. The pair is solved again so the cortex can be drawn;
the peaks are each rule's gray-matter maximum, as in the cohort. The gray matter's outer surface,
the ``harmonic`` |E| of the gray-matter element each face bounds, and each rule's peak go to
``displacement_case.npz`` beside this machine's results.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _run
from benchmarks._surfaces import pial
from cunibs import RECOVERY_MODES as MODES

TARGET = "T7"
# The 10 mm line of fig_displacement(a), past which a peak is on a different part of the cortex.
NEAR_MM = 10.0


def _shifts(modes: dict) -> dict[str, float]:
    return {
        m: float(np.linalg.norm(np.subtract(modes[m]["peak_mm"], modes["harmonic"]["peak_mm"])))
        for m in MODES
    }


def _case(cohort: dict) -> dict:
    cases = [c for c in cohort["cases"] if c["target"] == TARGET]
    near = [
        c
        for c in cases
        if max(_shifts(c["modes"])[m] for m in ("raw", "spr_tissue")) <= NEAR_MM
    ]
    return max(near or cases, key=lambda c: _shifts(c["modes"])["spr_global"])


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, Subject

    cohort = ctx.latest("recovery_in_practice")
    if cohort is None:
        raise RuntimeError("run recovery_in_practice first")
    case = _case(cohort)
    path = ctx.data.mesh(case["subject"])
    subject = Subject.from_mesh(path)
    (placement,) = _data.placements(subject, path, labels=(case["target"],))
    mesh = subject.mesh
    nodes = np.asarray(mesh.nodes_mm, dtype=np.float64)
    tets = np.asarray(mesh.tet_nodes, dtype=np.int64)
    tags = np.asarray(mesh.tet_tags)
    tri, element, _, _ = pial(nodes, tets, tags)
    coil = Coil.load(_data.COIL)

    peaks = {}
    for mode in MODES:
        r = subject.simulate(coil, placement, _data.DIDT, magnitude=True, recovery=mode)
        peaks[mode] = {
            "peak": float(r.summary["peak_magnE"]),
            "peak_mm": np.asarray(r.summary["peak_location_mm"]).tolist(),
        }
        if mode == "harmonic":
            field = r.magnE[element].astype(np.float32)
    subject.free()

    np.savez_compressed(
        ctx.artifact("displacement_case.npz"),
        magnE_harmonic=field,
        nodes_mm=nodes,
        gm_tris=tri.astype(np.int32),
        modes=np.array(MODES),
        peaks_mm=np.array([peaks[m]["peak_mm"] for m in MODES]),
    )
    return {
        "subject": case["subject"],
        "target": case["target"],
        "coil": _data.COIL,
        "peaks": {m: {"peak": p["peak"]} for m, p in peaks.items()},
        "peak_shift_from_harmonic_mm": _shifts(peaks),
    }
