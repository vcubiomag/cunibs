"""One subject-target pair under all four recovery rules, for the recovery paper's overview figure.

Backs fig_overview of the recovery paper. The pair is interface_case's, so the paper's examples
stay on one subject. The coil is placed at all four targets so the figure can mark them, and the
field is solved at the pair's target and recovered with every rule from the same potential.

Saved beside the result as ``study_overview.npz``: the scalp surface; the whole gray-matter surface,
each triangle carrying the value of the gray-matter tetrahedron it bounds under each rule; the coil
dipoles and moments in the coil's own frame, with the frame that places them; the scalp target
points; and each rule's peak location.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _run
from benchmarks._surfaces import GM_SURFACE, SKIN_SURFACE, bounding_tet


def run(ctx: _run.Context) -> dict:
    from cunibs import RECOVERY_MODES, Coil, Subject
    from cunibs.head import project_to_scalp

    pair = ctx.latest("interface_case")
    if pair is None:
        raise RuntimeError("run interface_case first")
    path = ctx.data.mesh(pair["subject"])
    subject = Subject.from_mesh(path)
    mesh = subject.mesh
    placements = _data.placements(subject, path)
    at = _data.TARGETS.index(pair["target"])
    scalp_points, _ = project_to_scalp(subject, np.array([p.center_mm for p in placements]))

    coil = Coil.load(_data.COIL)
    gm_tets = np.flatnonzero(mesh.tet_tags == _data.GRAY_MATTER)
    magn, peaks = {}, {}
    for mode in RECOVERY_MODES:
        r = subject.simulate(coil, placements[at], _data.DIDT, magnitude=True, recovery=mode)
        magn[mode] = r.magnE
        peaks[mode] = {
            "peak_mm": r.summary["peak_location_mm"].tolist(),
            "peak": float(r.summary["peak_magnE"]),
        }

    tris = mesh.surf_tris[mesh.surf_tags == GM_SURFACE]
    elem = gm_tets[bounding_tet(tris, mesh.tet_nodes[gm_tets])]
    skin = mesh.surf_tris[mesh.surf_tags == SKIN_SURFACE]
    used, local = np.unique(np.concatenate([tris.ravel(), skin.ravel()]), return_inverse=True)
    local = local.astype(np.int32)

    np.savez_compressed(
        ctx.artifact("study_overview.npz"),
        nodes_mm=mesh.nodes_mm[used],
        gm_tris=local[: tris.size].reshape(-1, 3),
        scalp_tris=local[tris.size :].reshape(-1, 3),
        coil_frame=_data.frames(subject, placements)[at],
        coil_positions_mm=1e3 * coil.positions_m,
        coil_moments=coil.moments,
        targets_mm=scalp_points,
        target_labels=np.array(_data.TARGETS),
        modes=np.array(RECOVERY_MODES),
        peaks_mm=np.array([peaks[m]["peak_mm"] for m in RECOVERY_MODES]),
        **{f"magnE_{m}": np.asarray(magn[m][elem], np.float32) for m in RECOVERY_MODES},
    )
    subject.free()
    return {
        "subject": pair["subject"],
        "target": pair["target"],
        "coil": _data.COIL,
        "peaks": peaks,
    }
