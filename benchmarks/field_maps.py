"""Cortical maps of one subject-target pair: both codes' fields and their difference.

Backs fig_agreement (a-c) of the cuNIBS paper. The pair is the reference subject at C3, and
SimNIBS is asked the same question field_agreement asks it for that subject, so the maps show the
comparison the cohort statistics summarise. Each gray-matter surface triangle takes the value of
the gray-matter tetrahedron it bounds, so every map is an element field, with no smoothing added
for display. Only the cortex within ``RADIUS_MM`` of the ROI centre is kept. The arrays are saved
beside the result as ``field_maps.npz`` for the figure script.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _run
from benchmarks._simnibs import mesh_arrays
from benchmarks._surfaces import GM_SURFACE, bounding_tet

RADIUS_MM = 40.0


def run(ctx: _run.Context) -> dict | None:
    from cunibs import Coil

    sid, path, subject = _data.reference(ctx)
    mesh = subject.mesh
    placements = _data.placements(subject, path)
    frames = _data.frames(subject, placements)
    response = ctx.simnibs.call(
        "forward",
        {
            "coil": _data.COIL,
            "didt": _data.DIDT,
            "solver": "hypre",
            "threads": 0,
        },
        frames=frames,
        **mesh_arrays(mesh),
    )
    if response is None:
        subject.free()
        return None
    simnibs = np.linalg.norm(response[1]["E"][0], axis=1)

    coil = Coil.load(_data.COIL)
    raw = subject.simulate(
        coil, placements[0], _data.DIDT, magnitude=True, recovery="raw"
    ).magnE

    (center,) = _data.roi_centers(subject, path, ("C3",))
    nodes = mesh.nodes_mm
    gm_tets = np.flatnonzero(mesh.tet_tags == _data.GRAY_MATTER)
    tris = mesh.surf_tris[mesh.surf_tags == GM_SURFACE]
    tris = tris[np.linalg.norm(nodes[tris].mean(axis=1) - center, axis=1) <= RADIUS_MM]
    elem = gm_tets[bounding_tet(tris, mesh.tet_nodes[gm_tets])]
    used, local = np.unique(tris, return_inverse=True)

    peak = float(raw[gm_tets].max())
    np.savez_compressed(
        ctx.artifact("field_maps.npz"),
        nodes_mm=nodes[used],
        tris=local.reshape(-1, 3).astype(np.int32),
        roi_center_mm=center,
        coil_frame=frames[0],
        cunibs_raw=np.asarray(raw[elem], np.float32),
        simnibs_raw=np.asarray(simnibs[elem], np.float32),
        difference_over_peak=np.asarray((raw[elem] - simnibs[elem]) / peak, np.float32),
    )
    subject.free()
    return {"subject": sid, "target": "C3", "coil": _data.COIL, "radius_mm": RADIUS_MM}
