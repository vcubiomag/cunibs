"""The conductivity ensemble's cortical maps and center-of-gravity scatter on one head at C3.

Backs fig_uq_maps(a-c) of the cuNIBS paper and the spread of the center of gravity along and
across the coil axis quoted in its Results. The C-B70 rests at C3 on the reference head with the
handle 45 degrees, the placement of the paper's cohort ensembles, and 500 draws come from the
default prior and seed. The per-element mean and standard deviation of |E| and every draw's center
of gravity are kept for the gray matter within ``RADIUS_MM`` of the ROI center, in ``uq_maps.npz``
beside this machine's results. Each gray-matter surface triangle takes the value of the
tetrahedron it bounds. ``cog_std_mm`` is the standard deviation of the center of gravity along
each axis of the coil frame, the third being the coil axis.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _objective, _run
from benchmarks._surfaces import GM_SURFACE, bounding_tet

RADIUS_MM = 40.0
N_DRAWS = 500
QUICK_DRAWS = 20


def run(ctx: _run.Context) -> dict:
    import cunibs
    from cunibs.uq import ConductivityUQConfig

    n_draws = QUICK_DRAWS if ctx.quick else N_DRAWS
    sid, path, subject = _data.reference(ctx)
    mesh = subject.mesh
    coil = cunibs.Coil.load(_data.COIL)

    (rest,) = _data.placements(subject, path, labels=("C3",))
    target = _objective.cortical_target(subject, path, "C3")
    uq = subject.simulate_conductivity_uq(
        coil, rest, ConductivityUQConfig(n_samples=n_draws), _data.DIDT, moments=True
    )

    center = np.asarray(target.position_mm, dtype=np.float64)
    nodes = mesh.nodes_mm
    gm_tets = np.flatnonzero(mesh.tet_tags == _data.GRAY_MATTER)
    tris = mesh.surf_tris[mesh.surf_tags == GM_SURFACE]
    tris = tris[np.linalg.norm(nodes[tris].mean(axis=1) - center, axis=1) <= RADIUS_MM]
    elem = gm_tets[bounding_tet(tris, mesh.tet_nodes[gm_tets])]
    used, local = np.unique(tris, return_inverse=True)

    cog = np.asarray(uq.center_of_gravity_samples, dtype=np.float64)
    mean_cog = cog.mean(axis=0)
    dist = np.linalg.norm(cog - mean_cog, axis=1)
    frame = np.asarray(rest)
    axis_std = ((cog - mean_cog) @ frame[:3, :3]).std(axis=0)
    np.savez_compressed(
        ctx.artifact("uq_maps.npz"),
        nodes_mm=nodes[used],
        tris=local.reshape(-1, 3).astype(np.int32),
        mean=np.asarray(uq.mean_magnE)[elem].astype(np.float32),
        std=np.asarray(uq.std_magnE)[elem].astype(np.float32),
        cog_mm=cog,
        mean_cog_mm=mean_cog,
        roi_center_mm=center,
        coil_frame=frame,
    )
    values = {
        "subject": sid,
        "target": "C3",
        "coil": _data.COIL,
        "n_draws": n_draws,
        "radius_mm": RADIUS_MM,
        "n_triangles": len(tris),
        "cog_rms_mm": float(np.sqrt(np.mean(dist**2))),
        "cog_std_mm": {"across": axis_std[:2].tolist(), "depth": float(axis_std[2])},
    }
    subject.free()
    return values
