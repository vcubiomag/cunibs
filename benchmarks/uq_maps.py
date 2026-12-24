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

from benchmarks import _data, _run
from benchmarks._surfaces import compact, cortex
from cunibs.uq import ConductivityUQConfig

RADIUS_MM = 40.0
N_DRAWS = 500
QUICK_DRAWS = 20


def run(ctx: _run.Context) -> dict:
    n_draws = QUICK_DRAWS if ctx.quick else N_DRAWS
    sid, subject = _data.reference(ctx)
    coil = _data.load_coil()

    (rest,) = _data.placements(subject, labels=("C3",))
    (center,) = _data.roi_centers(subject, ("C3",))
    uq = subject.simulate_conductivity_uq(
        coil, rest, ConductivityUQConfig(n_samples=n_draws), _data.DIDT, moments=True
    )

    tris, elem = cortex(subject.mesh, center, RADIUS_MM)
    used, local = compact(tris)

    cog = uq.samples["center_of_gravity"]
    mean_cog = cog.mean(axis=0)
    dist = np.linalg.norm(cog - mean_cog, axis=1)
    frame = np.asarray(rest)
    axis_std = ((cog - mean_cog) @ frame[:3, :3]).std(axis=0)
    np.savez_compressed(
        ctx.artifact("uq_maps.npz"),
        nodes_mm=subject.mesh.nodes_mm[used],
        tris=local,
        mean=uq.mean_magnE[elem],
        std=uq.std_magnE[elem],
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
