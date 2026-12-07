"""The targeted search against a dense sweep of resting poses, on the reference head at C3.

Backs fig_hero of the cuNIBS paper and the targeted-search result quoted in its Results: the tilt
of the returned placement and its gain in ROI field over the resting placement at C3. Four things
on one head, with the C-B70:

- the coil at rest at C3, handle 45 degrees, and its field, for the head view;
- a sweep of resting poses whose hotspot lies on a lattice across the press axis at C3, every
  handle angle on a fixed step, each solved in full and scored by the ROI objective the targeted
  search maximises (the magnitude of the ROI's volume-weighted mean element field);
- the pose the targeted search returns for the same ROI, and its field;
- a 500-draw conductivity ensemble at that pose, for the coefficient of variation of |E|.

Every gray-matter surface triangle takes the value of the gray-matter tetrahedron it bounds. The
arrays the figure draws go to ``hero.npz`` beside this machine's results.
"""

from __future__ import annotations

import math

import numpy as np

from benchmarks import _data, _objective, _run
from benchmarks._surfaces import GM_SURFACE, SKIN_SURFACE, bounding_tet

SWEEP_RADIUS_MM = 25.0
SWEEP_STEP_MM = 2.5
SWEEP_ANGLE_DEG = 15.0
N_DRAWS = 500
QUICK_SWEEP_RADIUS_MM = 5.0
QUICK_SWEEP_ANGLE_DEG = 90.0
QUICK_DRAWS = 20


def _sweep_frames(subject, coil, roi, radius_mm: float, angle_deg: float):
    """Untilted resting poses with their hotspot on the sweep lattice, each pose's lattice
    position across the press axis in mm, the number of handle angles, and the press frame."""
    import cupy as cp

    from cunibs.placement.contact import (
        build_contact_map,
        contact_clusters,
        contact_frames,
        press_frame,
    )
    from cunibs.placement.search import coil_hotspot_mm

    ctx = subject.context
    hotspot = coil_hotspot_mm(coil)[:2]
    offset = float(np.hypot(*hotspot))
    clusters = contact_clusters(coil.contact_m)
    press = press_frame(ctx, cp.asnumpy(roi.barycenter_mm))
    cmap = build_contact_map(
        ctx,
        press,
        _data.CLEARANCE_MM,
        radius_mm + offset + clusters.margin_mm,
        radius_mm + offset + 5.0,
        clusters,
    )
    params = _objective.resting_grid(radius_mm, SWEEP_STEP_MM, angle_deg, hotspot)
    frames, _, flags = contact_frames(cmap, clusters, params)
    if int(flags.max()) != 0:
        raise RuntimeError("a sweep pose fell off its contact map")
    # The lattice resting_grid builds, position outer and angle inner.
    g = (
        np.arange(
            -math.floor(radius_mm / SWEEP_STEP_MM),
            math.floor(radius_mm / SWEEP_STEP_MM) + 1,
        )
        * SWEEP_STEP_MM
    )
    gu, gv = np.meshgrid(g, g, indexing="ij")
    keep = gu**2 + gv**2 <= radius_mm**2 + 1e-9
    lattice = np.stack([gu[keep], gv[keep]], 1)
    n_angles = round(360.0 / angle_deg)
    if len(lattice) * n_angles != frames.shape[0]:
        raise RuntimeError("the sweep lattice does not match the sweep parameters")
    return cp.asnumpy(frames), lattice, n_angles, press


def _sweep_objective(subject, coil, frames, roi) -> np.ndarray:
    """Each pose's ROI objective from a full solve at the default tolerance."""
    import cupy as cp

    from cunibs.fem import MAX_BLOCK, solve_placements_block

    out = np.empty(len(frames))
    for lo in range(0, len(frames), MAX_BLOCK):
        chunk = frames[lo : lo + MAX_BLOCK]
        sites = [(f[:3, 3], f[:3, 3] + f[:3, 1], 0.0) for f in chunk]
        results = solve_placements_block(
            subject.context, coil.positions_m, coil.moments, sites, _data.DIDT, transforms=chunk
        )
        for i, r in enumerate(results):
            mean = roi.weights @ r["E"][roi.elem_idx].astype(cp.float64)
            out[lo + i] = float(cp.linalg.norm(mean))
    return out


def run(ctx: _run.Context) -> dict:
    import cunibs
    from cunibs.adm import resolve_target
    from cunibs.uq import ConductivityUQConfig

    radius_mm = QUICK_SWEEP_RADIUS_MM if ctx.quick else SWEEP_RADIUS_MM
    angle_deg = QUICK_SWEEP_ANGLE_DEG if ctx.quick else SWEEP_ANGLE_DEG
    n_draws = QUICK_DRAWS if ctx.quick else N_DRAWS
    sid, path, subject = _data.reference(ctx)
    mesh = subject.mesh
    coil = cunibs.Coil.load(_data.COIL)

    (rest,) = _data.placements(subject, path, labels=("C3",))
    target = _objective.cortical_target(subject, path, "C3")
    roi = resolve_target(subject, target)

    rest_field = subject.simulate(coil, rest, _data.DIDT, magnitude=True).magnE

    frames, lattice, n_angles, press = _sweep_frames(subject, coil, roi, radius_mm, angle_deg)
    objective = _sweep_objective(subject, coil, frames, roi)

    found = subject.target(coil, roi, clearance_mm=_data.CLEARANCE_MM, didt=_data.DIDT)
    opt_field = subject.simulate(coil, found.pose, _data.DIDT, magnitude=True).magnE
    (at_opt, at_rest) = _objective.forward_objective(
        subject, coil, np.stack([found.pose.matrix, np.asarray(rest)]), roi
    )

    uq = subject.simulate_conductivity_uq(
        coil, found.pose, ConductivityUQConfig(n_samples=n_draws), _data.DIDT, moments=True
    )

    nodes = mesh.nodes_mm
    gm_tets = np.flatnonzero(mesh.tet_tags == _data.GRAY_MATTER)
    gm_tris = mesh.surf_tris[mesh.surf_tags == GM_SURFACE]
    scalp_tris = mesh.surf_tris[mesh.surf_tags == SKIN_SURFACE]
    elem = gm_tets[bounding_tet(gm_tris, mesh.tet_nodes[gm_tets])]
    used, local = np.unique(np.concatenate([gm_tris, scalp_tris]), return_inverse=True)
    local = local.reshape(-1, 3).astype(np.int32)

    np.savez_compressed(
        ctx.artifact("hero.npz"),
        nodes_mm=nodes[used],
        gm_tris=local[: len(gm_tris)],
        scalp_tris=local[len(gm_tris) :],
        magnE_rest=rest_field[elem].astype(np.float32),
        magnE_opt=opt_field[elem].astype(np.float32),
        cov_opt=np.asarray(uq.cov_magnE)[elem].astype(np.float32),
        mean_opt=np.asarray(uq.mean_magnE)[elem].astype(np.float32),
        rest_frame=np.asarray(rest),
        opt_frame=found.pose.matrix,
        coil_positions_mm=coil.positions_m * 1e3,
        coil_moments=coil.moments,
        roi_center_mm=np.asarray(target.position_mm, dtype=np.float64),
        press_origin=press.origin,
        press_t1=press.t1,
        press_t2=press.t2,
        press_n0=press.n0,
        lattice_mm=lattice,
        objective=objective.reshape(len(lattice), n_angles),
    )
    values = {
        "subject": sid,
        "n_tets": int(mesh.tet_nodes.shape[0]),
        "target": "C3",
        "coil": _data.COIL,
        "clearance_mm": _data.CLEARANCE_MM,
        "handle_deg": _data.HANDLE_ANGLE_DEG,
        "sweep": {
            "radius_mm": radius_mm,
            "step_mm": SWEEP_STEP_MM,
            "angle_step_deg": angle_deg,
            "n_angles": n_angles,
            "n_placements": len(frames),
        },
        "search": {"tilt_deg": float(found.pose.tilt_deg)},
        "gain_over_rest": float(at_opt / at_rest - 1.0),
        "n_draws": n_draws,
        # The stimulated volume of the ensemble-mean field, the one focality and the center of
        # gravity use: gray matter at or above half its 99.9th percentile.
        "uq_mean_p999": float(uq.mean_field["distribution"]["p99.9"]),
    }
    subject.free()
    return values
