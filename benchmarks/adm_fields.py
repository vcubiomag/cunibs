"""Cortical fields at the best ADM candidate, the ADM's choice and the targeted search's pose.

Backs fig_adm_fields of the cuNIBS paper, the numbers its paragraph quotes (the ADM choice's loss
and casing depth, and the targeted search's objective against the best candidate's) and the
SimNIBS ADM search time of the cost table. The case is one of adm_crosscode's kind on the
reference subject at C3 with the MagVenture C-B70: the ROI of radius 10 mm under C3 and the 540
fixed-offset candidates SimNIBS's auxiliary dipole method (ADM) generated and scored. Each
candidate is solved forward to the reference tolerance, which picks the best candidate and scores
the ADM's choice.
The targeted search then runs on the same ROI. The harmonic-recovered field strength at the best
candidate, at the ADM's choice and at the search's resting placement is kept on the gray matter
within 40 mm of the ROI centre, with the three coil frames and a section through the ADM choice's
casing, in ``adm_fields.npz`` beside this machine's results.
"""

from __future__ import annotations

import warnings

import numpy as np

from benchmarks import _data, _objective, _run, adm_crosscode
from benchmarks._simnibs import mesh_arrays
from benchmarks._surfaces import (
    GM_SURFACE,
    SKIN_SURFACE,
    bounding_tet,
    casing_world,
    section,
    surface_section,
)
from benchmarks.rigid_sections import deepest_direction

COIL = "MagVenture_C-B70"
RADIUS_MM = 40.0
SECTION_RADIUS_MM = 150.0


def run(ctx: _run.Context) -> dict | None:
    from cunibs import Coil, CoilIntersectsHeadWarning, CoilPose
    from cunibs.adm import resolve_target
    from cunibs.placement.clearance import pose_clearances

    sid, path, subject = _data.reference(ctx)
    mesh = subject.mesh
    coil = Coil.load(COIL)
    (placement,) = _data.placements(subject, path, labels=("C3",))
    target = _objective.cortical_target(subject, path, "C3")
    roi = resolve_target(subject, target)

    params = adm_crosscode.request(ctx, COIL, target)
    response = ctx.simnibs.call("adm", params, **mesh_arrays(mesh))
    if response is None:
        return None
    meta, a = response
    frames, adm = a["frames"], a["objective"]
    forward = _objective.forward_objective(subject, coil, frames, roi)
    best, pick = int(np.argmax(forward)), int(np.argmax(adm))

    found = subject.target(coil, roi, clearance_mm=_data.CLEARANCE_MM, didt=_data.DIDT)
    search = found.pose.matrix
    search_obj = float(_objective.forward_objective(subject, coil, search[None], roi)[0])

    chosen = {"best": frames[best], "adm": frames[pick], "search": search}
    clear = pose_clearances(subject.context, coil, np.stack(list(chosen.values())))
    all_clear = pose_clearances(subject.context, coil, frames)

    nodes = mesh.nodes_mm
    gm_tets = np.flatnonzero(mesh.tet_tags == _data.GRAY_MATTER)
    tris = mesh.surf_tris[mesh.surf_tags == GM_SURFACE]
    center = np.asarray(target.position_mm, float)
    tris = tris[np.linalg.norm(nodes[tris].mean(axis=1) - center, axis=1) <= RADIUS_MM]
    elem = gm_tets[bounding_tet(tris, mesh.tet_nodes[gm_tets])]
    used, local = np.unique(tris, return_inverse=True)

    fields = {}
    with warnings.catch_warnings():
        # The ADM's choice puts the casing inside the head, which is what the figure shows.
        warnings.simplefilter("ignore", CoilIntersectsHeadWarning)
        for k, m in chosen.items():
            fields[f"field_{k}"] = np.asarray(
                subject.simulate(coil, CoilPose(m), _data.DIDT, magnitude=True).magnE[elem],
                np.float32,
            )

    # A section through the ADM choice's axis and the point of its casing deepest below the
    # scalp, with the search's resting casing cut by the same plane.
    m = frames[pick]
    e1, deep = deepest_direction(mesh, coil, m)
    e2 = -m[:3, 2]
    sections = {
        "sec_skin": surface_section(mesh, SKIN_SURFACE, m[:3, 3], e1, e2, SECTION_RADIUS_MM),
        "sec_gm": surface_section(mesh, GM_SURFACE, m[:3, 3], e1, e2, SECTION_RADIUS_MM),
        "sec_adm": section(casing_world(coil, m), m[:3, 3], e1, e2),
        "sec_search": section(casing_world(coil, search), m[:3, 3], e1, e2),
    }
    subject.free()

    np.savez_compressed(
        ctx.artifact("adm_fields.npz"),
        nodes_mm=nodes[used],
        tris=local.reshape(-1, 3).astype(np.int32),
        roi_center_mm=center,
        view_frame=placement.matrix,
        frame_best=chosen["best"],
        frame_adm=chosen["adm"],
        frame_search=chosen["search"],
        **fields,
        **sections,
    )
    return {
        "subject": sid,
        "target": "C3",
        "coil": COIL,
        "radius_mm": RADIUS_MM,
        "simnibs": {
            "timings_s": meta["timings_s"],
            "total_s": sum(meta["timings_s"].values()),
            "host": meta["host"],
        },
        "n_candidates": len(frames),
        "n_candidates_inside": int((all_clear < 0.0).sum()),
        "adm_loss": float(1.0 - forward[pick] / forward[best]),
        "search_vs_best": float(search_obj / forward[best]),
        "clearance_mm": dict(zip(chosen, map(float, clear), strict=True)),
        "deepest_adm": deep,
    }
