"""cuNIBS and SimNIBS fields on the same meshes, coil frames and conductivities, over the cohort.

Backs the cross-code agreement in both manuscripts: the median RDM between the two codes' element
fields over every subject and target, the median RDM when cuNIBS's nodal SPR field is compared
with the SimNIBS element field instead, and the ROI means that error_in_context and the agreement
figure set beside mesh resolution and conductivity uncertainty.

SimNIBS receives cuNIBS's own mesh arrays and coil frames, so both fields come back on the same
elements in the same order. The pair ``raw`` against ``E`` compares the two solves with no
post-processing on either side. The pair ``spr_global`` against ``E`` shows how far a recovery
rule on one side moves the field; it is not solver error.

Fields are compared in gray matter, weighted by element volume. The ROI is a 10 mm sphere of gray
matter centred 20 mm below the scalp point nearest the coil.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _run
from benchmarks._simnibs import mesh_arrays

MODES = ("raw", "spr_global")


def _subject(ctx: _run.Context, sid: str) -> list[dict] | None:
    import cupy as cp

    from cunibs import Coil, Subject

    path = ctx.data.mesh(sid)
    subject = Subject.from_mesh(path)
    placements = _data.placements(subject, path)
    mesh = subject.mesh
    response = ctx.simnibs.call(
        "forward",
        {"coil": _data.COIL, "didt": _data.DIDT, "solver": "hypre", "threads": 0},
        frames=_data.frames(subject, placements),
        **mesh_arrays(mesh),
    )
    if response is None:
        subject.free()
        return None
    gm = mesh.tet_tags == _data.GRAY_MATTER
    # Only gray matter is compared, so only gray matter is held; ROIs are gray matter too.
    simnibs = response[1]["E"][:, gm]
    del response
    w = _fields.tet_volumes(mesh.nodes_mm, mesh.tet_nodes)[gm]
    in_gm = np.cumsum(gm) - 1
    rois = [in_gm[cp.asnumpy(r.elem_idx)] for r in _data.rois(subject, path)]

    def roi_mean(field: np.ndarray, roi: np.ndarray) -> float:
        return _fields.roi_mean(np.linalg.norm(field, axis=1), roi, w)

    coil = Coil.load(_data.COIL)
    pairs = [
        {
            "subject": sid,
            "target": label,
            "rdm": {},
            "roi_mean": {"simnibs_E": roi_mean(field, roi)},
        }
        for label, field, roi in zip(_data.TARGETS, simnibs, rois, strict=True)
    ]
    for mode in MODES:
        results = subject.iter_simulate(
            coil, placements, _data.DIDT, vectors=True, recovery=mode
        )
        for i, (pair, result) in enumerate(zip(pairs, results, strict=True)):
            field = result.E[gm]
            del result
            pair["rdm"][mode] = _fields.compare(field, simnibs[i], w)["rdm"]
            if mode == "raw":
                pair["roi_mean"]["cunibs_raw"] = roi_mean(field, rois[i])
    subject.free()
    return pairs


def run(ctx: _run.Context) -> dict | None:
    subjects = ctx.data.subjects[:1] if ctx.quick else ctx.data.subjects
    pairs = []
    for sid in subjects:
        pairs += _subject(ctx, sid) or []
    if not pairs:
        return None
    pairings = {
        f"{mode}__vs__E": {"rdm": _fields.quantiles([p["rdm"][mode] for p in pairs])}
        for mode in MODES
    }
    pairings["raw__vs__E"]["roi_mean_rel_diff"] = _fields.quantiles(
        [abs(p["roi_mean"]["cunibs_raw"] / p["roi_mean"]["simnibs_E"] - 1) for p in pairs]
    )
    return {
        "coil": _data.COIL,
        "simnibs_solver": "hypre",
        "roi": {"depth_mm": _data.ROI_DEPTH_MM, "radius_mm": _data.ROI_RADIUS_MM},
        "n_subjects": len({p["subject"] for p in pairs}),
        "n_pairs": len(pairs),
        "pairings": pairings,
        "pairs": [{k: p[k] for k in ("subject", "target", "roi_mean")} for p in pairs],
    }
