"""The cross-code difference beside other things that move the field: mesh, recovery, conductivity.

Backs the comparison of the cuNIBS paper (the cross-code ROI difference, how many times smaller
it is than the mesh-resolution and conductivity effects, and the agreement figure's budget panel)
and the context table and budget figure of the recovery paper (code, mesh resolution, recovery
rule and conductivity, and how many times the recovery effect exceeds the cross-code difference).

Every source is a relative change in the volume-weighted mean |E| over the cortical ROI. The
cross-code value is the median over field_agreement's pairs of the change between cuNIBS ``raw``
and the SimNIBS element field. The recovery value is the largest median change of a recovery rule
from ``harmonic``, from recovery_in_practice. The conductivity value is the median coefficient of
variation of the ROI mean over uq_cohort's pairs. A source whose benchmark has not run on this
machine is left out.

The mesh value is measured here with the ``harmonic`` field, at all four targets, as the change
from the finest ladder rung that fits on the device to the standard rung (scale 1.0), which is the
resolution of every cohort mesh. Its median over the targets is the source. The coil frames and ROI
centres are fixed once on the subject's own mesh and reused on every rung, because a pose
re-derived per rung tilts with the remeshed scalp.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _measure, _run


def _rung(rung: _data.Rung, placements, frames: np.ndarray, centers: np.ndarray) -> dict:
    import cupy as cp

    from cunibs import Coil, Subject
    from cunibs.fem import ensure_recovery, solve_placements_block

    subject = Subject.from_mesh(rung.path)
    try:
        coil = Coil.load(_data.COIL)
        recovery = ensure_recovery(subject.context, "harmonic")
        mesh = subject.mesh
        w = _fields.tet_volumes(mesh.nodes_mm, mesh.tet_nodes)
        roi_means = []
        # One placement per solve: the finest rung that fits holds one field and no more.
        for placement, frame, center in zip(placements, frames, centers, strict=True):
            (result,) = solve_placements_block(
                subject.context,
                coil.positions_m,
                coil.moments,
                _data.sites([placement]),
                _data.DIDT,
                recovery=recovery,
                transforms=frame[None],
                vectors=False,
                potential=False,
            )
            magn = cp.asnumpy(result["magnE"])
            del result
            roi = cp.asnumpy(subject.roi(center, radius_mm=_data.ROI_RADIUS_MM).elem_idx)
            roi_means.append(_fields.roi_mean(magn, roi, w))
        return {"scale": rung.scale, "n_tets": mesh.n_tets, "roi_mean": roi_means}
    finally:
        subject.free()


def _change(coarse: dict, fine: dict, labels) -> dict:
    per = [abs(c / f - 1) for c, f in zip(coarse["roi_mean"], fine["roi_mean"], strict=True)]
    return {
        "roi_mean": {
            "per_target": dict(zip(labels, per, strict=True)),
            "median": float(np.median(per)),
        }
    }


def _mesh_resolution(ctx: _run.Context) -> dict | None:
    from cunibs import Subject

    labels = _data.TARGETS[:1] if ctx.quick else _data.TARGETS
    path = ctx.data.mesh(ctx.data.ladder[0].subject)
    subject = Subject.from_mesh(path)
    placements = _data.placements(subject, path, labels=labels)
    frames = _data.frames(subject, placements)
    centers = _data.roi_centers(subject, path, labels)
    subject.free()

    ladder = ctx.data.ladder
    standard = next((r for r in ladder if r.scale == 1.0), None)
    if standard is None:
        return None
    finest, skipped = None, []
    for rung in reversed(ladder):
        try:
            finest = _rung(rung, placements, frames, centers)
        except MemoryError:
            skipped.append(rung.scale)
        _measure.free_pools()
        if finest:
            break
    if finest is None:
        return None
    base = _rung(standard, placements, frames, centers)
    _measure.free_pools()
    return {
        "targets": list(labels),
        "finest": finest,
        "standard": base,
        "skipped_scales": skipped,
        "standard_vs_finest": _change(base, finest, labels),
    }


def run(ctx: _run.Context) -> dict:
    values: dict = {"roi": {"depth_mm": _data.ROI_DEPTH_MM, "radius_mm": _data.ROI_RADIUS_MM}}
    sources: dict[str, float] = {}

    agreement = ctx.result("field_agreement")
    if agreement:
        pairing = agreement["pairings"]["raw__vs__E"]
        values["cross_code"] = {
            "n_pairs": agreement["n_pairs"],
            "roi_mean": pairing["roi_mean_rel_diff"]["median"],
        }
        sources["cross_code"] = values["cross_code"]["roi_mean"]

    mesh = _mesh_resolution(ctx)
    if mesh:
        values["mesh_resolution"] = mesh
        sources["mesh_resolution"] = mesh["standard_vs_finest"]["roi_mean"]["median"]

    practice = ctx.result("recovery_in_practice")
    if practice:
        by_mode = practice["roi_by_mode"]
        values["recovery_rule"] = by_mode["relative_change"]
        sources["recovery_rule"] = by_mode["largest_relative_change"]

    cohort = ctx.result("uq_cohort")
    if cohort:
        values["conductivity"] = cohort["cohort"]["roi_mean_cov"]
        sources["conductivity"] = cohort["cohort"]["roi_mean_cov"]["median"]

    values["sources"] = sources
    values["ratios"] = {
        f"{a}_over_{b}": sources[a] / sources[b]
        for a, b in (
            ("mesh_resolution", "cross_code"),
            ("recovery_rule", "cross_code"),
            ("conductivity", "cross_code"),
        )
        if a in sources and b in sources
    }
    return values
