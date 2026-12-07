"""Resting against fixed-offset placements, over the cohort and every bundled coil.

Backs the resting and fixed-offset placement results of the cuNIBS paper, tab:rigid, fig_rigid(d)
and the forward-solve count of tab:design. At each subject and target, every coil is placed two
ways with the same site and handle direction: at rest (``Subject.place``, the casing 4 mm from the
scalp) and at a fixed offset, a frame whose origin sits 4 mm out along the smoothed normal of the
skin triangle under the site, the convention of SimNIBS. For each fixed-offset placement the exact
casing-to-scalp clearance says whether, and how deeply, the casing enters the head. Where it
clears the scalp, both placements are solved and the fixed-offset ROI objective is divided by the
resting one; ``n_solves`` counts those solves.

A coil is shaped to the head when any of its dipole moments tilts away from the coil axis and flat
when every moment is parallel to it. ``by_shape`` holds each group's counts and the range of its
coils' counts and median depths.
"""

from __future__ import annotations

import math

import numpy as np

from benchmarks import _data, _fields, _objective, _run


def _rigid(subject, cap_path, poses) -> np.ndarray:
    """The fixed-offset frame at each resting placement's site, with its handle direction."""
    import cupy as cp

    from cunibs.fem.placement import compute_coil_transforms
    from cunibs.head import read_cap

    cap = read_cap(cap_path)
    centers = np.stack([cap[p.site.center] for p in poses])
    handles = centers + 20.0 * np.stack([p.rotation[:, 1] for p in poses])
    return cp.asnumpy(
        compute_coil_transforms(subject.context, centers, handles, _data.DISTANCE_MM)
    )


def _subject(subject, path, coils, labels) -> list[dict]:
    from cunibs.adm import resolve_target
    from cunibs.placement.clearance import pose_clearances

    rows = []
    for name, coil in coils:
        rest = _data.placements(subject, path, labels=labels, coil=coil)
        rigid = _rigid(subject, path, rest)
        rigid_clear = pose_clearances(subject.context, coil, rigid)
        for i, (label, pose) in enumerate(zip(labels, rest, strict=True)):
            ratio = math.nan
            # A frame deep in the head can put a dipole on a node, where the source overflows fp32;
            # its field is not a coil's anyway, so only frames whose casing clears the scalp are
            # solved.
            if rigid_clear[i] >= 0.0:
                roi = resolve_target(subject, _objective.cortical_target(subject, path, label))
                obj = _objective.forward_objective(
                    subject, coil, np.stack([pose.matrix, rigid[i]]), roi
                )
                ratio = float(obj[1] / obj[0])
            rows.append(
                {
                    "coil": name,
                    "target": label,
                    "rest_clearance_mm": float(pose.clearance_mm),
                    "rest_tilt_deg": float(pose.tilt_deg),
                    "rigid_clearance_mm": float(rigid_clear[i]),
                    "objective_ratio": ratio,
                }
            )
    return rows


def _by_coil(rows: list[dict], shaped: dict[str, bool]) -> list[dict]:
    out = []
    for name in sorted({r["coil"] for r in rows}):
        rs = [r for r in rows if r["coil"] == name]
        clear = np.array([r["rigid_clearance_mm"] for r in rs])
        inside = clear < 0.0
        obj = [r["objective_ratio"] for r in rs if r["rigid_clearance_mm"] >= 0.0]
        out.append(
            {
                "coil": name,
                "shaped": shaped[name],
                "n": len(rs),
                "n_rigid_inside": int(inside.sum()),
                "rigid_depth_mm": _fields.quantiles(-clear[inside]) if inside.any() else None,
                "rest_tilt_deg": _fields.quantiles([r["rest_tilt_deg"] for r in rs]),
                "objective_ratio": _fields.quantiles(obj or [math.nan]),
            }
        )
    return out


def _by_shape(by_coil: list[dict]) -> dict:
    out = {}
    for shape, shaped in (("shaped", True), ("flat", False)):
        coils = [c for c in by_coil if c["shaped"] == shaped]
        counts = [c["n_rigid_inside"] for c in coils]
        depths = [c["rigid_depth_mm"]["median"] for c in coils if c["rigid_depth_mm"]]
        out[shape] = {
            "n_coils": len(coils),
            "n_poses": sum(c["n"] for c in coils),
            "n_rigid_inside": sum(counts),
            "n_rigid_inside_per_coil": {"min": min(counts), "max": max(counts)},
            "median_rigid_depth_mm": {"min": min(depths), "max": max(depths)}
            if depths
            else None,
        }
    return out


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, Subject, bundled_coils

    names = sorted(bundled_coils())
    subjects, labels = ctx.data.subjects, _data.TARGETS
    if ctx.quick:
        subjects, labels = subjects[:1], labels[:2]
        names = [_data.COIL, "MagStim_D70", "MagStim_DCC"]
    coils = [(n, Coil.load(n)) for n in names]
    shaped = {n: bool(np.any(c.moments[:, :2])) for n, c in coils}

    rows = []
    for sid in subjects:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        rows.extend({"subject": sid, **r} for r in _subject(subject, path, coils, labels))
        subject.free()
        n_in = sum(r["rigid_clearance_mm"] < 0.0 for r in rows if r["subject"] == sid)
        print(f"{sid}: {n_in} fixed-offset placements inside the head", flush=True)

    rest_clear = np.array([r["rest_clearance_mm"] for r in rows])
    rigid_clear = np.array([r["rigid_clearance_mm"] for r in rows])
    cb70 = [r for r in rows if r["coil"] == _data.COIL]
    by_coil = _by_coil(rows, shaped)
    return {
        "n_subjects": len(subjects),
        "targets": list(labels),
        "n_coils": len(coils),
        "clearance_mm": _data.CLEARANCE_MM,
        "rigid_distance_mm": _data.DISTANCE_MM,
        "rest_clearance_mm": {"min": float(rest_clear.min()), "max": float(rest_clear.max())},
        "n_poses": len(rows),
        "n_solves": 2 * int((rigid_clear >= 0.0).sum()),
        "n_rigid_inside": int((rigid_clear < 0.0).sum()),
        "n_coils_ever_inside": sum(c["n_rigid_inside"] > 0 for c in by_coil),
        "benchmark_coil": {
            "n_rigid_inside": sum(r["rigid_clearance_mm"] < 0.0 for r in cb70),
            "rest_tilt_deg": _fields.quantiles([r["rest_tilt_deg"] for r in cb70]),
            "objective_ratio": _fields.quantiles(
                [r["objective_ratio"] for r in cb70 if r["rigid_clearance_mm"] >= 0.0]
            ),
        },
        "by_shape": _by_shape(by_coil),
        "by_coil": by_coil,
        "poses": rows,
    }
