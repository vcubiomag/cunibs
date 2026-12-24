"""What a fixed-offset placement that puts the casing inside the head reports, against resting.

Backs the cuNIBS paper's statement of how far the ROI objective of a fixed-offset placement whose
casing enters the scalp departs from the objective of the resting placement at the same site, for
the bent benchmark coil and a flat figure-8. ``placement_rest`` solves only the fixed-offset
placements that clear the scalp; this stage solves the ones that do not, which is what a search
over fixed offsets would score.

At every subject and target, each coil is placed at rest and at the fixed offset exactly as in
``placement_rest``. Where the fixed-offset casing enters the scalp, both are solved forward and the
fixed-offset objective is divided by the resting one. A dipole that sits on a mesh node makes the
source singular there, so each site records how close the coil's nearest dipole comes to a node.
The summary counts the sites with a dipole within ``NODE_GUARD_MM`` of a node and is repeated over
the other, guarded sites, with the deepest casing among them, over the near-node sites that are no
deeper than those, over bins of casing depth with and without the sites that have a dipole within
``NODE_TIGHT_MM`` of a node, and over the sites whose casing is more than ``DEEP_MM`` inside.
"""

from __future__ import annotations

import itertools

import cupy as cp
import numpy as np

from benchmarks import _data, _fields, _objective, _run
from cunibs.placement.clearance import pose_clearances

COILS = (_data.COIL, "MagStim_D70")
NODE_GUARD_MM = 1.0
# A dipole this close to a node is where the unresolved source shows in the objective.
NODE_TIGHT_MM = 0.25
DEEP_MM = 10.0


def _nearest_node_mm(nodes_mm, coil, frame: np.ndarray) -> float:
    """The smallest distance from any of the coil's dipoles, placed by ``frame``, to a mesh node."""
    dipoles = cp.asarray(coil.positions_m * 1e3 @ frame[:3, :3].T + frame[:3, 3])
    best = np.inf
    for lo in range(0, int(dipoles.shape[0]), 16):
        d2 = ((nodes_mm[None, :, :] - dipoles[lo : lo + 16, None, :]) ** 2).sum(axis=2)
        best = min(best, float(cp.sqrt(d2.min())))
    return best


def _subject(subject, labels) -> list[dict]:
    rows = []
    rois = _data.rois(subject, labels)
    for name in COILS:
        coil = _data.load_coil(name)
        rest = _data.placements(subject, labels=labels, coil=coil)
        rigid = _data.fixed_offset_frames(subject, rest)
        clear = pose_clearances(subject.context, coil, rigid)
        for i, (label, pose, roi) in enumerate(zip(labels, rest, rois, strict=True)):
            if clear[i] >= 0.0:
                continue
            obj = _objective.forward_objective(
                subject, coil, np.stack([pose.matrix, rigid[i]]), roi
            )
            rows.append(
                {
                    "coil": name,
                    "target": label,
                    "depth_mm": float(-clear[i]),
                    "objective_ratio": float(obj[1] / obj[0]),
                    "nearest_node_mm": _nearest_node_mm(
                        subject.context.nodes_mm, coil, rigid[i]
                    ),
                }
            )
    return rows


def _summary(rows: list[dict]) -> dict:
    if not rows:
        return {"n_inside": 0}
    guarded = [r for r in rows if r["nearest_node_mm"] >= NODE_GUARD_MM]
    deep = [r["objective_ratio"] for r in rows if r["depth_mm"] > DEEP_MM]
    # The guarded sites are all shallow, so the near-node sites they are set against are the ones
    # no deeper than the deepest of them.
    shallow = max((r["depth_mm"] for r in guarded), default=0.0)
    matched = [
        r["objective_ratio"]
        for r in rows
        if r["nearest_node_mm"] < NODE_GUARD_MM and r["depth_mm"] <= shallow
    ]
    edges = (
        (0.0, shallow, 3.0, DEEP_MM, float("inf"))
        if 0.0 < shallow < 3.0
        else (0.0, 3.0, DEEP_MM, float("inf"))
    )
    by_depth = []
    for lo, hi in itertools.pairwise(edges):
        inside = [r for r in rows if lo < r["depth_mm"] <= hi]
        ratios = [r["objective_ratio"] for r in inside]
        apart = [r["objective_ratio"] for r in inside if r["nearest_node_mm"] >= NODE_TIGHT_MM]
        by_depth.append(
            {
                "above_mm": lo,
                "up_to_mm": None if hi == float("inf") else hi,
                "n": len(ratios),
                "objective_ratio_median": float(np.median(ratios)) if ratios else None,
                "n_apart": len(apart),
                "objective_ratio_median_apart": float(np.median(apart)) if apart else None,
            }
        )
    return {
        "n_inside": len(rows),
        "objective_ratio": _fields.quantiles([r["objective_ratio"] for r in rows]),
        "n_near_node": len(rows) - len(guarded),
        "n_guarded": len(guarded),
        "objective_ratio_guarded": _fields.quantiles([r["objective_ratio"] for r in guarded])
        if guarded
        else None,
        "max_depth_guarded_mm": max((r["depth_mm"] for r in guarded), default=None),
        "n_near_node_as_shallow": len(matched),
        "objective_ratio_near_node_as_shallow": float(np.median(matched)) if matched else None,
        "by_depth": by_depth,
        "n_deep": len(deep),
        "objective_ratio_deep": _fields.quantiles(deep) if deep else None,
    }


def run(ctx: _run.Context) -> dict:
    subjects, labels = ctx.data.subjects, _data.TARGETS
    if ctx.quick:
        subjects, labels = subjects[:2], labels[:2]

    rows = []
    for sid in subjects:
        subject = ctx.data.subject(sid)
        rows += [{"subject": sid, **r} for r in _subject(subject, labels)]
        subject.free()
        print(f"{sid}: {sum(r['subject'] == sid for r in rows)} sites inside", flush=True)

    return {
        "n_subjects": len(subjects),
        "targets": list(labels),
        "rigid_distance_mm": _data.DISTANCE_MM,
        "node_guard_mm": NODE_GUARD_MM,
        "node_tight_mm": NODE_TIGHT_MM,
        "deep_mm": DEEP_MM,
        "reference_tolerance": _objective.REFERENCE_TOLERANCE,
        "by_coil": {name: _summary([r for r in rows if r["coil"] == name]) for name in COILS},
        "sites": rows,
    }
