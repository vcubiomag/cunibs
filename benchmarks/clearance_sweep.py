"""How much the field at a cortical target depends on the clearance a placement is given.

Backs the clearance sentences of the cuNIBS paper. The clearance stands in for hair, an EEG cap
and segmentation error, which the head model does not contain. On every subject, at each of the
four targets, three coils from flat to double cone rest at each clearance in ``CLEARANCES_MM``
with the handle 45 degrees from posterior. Each pose is solved to ``REFERENCE_TOLERANCE`` and its
objective, the magnitude of the volume-weighted ROI mean E, is reported relative to the same
target and coil at the paper's 4 mm.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _objective, _run
from cunibs import Placement

COILS = ("MagStim_D70", "MagVenture_C-B70", "MagStim_DCC")
CLEARANCES_MM = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
# The relative change per mm is taken between these, the range hair and caps span.
SLOPE_MM = (2.0, 6.0)


def _subject(subject, labels) -> list[dict]:
    reference = CLEARANCES_MM.index(_data.CLEARANCE_MM)
    rows = []
    for label, roi in zip(labels, _data.rois(subject, labels), strict=True):
        sites = [
            Placement(label, _data.HANDLE_ANGLE_DEG, clearance_mm=c) for c in CLEARANCES_MM
        ]
        for name in COILS:
            coil = _data.load_coil(name)
            poses = subject.place(coil, sites)
            objective = _objective.forward_objective(subject, coil, _data.frames(poses), roi)
            rows.append(
                {
                    "coil": name,
                    "target": label,
                    "clearance_mm": [float(p.clearance_mm) for p in poses],
                    "objective_ratio": (objective / objective[reference]).tolist(),
                }
            )
    return rows


def _by_coil(rows: list[dict]) -> dict:
    lo, hi = (CLEARANCES_MM.index(c) for c in SLOPE_MM)
    out = {}
    for name in COILS:
        ratio = np.array([r["objective_ratio"] for r in rows if r["coil"] == name])
        out[name] = {
            "n": len(ratio),
            "objective_ratio": {
                f"{c:g}": _fields.quantiles(ratio[:, i]) for i, c in enumerate(CLEARANCES_MM)
            },
            "objective_per_mm": _fields.quantiles(
                (ratio[:, hi] - ratio[:, lo]) / (SLOPE_MM[1] - SLOPE_MM[0])
            ),
        }
    return out


def run(ctx: _run.Context) -> dict:
    subjects, labels = ctx.data.subjects, _data.TARGETS
    if ctx.quick:
        subjects, labels = subjects[:2], labels[:2]

    rows = []
    for sid in subjects:
        subject = ctx.data.subject(sid)
        rows.extend({"subject": sid, **r} for r in _subject(subject, labels))
        subject.free()
        print(sid, flush=True)

    clear = np.array([r["clearance_mm"] for r in rows])
    return {
        "n_subjects": len(subjects),
        "targets": list(labels),
        "coils": list(COILS),
        "clearances_mm": list(CLEARANCES_MM),
        "slope_between_mm": list(SLOPE_MM),
        "handle_deg": _data.HANDLE_ANGLE_DEG,
        "forward_tolerance": _objective.REFERENCE_TOLERANCE,
        "clearance_error_mm": float(np.abs(clear - np.array(CLEARANCES_MM)).max()),
        "n_solves": clear.size,
        "by_coil": _by_coil(rows),
        "poses": rows,
    }
