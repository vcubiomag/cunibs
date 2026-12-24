"""The placement objective the ADM and conductivity benchmarks share, and how it is scored.

The ROI is the one :func:`benchmarks._data.rois` resolves. The objective is the magnitude of the
volume-weighted ROI mean of the element field, which is what the reciprocity surrogate
approximates. Its reference value comes from a forward solve to ``REFERENCE_TOLERANCE``: at the
default tolerance the solve's own error is of the order of the surrogate errors being measured.

Candidate positions are a 5 mm raster in the tangent plane at the target, clipped to a 20 mm disc.
"""

from __future__ import annotations

import math

import numpy as np

from benchmarks import _data, _fields

SEARCH_RADIUS_MM = 20.0
SEARCH_SPACING_MM = 5.0
REFERENCE_TOLERANCE = 1e-8


def cortical_target(subject, cap_path, label: str):
    """The :class:`~cunibs.adm.Target` under electrode ``label`` of ``cap_path``'s cap."""
    from cunibs.adm import Target

    (center,) = _data.roi_centers(subject, cap_path, (label,))
    return Target(center, region="gray_matter", radius_mm=_data.ROI_RADIUS_MM)


def candidate_centers(subject, center_mm) -> np.ndarray:
    """The raster ``(C, 3)`` in the scalp's tangent plane nearest ``center_mm``."""
    import cupy as cp

    from cunibs.fem.placement import compute_coil_transforms

    at = np.asarray(center_mm, dtype=np.float64).reshape(1, 3)
    frame = cp.asnumpy(compute_coil_transforms(subject.context, at, None, 0.0))[0]
    steps = np.arange(
        -SEARCH_RADIUS_MM, SEARCH_RADIUS_MM + SEARCH_SPACING_MM / 2, SEARCH_SPACING_MM
    )
    offsets = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    offsets = offsets[(offsets**2).sum(axis=1) <= SEARCH_RADIUS_MM**2]
    return frame[:3, 3] + offsets @ frame[:3, :2].T


def forward_fields(subject, coil, frames: np.ndarray):
    """Each frame's raw element field in turn, from a forward solve to ``REFERENCE_TOLERANCE``."""
    from cunibs.fem import MAX_BLOCK, solve_placements_block

    solver = subject.context.solver
    default = solver.tolerance
    # The tolerance is not a public setting.
    solver.tolerance = REFERENCE_TOLERANCE
    try:
        for lo in range(0, len(frames), MAX_BLOCK):
            for r in solve_placements_block(
                subject.context,
                coil.positions_m,
                coil.moments,
                frames[lo : lo + MAX_BLOCK],
                _data.DIDT,
            ):
                yield r["E"]
    finally:
        solver.tolerance = default


def forward_objective(subject, coil, frames: np.ndarray, roi) -> np.ndarray:
    """The objective at each frame from a forward solve of the raw element field."""
    import cupy as cp

    return np.array(
        [
            float(cp.linalg.norm(roi.weights @ e[roi.elem_idx].astype(cp.float64)))
            for e in forward_fields(subject, coil, frames)
        ]
    )


def score(test: np.ndarray, ref: np.ndarray) -> dict:
    """How well ``test`` stands in for ``ref`` over a candidate set.

    Errors are relative to the best reference objective. ``loss`` is the reference objective
    given up by taking ``test``'s pick, relative to the best.
    """
    err = np.abs(test - ref) / ref.max()
    pick, best = int(np.argmax(test)), int(np.argmax(ref))
    return {
        "n_candidates": int(ref.size),
        "median_error": float(np.median(err)),
        "max_error": float(err.max()),
        "spearman": _fields.spearman(test, ref),
        "same_pick": pick == best,
        "loss": float((ref[best] - ref[pick]) / ref[best]),
    }


def resting_grid(radius_mm: float, step_mm: float, angle_deg: float, hotspot: np.ndarray):
    """Untilted search poses ``(P, 5)`` with the coil's hotspot on a ``step_mm`` lattice through
    the press axis within ``radius_mm``, each at every ``angle_deg`` of handle, position outer and
    angle inner."""
    import cupy as cp

    n = math.floor(radius_mm / step_mm)
    g = np.arange(-n, n + 1) * step_mm
    gu, gv = np.meshgrid(g, g, indexing="ij")
    keep = gu**2 + gv**2 <= radius_mm**2 + 1e-9
    th = np.radians(np.arange(0.0, 360.0, angle_deg))
    hv = np.stack([gu[keep], gv[keep]], 1).repeat(len(th), 0)
    ang = np.tile(th, int(keep.sum()))
    c, s = np.cos(ang), np.sin(ang)
    turned = np.stack([c * hotspot[0] - s * hotspot[1], s * hotspot[0] + c * hotspot[1]], 1)
    return cp.asarray(np.concatenate([hv - turned, ang[:, None], np.zeros((len(ang), 2))], 1))
