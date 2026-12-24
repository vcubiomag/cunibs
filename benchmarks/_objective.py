"""The placement objective the ADM and placement benchmarks share, and how it is scored.

The ROI is the one :func:`benchmarks._data.rois` resolves. The objective is the magnitude of the
volume-weighted ROI mean of the element field, which is what the reciprocity surrogate
approximates. Its reference value comes from a forward solve to ``REFERENCE_TOLERANCE``: at the
default tolerance the solve's own error is of the order of the surrogate errors being measured.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from benchmarks import _data, _fields
from cunibs.fem import MAX_BLOCK, solve_placements_block
from cunibs.placement.contact import build_contact_map, coil_reach_mm, contact_frames
from cunibs.placement.search import coil_hotspot_mm, pose_parameters

if TYPE_CHECKING:
    from collections.abc import Iterator

    from cunibs import Coil, Subject
    from cunibs.adm import ResolvedTarget
    from cunibs.fem import SolverContext
    from cunibs.placement.contact import PressFrame

REFERENCE_TOLERANCE = 1e-8


def objective(field: cp.ndarray, roi: ResolvedTarget) -> float:
    """The objective of one element field ``(n_tets, 3)``."""
    return float(cp.linalg.norm(roi.weights @ field[roi.elem_idx].astype(cp.float64)))


def forward_fields(
    subject: Subject, coil: Coil, frames: np.ndarray, tolerance: float = REFERENCE_TOLERANCE
) -> Iterator[cp.ndarray]:
    """Each frame's raw element field in turn, from a forward solve to ``tolerance``."""
    with _data.solving_to(subject, tolerance):
        for lo in range(0, len(frames), MAX_BLOCK):
            for r in solve_placements_block(
                subject.context,
                coil.positions_m,
                coil.moments,
                frames[lo : lo + MAX_BLOCK],
                _data.DIDT,
            ):
                yield r["E"]


def forward_objective(
    subject: Subject,
    coil: Coil,
    frames: np.ndarray,
    roi: ResolvedTarget,
    tolerance: float = REFERENCE_TOLERANCE,
) -> np.ndarray:
    """The objective at each frame from a forward solve of the raw element field."""
    fields = forward_fields(subject, coil, frames, tolerance)
    return np.array([objective(e, roi) for e in fields])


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


def lattice_in_disc(radius_mm: float, step_mm: float) -> np.ndarray:
    """The points ``(N, 2)`` of a ``step_mm`` lattice within ``radius_mm`` of its origin."""
    n = math.floor(radius_mm / step_mm)
    g = np.arange(-n, n + 1) * step_mm
    points = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    return points[(points**2).sum(axis=1) <= radius_mm**2 + 1e-9]


def resting_grid(
    ctx: SolverContext,
    coil: Coil,
    press: PressFrame,
    clearance_mm: float,
    spots: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """The untilted poses ``(P, 4, 4)`` at rest that put the coil's hotspot at each of ``spots``
    ``(N, 2)`` across the ``press`` axis, each at every ``angle_deg`` of handle, position outer
    and angle inner."""
    angles = np.radians(np.arange(0.0, 360.0, angle_deg))
    q = np.zeros((len(spots), len(angles), 5))
    q[:, :, :2], q[:, :, 2] = spots[:, None], angles
    params = pose_parameters(q.reshape(-1, 5), coil_hotspot_mm(coil), 1.0)
    width = float(np.linalg.norm(params[:, :2], axis=1).max()) + coil_reach_mm(coil)
    frames = contact_frames(build_contact_map(ctx, press, clearance_mm, width), coil, params)
    if not np.isfinite(frames).all():
        raise RuntimeError("a grid pose has no scalp to rest on")
    return frames
