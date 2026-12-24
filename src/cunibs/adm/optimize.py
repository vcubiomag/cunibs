"""Coil-placement optimization over a scalp position set and in-plane rotation.

Each candidate position is projected onto the scalp once. The in-plane rotation is a rigid rotation
of the whole coil, so every target E-component ``E_d(θ)`` is band-limited in the angle. The optimum
rotation comes from sampling ``E_d(θ)`` at a few angles, interpolating them trigonometrically to a
fine grid and refining that grid's maximum with a parabola, without any FEM solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import check_didt
from cunibs.adm.reciprocity import (
    THETA_RANK,
    ReciprocityField,
    build_reciprocity,
    evaluate_frames,
    functional,
)
from cunibs.fem.placement import compute_coil_transforms
from cunibs.placement.pose import CoilPose

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.target import ResolvedTarget, Target
    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext
    from cunibs.simulation import Subject


# Distance from the centre to each reported handle point, along the handle direction.
_HANDLE_MM = 50.0


@dataclass(eq=False)
class OptimizeResult:
    """Best placement plus the best handle at every candidate centre, all as host arrays.

    ``best_pose`` is the optimum's frame, ready for a forward solve: ``Subject.simulate(coil,
    result.best_pose)``.
    """

    best_pose: CoilPose
    best_center_mm: npt.NDArray[np.float64]  # scalp contact point of the optimum
    best_handle_mm: npt.NDArray[np.float64]  # a point 50 mm out along the optimum handle
    best_E: npt.NDArray[np.float64]  # target E-vector components (per adjoint direction)
    best_objective: float  # |mean E| over the ROI (magnitude target) or signed mean E·ê
    centers_mm: npt.NDArray[np.float64]  # (C,3) scalp contact point per candidate
    center_objective: npt.NDArray[np.float64]  # (C,) optimum objective per candidate
    center_handle_mm: npt.NDArray[np.float64]  # (C,3) optimum handle point per candidate


def _objective(e: np.ndarray, magnitude: bool) -> np.ndarray:
    """Scalar objective from E-vectors ``(..., D)``: |E| for magnitude, else signed E·ê."""
    return np.linalg.norm(e, axis=-1) if magnitude else e[..., 0]


def _turned(frames: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Coil-to-head affines ``(..., 4, 4)`` turned about the coil's own axis, which carries its
    handle ``y`` towards ``-x``."""
    turn = np.zeros((*np.shape(angles), 4, 4))
    turn[..., 0, 0] = turn[..., 1, 1] = np.cos(angles)
    turn[..., 1, 0] = np.sin(angles)
    turn[..., 0, 1] = -turn[..., 1, 0]
    turn[..., 2, 2] = turn[..., 3, 3] = 1.0
    return frames @ turn


def _best_angle(e: np.ndarray, resolution: int, magnitude: bool) -> np.ndarray:
    """The angle of each row's largest objective, from E-vectors ``(C, K, D)`` at K evenly spaced
    ones: they are interpolated to ``resolution`` angles, and a parabola through the largest and
    its two neighbours places it between them."""
    n = e.shape[1]
    fine = np.fft.irfft(np.fft.rfft(e, axis=1), resolution, axis=1) * (resolution / n)
    f = _objective(fine, magnitude)
    k = f.argmax(axis=1)
    before, top, after = (f[np.arange(len(f)), (k + o) % resolution] for o in (-1, 0, 1))
    bend = before - 2.0 * top + after
    shift = np.where(bend < 0.0, 0.5 * (before - after) / np.where(bend < 0.0, bend, 1.0), 0.0)
    return (k + np.clip(shift, -0.5, 0.5)) * (2.0 * math.pi / resolution)


def optimize(
    subject: Subject | SolverContext,
    coil: Coil,
    target: Target | ResolvedTarget,
    centers_mm: npt.ArrayLike,
    *,
    n_samples: int = 9,
    resolution: int = 512,
    distance_mm: float = 4.0,
    didt: float = 1e6,
) -> OptimizeResult:
    """Search ``centers_mm`` × rotations for the coil placement that is best for ``target``, with no
    per-placement FEM solve: :func:`optimize_placement` on the target's
    :func:`~cunibs.adm.build_reciprocity`, which can be kept for other coils and centres."""
    return optimize_placement(
        build_reciprocity(subject, target),
        coil,
        centers_mm,
        n_samples=n_samples,
        resolution=resolution,
        distance_mm=distance_mm,
        didt=didt,
    )


def optimize_placement(
    recip: ReciprocityField,
    coil: Coil,
    centers_mm: npt.ArrayLike,
    *,
    n_samples: int = 9,
    resolution: int = 512,
    distance_mm: float = 4.0,
    didt: float = 1e6,
) -> OptimizeResult:
    """Find the coil position and in-plane angle maximizing the target objective.

    ``centers_mm`` is a set of candidate scalp targets ``(C,3)`` (each is projected onto the scalp),
    and ``distance_mm`` the coil's offset from it. ``E_d(θ)`` is sampled at ``n_samples`` (odd)
    angles and Fourier-interpolated to ``resolution`` points. A parabola refines the objective's
    maximum on those points, and the field is evaluated again at that angle.

    ``didt`` is the coil current's rate of change in A/s. It scales ``best_E`` linearly and
    leaves the chosen placement unchanged.
    """
    check_didt(didt)
    if n_samples < 1 or n_samples % 2 == 0:
        raise ValueError("n_samples must be odd for symmetric Fourier interpolation.")
    if resolution < max(n_samples, 2):
        raise ValueError(
            f"resolution must be at least 2 and at least n_samples ({n_samples}), "
            f"got {resolution}."
        )
    if not (math.isfinite(distance_mm) and distance_mm >= 0.0):
        raise ValueError(f"distance_mm must be non-negative and finite, got {distance_mm!r}.")
    centers = np.asarray(cp.asnumpy(centers_mm), dtype=np.float64).reshape(-1, 3)
    if len(centers) == 0:
        raise ValueError("centers_mm must hold at least one scalp position.")

    # No handle: the angles are measured from whichever axis each centre's frame comes with.
    base = cp.asnumpy(compute_coil_transforms(recip.ctx, centers, None, distance_mm))
    turns = 2.0 * math.pi * np.arange(n_samples) / n_samples
    swept = cp.asarray(_turned(base[:, None], turns).reshape(-1, 4, 4))
    # Accurate enough to rank the angles.
    e = cp.asnumpy(functional(recip, coil, swept, didt, THETA_RANK))
    angle = _best_angle(e.reshape(len(base), n_samples, -1), resolution, recip.magnitude)
    frames = _turned(base, angle)
    e = evaluate_frames(recip, coil, frames, didt)
    objective = _objective(e, recip.magnitude)
    scalp = base[:, :3, 3] + distance_mm * base[:, :3, 2]
    handles = scalp + _HANDLE_MM * frames[:, :3, 1]
    best = int(np.argmax(objective))
    return OptimizeResult(
        best_pose=CoilPose(frames[best]),
        best_center_mm=scalp[best],
        best_handle_mm=handles[best],
        best_E=e[best],
        best_objective=float(objective[best]),
        centers_mm=scalp,
        center_objective=objective,
        center_handle_mm=handles,
    )
