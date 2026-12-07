"""Fast per-placement target E-field evaluation from a sampled reciprocity field."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import check_didt
from cunibs.placement.pose import CoilPose
from cunibs.solver import adm_evaluate, adm_mark

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from cunibs.adm.reciprocity import ReciprocityField
    from cunibs.coil import Coil


def _pose_frames(poses: Sequence[CoilPose]) -> cp.ndarray:
    """Coil-to-head affines ``(P,4,4)`` of ``poses``, translation in mm."""
    for pose in poses:
        if not isinstance(pose, CoilPose):
            raise TypeError(f"expected CoilPose items, got {type(pose).__name__}.")
    return cp.asarray(np.array([p.matrix for p in poses], dtype=np.float64).reshape(-1, 4, 4))


# Slack on the grid bounds, in cells. At a 3 mm spacing this is 3 nm (noise). The kernel's is
# wider, since it rounds to fp32, so a dipole it faults on always fails this check too.
_INDEX_TOL = 1e-6


def _raise_off_grid(recip: ReciprocityField, coil: Coil, frames: cp.ndarray, cand: int) -> None:
    """Raise the off-grid error for candidate ``cand``, naming its first dipole outside."""
    grid = recip.grid
    frame = cp.asnumpy(frames[cand])
    pos_mm = coil.positions_m * 1e3 @ frame[:3, :3].T + frame[:3, 3]
    origin_mm = np.asarray(grid.origin_m) * 1e3
    upper_mm = np.asarray(grid.upper_m) * 1e3
    slack_mm = _INDEX_TOL * np.asarray(grid.spacing_m) * 1e3
    # >= / <= so that a non-finite coordinate compares false and fails.
    bad = ~((pos_mm >= origin_mm - slack_mm) & (pos_mm <= upper_mm + slack_mm))
    if not bad.any():
        raise AssertionError(
            "the evaluator reported a dipole off the grid that the host check passed"
        )
    axis = int(np.argmax(bad.any(axis=0)))
    at = float(pos_mm[np.argmax(bad[:, axis]), axis])
    lo, hi = float(origin_mm[axis]), float(upper_mm[axis])
    raise ValueError(
        f"A coil dipole falls outside the reciprocity grid: sample {cand} of {frames.shape[0]} "
        f"on axis {axis} ({'xyz'[axis]}), dipole at {at:.3f} mm against a grid spanning "
        f"[{lo:.3f}, {hi:.3f}] mm ({lo - at if at < lo else at - hi:.3f} mm outside). Rebuild the "
        "reciprocity field so the grid covers it: widen centers_mm or margin_mm, or "
        "evaluate poses at the distance_mm the grid was built with."
    )


def _evaluate_native(
    recip: ReciprocityField, coil: Coil, frames: cp.ndarray, didt: float
) -> cp.ndarray:
    """Target E-vectors ``(P, D)`` for ``frames``, sampling any cell a frame needs that is not yet.

    One warp per candidate transforms the coil, interpolates every direction at each dipole, adds
    the mesh nodes near it directly and reduces the dot products, all on chip. A dipole in a cell
    the coverage did not sample is reported rather than read; its frame's points are then sampled
    and the call re-run, so a frame outside the coverage costs its own sampling once and is never
    answered from zeros.
    """
    check_didt(didt)
    grid = recip.grid
    frames = cp.ascontiguousarray(frames, dtype=cp.float64).reshape(-1, 4, 4)
    pos = cp.ascontiguousarray(cp.asarray(coil.positions_m, dtype=cp.float32))
    mom = cp.ascontiguousarray(cp.asarray(coil.moments, dtype=cp.float32))
    stream = cp.cuda.get_current_stream().ptr
    n_dir = recip.n_directions
    n_frames = int(frames.shape[0])
    out = cp.empty((n_frames, n_dir), dtype=cp.float64)
    if n_frames == 0:
        return out
    fault = cp.empty(2, dtype=cp.int32)
    q = recip.q.reshape(-1)
    for attempt in range(2):
        fault.fill(n_frames)
        adm_evaluate(
            frames,
            pos,
            mom,
            q,
            *recip.slot_arrays(),
            *grid.kernel_args,
            n_dir,
            float(didt),
            out,
            fault,
            stream,
        )
        off_grid, unsampled = (int(x) for x in cp.asnumpy(fault))
        if off_grid < n_frames:
            _raise_off_grid(recip, coil, frames, off_grid)
        if unsampled == n_frames:
            return out
        if attempt == 0:
            need = cp.zeros(grid.n_points, dtype=cp.uint8)
            adm_mark(frames, pos, *grid.kernel_args, need, stream)
            recip.sample_points(cp.flatnonzero(need))
    raise AssertionError(
        "cells were still unsampled after sampling every point the frames need"
    )


def evaluate(
    recip: ReciprocityField,
    coil: Coil,
    poses: CoilPose | Sequence[CoilPose],
    didt: float = 1e6,
) -> npt.NDArray[np.float64]:
    """Target E-vector (component per adjoint direction) for each pose via grid interpolation.

    Returns ``(P, D)``, or ``(D,)`` for a single pose: for magnitude targets ``D=3``
    (orthonormal basis, ``|E| = ‖row‖``); for a directional target ``D=1``. No FEM solve: the
    cached Q-field is interpolated, with the mesh nodes nearest each dipole summed directly.

    ``didt`` is the coil current's rate of change in A/s; the field is linear in it.
    """
    single = isinstance(poses, CoilPose)
    pls = [poses] if single else list(poses)
    e = cp.asnumpy(_evaluate_native(recip, coil, _pose_frames(pls), didt))
    return e[0] if single else e


def evaluate_frames(
    recip: ReciprocityField,
    coil: Coil,
    transforms: npt.ArrayLike,
    didt: float = 1e6,
) -> npt.NDArray[np.float64]:
    """Target E-vector ``(P,D)`` for coil-to-head affines given directly, one per placement.

    ``transforms`` is ``(P,4,4)`` with the rotation in ``[:3,:3]`` and a translation in **mm** in
    ``[:3,3]``: :func:`evaluate` on the raw matrices.
    """
    return cp.asnumpy(
        _evaluate_native(recip, coil, cp.asarray(transforms, dtype=cp.float64), didt)
    )
