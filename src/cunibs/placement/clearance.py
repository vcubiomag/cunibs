"""How far a posed coil's casing is from the scalp, and the pose moved along its own axis until it
rests at a clearance.

Both come from the contact map along the pose's own axis (see :mod:`cunibs.placement.contact`):
its seat is how far the coil must move out along that axis for its casing samples to clear the
scalp by the clearance. A pose whose casing clears the scalp is then measured exactly, casing
triangle against scalp triangle.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs.placement.contact import (
    CERTIFY_TOL_MM,
    MAX_REACH_MM,
    PressFrame,
    casing_contacts,
    casing_triangles,
    certify_frames,
    contact_clusters,
    contact_frames,
)
from cunibs.placement.pose import CoilIntersectsHeadWarning, CoilPose
from cunibs.placement.rest import axis_map

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext

# A casing closer to the scalp than this touches it.
TOUCH_MM = CERTIFY_TOL_MM
# The warning names the caller's line, outside the library.
_PACKAGE_DIR = str(Path(__file__).resolve().parents[1])


def _axis_frame(matrix: npt.NDArray[np.float64]) -> PressFrame:
    """The map frame pressing along a pose's own outward axis, with its origin at the coil's.

    ``t1`` is the coil's y axis and ``t2`` its x axis, so the frame is right-handed and the map's
    untilted pose at handle angle 0 is the pose itself."""
    return PressFrame(
        origin=matrix[:3, 3].copy(),
        t1=matrix[:3, 1].copy(),
        t2=matrix[:3, 0].copy(),
        n0=-matrix[:3, 2].copy(),
    )


def axis_lifts(
    ctx: SolverContext, coil: Coil, matrices: npt.NDArray[np.float64], clearance_mm: float
) -> npt.NDArray[np.float64]:
    """How far each pose's coil must move out along its own axis for its casing samples to clear
    the scalp by ``clearance_mm``, negative where it could move in; ``-inf`` where nothing on
    the scalp lies under any sample."""
    clusters = contact_clusters(coil)
    seats = []
    for m in matrices:
        cmap = axis_map(ctx, _axis_frame(m), clusters, clearance_mm)
        _, seat, flags = contact_frames(cmap, clusters, cp.zeros((1, 5)))
        seats.append(cp.where(flags != 0, cp.nan, seat.astype(cp.float64)))
    lift = cp.asnumpy(cp.concatenate(seats))
    if np.isnan(lift).any():
        raise AssertionError("a pose's contact map does not cover its own casing")
    return lift


def pose_clearances(
    ctx: SolverContext, coil: Coil, matrices: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Each pose's signed casing-to-scalp clearance in mm.

    Positive: the exact least distance between the casing triangles and the scalp triangles,
    ``inf`` past :data:`MAX_REACH_MM`. Negative: scalp lies above the casing along the coil's own
    axis, and the value is how far the coil must back out along it to clear. That is a casing in
    the head, or a pose whose z axis points out of the head, which reads as the head's depth."""
    matrices = np.asarray(matrices, dtype=np.float64).reshape(-1, 4, 4)
    out = -axis_lifts(ctx, coil, matrices, 0.0)
    clear = np.flatnonzero(out >= 0.0)
    if clear.size:
        # The casing samples are within the axial gap of the scalp, so the exact distance is too.
        reach = float(min(np.max(out[clear]) + 1.0, MAX_REACH_MM))
        con = casing_contacts(ctx, casing_triangles(coil), cp.asarray(matrices[clear]), reach)
        out[clear] = cp.asnumpy(con[..., 0].min(axis=1)).astype(np.float64)
    return out


def seat_poses(
    ctx: SolverContext, coil: Coil, poses: Sequence[CoilPose], clearance_mm: float
) -> list[CoilPose]:
    """Each pose moved along its own axis until its casing rests ``clearance_mm`` from the scalp,
    certified against the exact casing triangles."""
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError(f"clearance_mm must be non-negative and finite, got {clearance_mm!r}.")
    matrices = np.stack([p.matrix for p in poses])
    lift = axis_lifts(ctx, coil, matrices, clearance_mm)
    if not np.isfinite(lift).all():
        i = int(np.flatnonzero(~np.isfinite(lift))[0])
        raise ValueError(
            f"Pose {i} cannot be seated: no scalp lies under its coil along its own axis."
        )
    moved = matrices.copy()
    moved[:, :3, 3] -= lift[:, None] * matrices[:, :3, 2]
    certified, clear = certify_frames(
        ctx, casing_triangles(coil), clearance_mm, cp.asarray(moved)
    )
    certified = cp.asnumpy(certified)
    return [
        CoilPose._placed(certified[i], float(clear[i]), certified=(coil, ctx))
        for i in range(len(poses))
    ]


def warn_if_intersecting(ctx: SolverContext, coil: Coil, poses: Sequence[CoilPose]) -> None:
    """Warn once if any pose not placed for this coil puts its casing on or in the scalp."""
    unchecked = [i for i, p in enumerate(poses) if not p._placed_for(coil, ctx)]
    # A mesh without a scalp has nothing for a coil to enter.
    if not unchecked or ctx.skin_verts.shape[0] == 0:
        return
    clear = pose_clearances(ctx, coil, np.stack([poses[i].matrix for i in unchecked]))
    bad = np.flatnonzero(clear < TOUCH_MM)
    if bad.size == 0:
        return
    worst = int(bad[np.argmin(clear[bad])])
    depth = float(clear[worst])
    how = (
        f"has scalp {-depth:.2f} mm above its casing along its own axis: it enters the head, "
        "or its z axis points out of the head instead of into it"
        if depth < 0.0
        else f"touches the scalp ({depth:.3f} mm)"
    )
    warnings.warn(
        f"{bad.size} of {len(poses)} coil poses put the {coil.name or 'coil'} casing on or in "
        f"the scalp; pose {unchecked[worst]} {how}. The field is computed for the pose as "
        "given. Subject.seat moves a pose out along its own axis to a clearance, and "
        "Subject.clearance measures one.",
        CoilIntersectsHeadWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
