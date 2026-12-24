"""Place the coil and compute its magnetic-dipole dA/dt field."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs.solver import dadt_block, nearest_triangle

if TYPE_CHECKING:
    from cunibs.fem.context import SolverContext

# The sine of the angle a handle has to make with the scalp normal. Nearer it, the handle's
# direction across the normal is the rounding of the scalp point it is measured from.
_MIN_HANDLE_SINE = 1e-4


def _points(value: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    points = np.atleast_2d(np.asarray(cp.asnumpy(value), dtype=np.float64))
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must be (P, 3), got shape {points.shape}.")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must be finite.")
    return points


def scalp_points(
    ctx: SolverContext, points_mm: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The scalp point nearest each point ``(P, 3)``, one of them included, and the outward unit
    normal there: the smoothed normal of the scalp triangle that the point is on."""
    points = _points(points_mm, "points_mm")
    if ctx.skin_verts.shape[0] == 0:
        raise ValueError("The mesh has no scalp surface to place a coil on.")
    found = cp.empty((len(points), 5), dtype=cp.float32)
    nearest_triangle(
        cp.asarray(points, dtype=cp.float32),
        ctx.skin_verts,
        found,
        cp.cuda.get_current_stream().ptr,
    )
    normals = ctx.skin_tri_normals[found[:, 1].view(cp.int32)]
    rows = cp.asnumpy(cp.concatenate([found[:, 2:], normals], axis=1)).astype(np.float64)
    at, normal = rows[:, :3], rows[:, 3:]
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    if not length.all():
        raise ValueError(
            f"The scalp near {np.array2string(at[length.argmin()], precision=2)} mm has no normal."
        )
    return at, normal / length


def unit_across(axes: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """A unit vector across each of the unit vectors ``axes`` ``(P, 3)``: its product with the
    world axis least aligned with it, which is far from zero."""
    across = np.cross(axes, np.eye(3)[np.abs(axes).argmin(axis=1)])
    return across / np.linalg.norm(across, axis=1, keepdims=True)


def compute_coil_transforms(
    ctx: SolverContext,
    centers_mm: npt.ArrayLike,
    handles_mm: npt.ArrayLike | None,
    distances_mm: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Compute batched 4x4 coil-to-head affines in millimetres, ``(P, 4, 4)``.

    ``centers_mm`` and ``handles_mm`` are ``(P, 3)`` points; ``distances_mm`` is ``(P,)`` or one
    value for all. The columns of an affine are ``[x | y | z | c]``. ``y`` follows the handle,
    ``z`` points inward along the scalp normal, ``x = y × z``, and ``c`` is offset from the scalp
    by the distance.

    ``handles_mm`` may be ``None`` for callers that only want the scalp point and normal; the
    in-plane axes are then arbitrary but orthonormal and deterministic. A handle that leaves
    ``y`` undefined raises ``ValueError``.
    """
    centers = _points(centers_mm, "centers_mm")
    dists = np.asarray(cp.asnumpy(distances_mm), dtype=np.float64)
    if dists.shape not in ((), (len(centers),)):
        raise ValueError(
            f"distances_mm must be one value or ({len(centers)},), got {dists.shape}."
        )
    if not np.isfinite(dists).all():
        raise ValueError("distances_mm must be finite.")
    at, normal = scalp_points(ctx, centers)
    z = -normal
    if handles_mm is None:
        y = unit_across(z)
    else:
        handles = _points(handles_mm, "handles_mm")
        if handles.shape != centers.shape:
            raise ValueError(
                f"handles_mm must match centers_mm's shape {centers.shape}, got {handles.shape}."
            )
        towards = handles - at
        y = towards - (towards * z).sum(axis=1, keepdims=True) * z
        across = np.linalg.norm(y, axis=1, keepdims=True)
        undefined = across <= _MIN_HANDLE_SINE * np.linalg.norm(towards, axis=1, keepdims=True)
        if undefined.any():
            i = int(undefined.argmax())
            raise ValueError(
                f"Degenerate coil placement at index {i} of {len(centers)}: handle_mm "
                f"{np.array2string(handles[i], precision=3)} mm is on the scalp normal through "
                f"center_mm's projection, {np.array2string(at[i], precision=3)} mm, which leaves "
                "the coil's rotation about that normal undefined. Move handle_mm off it."
            )
        y /= across
    transforms = np.zeros((len(centers), 4, 4))
    transforms[:, :3] = np.stack(
        [np.cross(y, z), y, z, at + dists.reshape(-1, 1) * normal], axis=2
    )
    transforms[:, 3, 3] = 1.0
    return transforms


def compute_coil_transform(
    ctx: SolverContext,
    center_mm: npt.ArrayLike,
    handle_mm: npt.ArrayLike,
    distance_mm: float,
) -> npt.NDArray[np.float64]:
    """One placement of :func:`compute_coil_transforms`, ``(4, 4)``."""
    return compute_coil_transforms(ctx, center_mm, handle_mm, distance_mm)[0]


def coil_dadt_block(
    dip_pos_m: npt.ArrayLike,
    dip_moment: npt.ArrayLike,
    transforms: npt.NDArray[np.float64] | cp.ndarray,
    didt: float,
    target_nodes_mm: cp.ndarray,
) -> cp.ndarray:
    """Compute dA/dt at each target node for ``k`` placements of one coil.

    For dipole ``m`` at ``s`` and target ``r``:
        A(r) = (μ0/4π) Σ_j m_j × (r - s_j) / |r - s_j|³
        dA/dt = didt · A(r)

    ``transforms`` is ``(k, 4, 4)``: the full affine applies to positions and only its rotation
    to moments. The kernel places the dipoles itself, in float64, and sums them in float32 about
    each placement's coil origin.

    Returns ``(n_nodes, k, 3)`` float32, interleaved so that a node's values sit together for the
    RHS gather.
    """
    tf = cp.ascontiguousarray(cp.asarray(transforms, dtype=cp.float64).reshape(-1, 4, 4))
    k = int(tf.shape[0])
    nodes = cp.ascontiguousarray(target_nodes_mm, dtype=cp.float64)
    n = int(nodes.shape[0])
    out = cp.empty((n, k, 3), dtype=cp.float32)
    dadt_block(
        cp.ascontiguousarray(cp.asarray(dip_pos_m, dtype=cp.float64)),
        cp.ascontiguousarray(cp.asarray(dip_moment, dtype=cp.float64)),
        tf,
        nodes,
        out,
        float(didt),
        cp.cuda.get_current_stream().ptr,
    )
    return out


def coil_dadt_at_nodes(
    dip_pos_m: npt.ArrayLike,
    dip_moment: npt.ArrayLike,
    transform: npt.NDArray[np.float64] | cp.ndarray,
    didt: float,
    target_nodes_mm: cp.ndarray,
) -> cp.ndarray:
    """dA/dt at each target node for one placement, ``(n_nodes, 3)``: :func:`coil_dadt_block` at
    ``k = 1``."""
    if transform.ndim == 3 and transform.shape[0] != 1:
        raise ValueError(
            f"coil_dadt_at_nodes takes one transform, got {transform.shape[0]}. "
            "Use coil_dadt_block for several."
        )
    return coil_dadt_block(dip_pos_m, dip_moment, transform, didt, target_nodes_mm)[:, 0, :]
