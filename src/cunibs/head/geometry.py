"""Derived scalp geometry: how far the cortex is, how thick the layers between are, and which
scalp points a placement search tries.

Distances are measured against the tissue surfaces CHARM writes into the mesh (tags 1001-1010),
so a depth is an intersection with the same geometry the solver discretises. It is measured from
the scalp point a coil would be placed over, along the normal it would be placed along.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import as_point
from cunibs.fem.context import context_of
from cunibs.fem.placement import compute_coil_transforms, scalp_points, unit_across
from cunibs.mesh import select_surface
from cunibs.metrics import region_tag
from cunibs.solver import ray_first_hit

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from cunibs.fem.context import SolverContext
    from cunibs.metrics import Region
    from cunibs.simulation import Subject

# A surface tag is its volume tag plus a thousand; see cunibs.mesh.SURFACE_KEY_TO_LABEL.
_SURFACE_TAG_OFFSET = 1000

# Hits closer than this are the surface the ray started on, not the one it is looking for: well over
# the rounding of a point on the scalp, and well under a tissue's thickness.
_SELF_HIT_MM = 1e-3


def _rays(ctx: SolverContext, points_mm: npt.ArrayLike) -> cp.ndarray:
    """The maps ``(P, 3, 4)`` that take the way into the head from each point's scalp projection to
    the z axis, down its inward normal."""
    frames = compute_coil_transforms(ctx, points_mm, None, 0.0)[:, :3]
    turn = frames[:, :, :3].transpose(0, 2, 1)
    maps = np.concatenate([turn, -turn @ frames[:, :, 3:]], axis=2)
    return cp.asarray(maps, dtype=cp.float32, order="C")


def _depth_to_tag(ctx: SolverContext, rays: cp.ndarray, tag: int) -> npt.NDArray[np.float64]:
    """How far along each ray surface ``tag`` is, ``NaN`` on a miss."""
    tris = ctx.nodes_mm[select_surface(ctx.surf_tris, ctx.surf_tags, tag)].astype(cp.float32)
    depth = cp.empty(rays.shape[0], dtype=cp.float32)
    ray_first_hit(rays, tris, depth, _SELF_HIT_MM, cp.cuda.get_current_stream().ptr)
    found = cp.asnumpy(depth).astype(np.float64)
    return np.where(np.isfinite(found), found, np.nan)


def project_to_scalp(
    subject: Subject | SolverContext, points_mm: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Scalp projection and *inward* unit normal for each point, ``(P, 3)`` each, in mm.

    These are the point a coil placed at ``points_mm`` would sit over and the normal it would be
    placed along.
    """
    at, normal = scalp_points(context_of(subject), points_mm)
    return at, -normal


def scalp_grid(
    subject: Subject | SolverContext,
    center_mm: npt.ArrayLike,
    radius_mm: float = 20.0,
    spacing_mm: float = 2.0,
) -> npt.NDArray[np.float64]:
    """Scalp points ``(N, 3)`` in mm about ``center_mm``, the centres of a placement search.

    They are the points of a square lattice, ``spacing_mm`` apart and within ``radius_mm``, each
    moved to the scalp point nearest it. The lattice lies in the plane that touches the scalp at
    the point nearest ``center_mm``, which is one of its points.
    """
    if not (radius_mm > 0.0 and spacing_mm > 0.0):
        raise ValueError("radius_mm and spacing_mm must be positive.")
    ctx = context_of(subject)
    center, normal = scalp_points(ctx, as_point(center_mm))
    n = int(radius_mm / spacing_mm)
    steps = spacing_mm * np.arange(-n, n + 1)
    lattice = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    lattice = lattice[np.hypot(*lattice.T) <= radius_mm]
    across = unit_across(normal)
    return scalp_points(
        ctx, center + lattice @ np.concatenate([across, np.cross(normal, across)])
    )[0]


def depth_to_surface_mm(
    subject: Subject | SolverContext, points_mm: npt.ArrayLike, region: Region = "gray_matter"
) -> npt.NDArray[np.float64]:
    """Distance in mm from each point's scalp projection, inward, to ``region``'s surface.

    With the default this is the scalp-to-cortex distance. ``NaN`` where the inward normal leaves
    the head without crossing that surface, which says "not measurable here" rather than reading
    as a deep target.
    """
    ctx = context_of(subject)
    return _depth_to_tag(ctx, _rays(ctx, points_mm), region_tag(region) + _SURFACE_TAG_OFFSET)


def tissue_depths_mm(
    subject: Subject | SolverContext, points_mm: npt.ArrayLike, regions: Sequence[Region]
) -> dict[str, npt.NDArray[np.float64]]:
    """Depth to each region's surface, from one scalp projection per point.

    Sharing the projection is what makes the depths comparable: differencing two of them gives the
    thickness of what lies between along the same ray, which is not true of depths measured from
    separately projected points.
    """
    ctx = context_of(subject)
    rays = _rays(ctx, points_mm)
    return {
        str(region): _depth_to_tag(ctx, rays, region_tag(region) + _SURFACE_TAG_OFFSET)
        for region in regions
    }


def tissue_thickness_mm(
    subject: Subject | SolverContext, points_mm: npt.ArrayLike, outer: Region, inner: Region
) -> npt.NDArray[np.float64]:
    """Thickness in mm between two tissue surfaces along the inward normal.

    ``outer`` is the surface entered first. Skull thickness is ``outer="cortical_bone"`` and
    ``inner="csf"``; the value is ``NaN`` where either surface is not crossed. Raises when the
    typical thickness comes out negative, which means ``inner`` is reached first and the two are
    swapped.
    """
    depths = tissue_depths_mm(subject, points_mm, [outer, inner])
    thickness = depths[str(inner)] - depths[str(outer)]
    measured = thickness[np.isfinite(thickness)]
    if measured.size and float(np.median(measured)) < 0.0:
        raise ValueError(
            f"{inner!r} lies outside {outer!r} along the inward normal (median thickness "
            f"{float(np.median(measured)):.2f} mm), so the surfaces are swapped. Pass the one "
            "entered first as outer."
        )
    return thickness
