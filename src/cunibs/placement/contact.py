"""Coils resting on the scalp, for a search over many poses pressed along one axis.

A pose is ``(u, v, theta, a, b)``: where the coil's origin crosses the plane across the press axis,
the handle's angle, and the tilt about the coil's own x and y axes. Its height along the press axis
is not a parameter. It is the lowest at which every contact point of the coil, its casing's sampled
head side, clears the scalp by the clearance, so every pose the search can name touches the head
and none enters it.

Along a line parallel to the press axis the coil must stay above the highest point within the
clearance of the scalp. That height depends only on where the line crosses the plane, not on the
pose, so one map of it serves the whole search. Each scalp triangle thickened by the clearance is
three spheres, three cylinders and a slab, and the map holds the highest exit of every node's line
from them, which is exact at the nodes. A pose's seat is then the largest map height less axial
offset over its contact points, read from the map as a texture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
from cupy.cuda import runtime, texture

from cunibs._common import weak_cache
from cunibs._morton import bounding_box, morton_key
from cunibs.fem.placement import scalp_points, unit_across
from cunibs.solver import (
    NO_SCALP,
    ContactPoints,
    MapView,
    Scalp,
    casing_distance,
    casing_push,
    contact_map,
    contact_pose,
    disc_areas,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.fem.context import SolverContext

# Radius of the scalp disc whose mean normal is a press axis or a local normal: about a coil's
# footprint, so the normal follows the head under the coil rather than the facet under its centre.
NORMAL_RADIUS_MM = 20.0
# Contact map lattice spacing. The thickened scalp curves with a radius of at least the clearance
# along its ridges and of the head's elsewhere, and bilinear interpolation between exact nodes is
# off by at most step^2 / (8 radius): 31 um on a ridge at 4 mm, 1.5 um on the head.
MAP_STEP_MM = 1.0
# The lattice of a targeted search, finer for the reason its casing samples are (see
# :data:`cunibs.coil.FINE_CASING_SPACING_MM`).
FINE_MAP_STEP_MM = 0.5
# The side of the cells the scalp's triangles are binned in, and the longest edge a casing triangle
# keeps, so that each is tested against the few scalp triangles in the cells about it.
_CELL_MM = 4.0


def _in_order(points_m: npt.NDArray[np.float64]) -> ContactPoints:
    """Contact points as the pose kernels read them, in Morton order: the lanes of a warp then
    read the same few lines of a map, which is what bounds a search over poses."""
    pts = points_m * 1e3
    order = np.argsort(morton_key(np.floor(pts - pts.min(axis=0))), kind="stable")
    return ContactPoints(cp.asarray(np.pad(pts[order], ((0, 0), (0, 1))), dtype=cp.float32))


@weak_cache
def contact_points(coil: Coil) -> ContactPoints:
    return _in_order(coil.contact_m)


@weak_cache
def fine_contact_points(coil: Coil) -> ContactPoints:
    return _in_order(coil.fine_contact_m)


@weak_cache
def coil_reach_mm(coil: Coil) -> float:
    """The largest distance of a contact point from the coil's origin."""
    return float(np.linalg.norm(coil.contact_m, axis=1).max()) * 1e3


@weak_cache
def scalp_of(ctx: SolverContext) -> Scalp:
    """A head's scalp triangles as the contact kernels read them."""
    tris = ctx.skin_verts
    if tris.shape[0] == 0:
        raise ValueError("The mesh has no scalp surface, so a coil has no clearance from it.")
    centre = tris.mean(axis=1)
    radius = cp.sqrt(((tris - centre[:, None]) ** 2).sum(axis=2).max(axis=1))
    low, high = bounding_box(centre)
    cell = cp.floor((centre - low) / _CELL_MM).astype(cp.int32)
    shape = cp.asnumpy(cp.floor((high - low) / _CELL_MM)).astype(int) + 1
    key = (cell[:, 0] * int(shape[1]) + cell[:, 1]) * int(shape[2]) + cell[:, 2]
    order = cp.argsort(key, kind="stable")
    starts = cp.searchsorted(key[order], cp.arange(int(shape.prod()) + 1, dtype=cp.int32))
    return Scalp(
        cp.ascontiguousarray(tris[order]),
        cp.ascontiguousarray(cp.concatenate([centre, radius[:, None]], axis=1)[order]),
        starts.astype(cp.int32),
        cp.asnumpy(low).tolist(),
        _CELL_MM,
        shape.tolist(),
        float(radius.max()),
    )


@dataclass(frozen=True, eq=False)
class PressFrame:
    """A map frame in world mm: ``origin`` on the scalp, ``t1`` and ``t2`` across the outward
    press axis ``n0``."""

    origin: npt.NDArray[np.float64]
    t1: npt.NDArray[np.float64]
    t2: npt.NDArray[np.float64]
    n0: npt.NDArray[np.float64]

    def to_map(self) -> list[float]:
        """The rows of the affine that takes the head's frame to this one."""
        rows = np.stack([self.t1, self.t2, self.n0])
        return np.column_stack([rows, -rows @ self.origin]).ravel().tolist()


def press_frames(ctx: SolverContext, points_mm: npt.ArrayLike) -> list[PressFrame]:
    """The map frame at the scalp point nearest each point ``(P, 3)``: its origin there, and its
    press axis the area-weighted outward normal of the scalp within :data:`NORMAL_RADIUS_MM` of
    it, over the triangles facing the same way as the triangle under it."""
    at, normal = scalp_points(ctx, points_mm)
    areas = cp.empty((len(at), 3), dtype=cp.float32)
    disc_areas(
        cp.asarray(at, dtype=cp.float32),
        cp.asarray(normal, dtype=cp.float32),
        ctx.skin_verts,
        NORMAL_RADIUS_MM,
        areas,
        cp.cuda.get_current_stream().ptr,
    )
    n0 = cp.asnumpy(areas).astype(np.float64)
    length = np.linalg.norm(n0, axis=1, keepdims=True)
    if not length.all():
        raise ValueError(
            f"The scalp near {np.array2string(at[length.argmin()], precision=2)} mm has no normal."
        )
    n0 /= length
    t1 = unit_across(n0)
    return [PressFrame(*axes) for axes in zip(at, t1, np.cross(n0, t1), n0, strict=True)]


@dataclass(frozen=True, eq=False)
class ContactMap:
    """The clearance height map along one press axis.

    Keep a map until the device has finished with it: the texture poses read it through does not
    wait for them when it goes.
    """

    frame: PressFrame
    clearance_mm: float
    fine: bool
    # (n, pitch) float32: node (i, j) of the n by n lattice about the press axis is height[j, i],
    # NO_SCALP where no scalp lies under it.
    height: cp.ndarray
    texture: texture.TextureObject
    native: MapView

    @property
    def shape(self) -> tuple[int, int]:
        n = int(self.height.shape[0])
        return n, n

    def points(self, coil: Coil) -> ContactPoints:
        """The contact points that seat ``coil`` on the map, sampled as finely as it is."""
        return fine_contact_points(coil) if self.fine else contact_points(coil)


def build_contact_map(
    ctx: SolverContext,
    frame: PressFrame,
    clearance_mm: float,
    half_width_mm: float,
    normal_mm: float = NORMAL_RADIUS_MM,
    fine: bool = False,
) -> ContactMap:
    """The contact map over ``half_width_mm`` about the frame origin. A pose's tilt on it is
    measured from the scalp's mean normal within ``normal_mm`` of its origin, or from the press
    axis everywhere for ``normal_mm`` 0. A ``fine`` map is for a search that picks the best of its
    poses."""
    step = FINE_MAP_STEP_MM if fine else MAP_STEP_MM
    # An odd count puts a node on the press axis, so the lattice does not move with the width.
    n = 2 * math.ceil(half_width_mm / step) + 1
    # A texture over plain memory needs its rows to start on 256-byte bounds.
    height = cp.full((n, -(-n // 64) * 64), NO_SCALP, dtype=cp.float32)
    contact_map(
        scalp_of(ctx),
        frame.to_map(),
        step,
        float(clearance_mm),
        height,
        cp.cuda.get_current_stream().ptr,
    )
    texel = texture.ChannelFormatDescriptor(32, 0, 0, 0, runtime.cudaChannelFormatKindFloat)
    if fine:
        # An array keeps near nodes near in memory along whichever way a coil's points cross them,
        # and a search reads it a fifth faster. It takes 0.1 ms to make, more than a rest's few
        # reads would save.
        nodes = texture.CUDAarray(texel, height.shape[1], n)
        nodes.copy_from(height, stream=cp.cuda.get_current_stream())
        source = texture.ResourceDescriptor(runtime.cudaResourceTypeArray, cuArr=nodes)
    else:
        source = texture.ResourceDescriptor(
            runtime.cudaResourceTypePitch2D,
            arr=height,
            chDesc=texel,
            width=n,
            height=n,
            pitchInBytes=height.strides[0],
        )
    lookup = texture.TextureObject(
        source,
        texture.TextureDescriptor(
            (runtime.cudaAddressModeClamp, runtime.cudaAddressModeClamp),
            runtime.cudaFilterModeLinear,
            runtime.cudaReadModeElementType,
        ),
    )
    return ContactMap(
        frame=frame,
        clearance_mm=float(clearance_mm),
        fine=fine,
        height=height,
        texture=lookup,
        native=MapView(lookup.ptr, 1.0 / step, 0.5 * n, float(normal_mm)),
    )


def _rests(cmap: ContactMap, coil: Coil, params: npt.ArrayLike) -> npt.NDArray[np.float32]:
    poses = cp.asarray(np.ascontiguousarray(params, dtype=np.float32).reshape(-1, 5))
    out = cp.empty((int(poses.shape[0]), 3, 4), dtype=cp.float32)
    contact_pose(poses, cmap.native, cmap.points(coil), out, cp.cuda.get_current_stream().ptr)
    return cp.asnumpy(out)


def contact_seats(
    cmap: ContactMap, coil: Coil, params: npt.ArrayLike
) -> npt.NDArray[np.float32]:
    """How far above the map's origin the coil's origin rests at poses ``(P, 5)``, in mm along the
    press axis; NaN for a pose that cannot rest because no scalp lies under it."""
    return _rests(cmap, coil, params)[:, 2, 3]


def contact_frames(
    cmap: ContactMap, coil: Coil, params: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """The coil-to-head affines ``(P, 4, 4)`` in mm of poses ``(P, 5)`` at rest; NaN for a pose
    that cannot rest."""
    rests = _rests(cmap, coil, params).astype(np.float64)
    f = cmap.frame
    out = np.zeros((len(rests), 4, 4))
    out[:, :3] = np.stack([f.t1, f.t2, f.n0], axis=1) @ rests
    out[:, :3, 3] += f.origin
    out[:, 3, 3] = 1.0
    return out


# A certified pose clears the scalp by at least the clearance less this, in mm: a micrometre,
# far below the meshes' own resolution and above the fp32 distance's rounding.
CERTIFY_TOL_MM = 1e-3
# The exact distance is measured out to this far; a casing farther from the scalp reads inf.
MAX_REACH_MM = 50.0
# Pairs of triangles farther apart than the clearance plus this do not hold a pose back from the
# small move that clears it.
_CERT_REACH_MM = 0.05
# Each dipole of a coil without a casing is a triangle this small, which measures as a point.
_POINT_TRI_MM = 1e-3


@weak_cache
def casing_triangles(coil: Coil) -> cp.ndarray:
    """The triangles ``(T, 3, 3)`` (coil frame, fp32 mm) a coil's clearance is measured on: its
    casing split to edges of at most :data:`_CELL_MM`, or its dipoles as points for a coil without
    one."""
    if coil.casing_m is None:
        p = coil.positions_m * 1e3
        tri = np.stack(
            [p, p + [_POINT_TRI_MM, 0.0, 0.0], p + [0.0, _POINT_TRI_MM, 0.0]], axis=1
        )
        return cp.asarray(tri, dtype=cp.float32)
    tri = coil.casing_m * 1e3
    while True:
        edges = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        long = edges.max(axis=1) > _CELL_MM
        if not long.any():
            break
        # Halved across its longest edge, a long thin triangle is not also cut along its width.
        first = edges[long].argmax(axis=1)
        a, b, c = (tri[long, (first + i) % 3] for i in range(3))
        middle = 0.5 * (a + b)
        halves = np.stack([a, middle, c], axis=1), np.stack([middle, b, c], axis=1)
        tri = np.concatenate([tri[~long], *halves])
    # In Morton order of their centroids, so that a warp's triangles read the same scalp cells.
    q = np.floor((tri.mean(axis=1) - tri.reshape(-1, 3).min(axis=0)) / _CELL_MM)
    return cp.asarray(tri[np.argsort(morton_key(q), kind="stable")], dtype=cp.float32)


def casing_distances(
    ctx: SolverContext,
    coil: Coil,
    frames: npt.NDArray[np.float64],
    within_mm: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """The exact least distance in mm from the coil's casing to the scalp at each frame
    ``(P, 4, 4)``, triangle against triangle; ``inf`` where it is not under ``within_mm``."""
    within = np.broadcast_to(np.asarray(within_mm, dtype=np.float32), len(frames))
    least = cp.array(within)
    casing_distance(
        scalp_of(ctx),
        casing_triangles(coil),
        cp.asarray(np.ascontiguousarray(frames[:, :3], dtype=np.float32)),
        least,
        cp.cuda.get_current_stream().ptr,
    )
    found = cp.asnumpy(least)
    return np.where(found < within, found, np.inf).astype(np.float64)


def certify_frames(
    ctx: SolverContext,
    coil: Coil,
    clearance_mm: float,
    frames: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Each frame ``(P, 4, 4)`` moved, if it must be, until the coil's casing clears the scalp by
    ``clearance_mm`` less :data:`CERTIFY_TOL_MM`; returns the frames and their exact clearances.

    A frame short of it is moved by the shortest translation that, to first order, clears every
    pair of triangles near contact along its own direction. Contact on both sides of a coil that
    wraps the head is why a single direction is not enough. The map seats a pose on sampled casing
    points, so the move is micrometres."""
    d = float(clearance_mm)
    out = np.array(frames, dtype=np.float64)
    for _ in range(8):
        found = casing_push(
            scalp_of(ctx),
            casing_triangles(coil),
            cp.asarray(np.ascontiguousarray(out[:, :3], dtype=np.float32)),
            d + 0.5 * CERTIFY_TOL_MM,
            d + _CERT_REACH_MM,
            cp.cuda.get_current_stream().ptr,
        )
        clear = np.array([distance for distance, _ in found])
        short = clear < d - CERTIFY_TOL_MM
        if not short.any():
            # The map seats on sampled points over a gridded scalp, which at a sharp edge leaves
            # the casing further out than the certificate reaches.
            far = np.isinf(clear)
            if far.any():
                clear[far] = casing_distances(ctx, coil, out[far], MAX_REACH_MM)
            return out, clear
        out[short, :3, 3] += np.array([push for _, push in found])[short]
    raise RuntimeError("a pose could not be moved clear of the scalp")
