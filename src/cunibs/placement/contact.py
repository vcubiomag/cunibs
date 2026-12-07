"""Coils resting on the scalp, for a search over many poses pressed along one axis.

A pose is ``(u, v, theta, a, b)``: where the coil's origin crosses the plane across the press axis,
the handle's angle, and the tilt about the coil's own x and y axes. Its height along the press axis
is not a parameter. It is the lowest at which every contact point of the coil, its sampled casing,
clears the scalp by the clearance, so every pose the search can name touches the head and none
enters it.

Along a line parallel to the press axis the coil must stay above the highest point within the
clearance of the scalp. That height depends only on where the line crosses the plane, not on the
pose, so one map of it serves the whole search. Each scalp triangle thickened by the clearance is
three spheres, three cylinders and a slab, and the map holds the highest exit of every node's line
from them, which is exact at the nodes. A pose's seat is then the largest map height less axial
offset over its contact points. The points are grouped into small clusters, each in an oriented box
bounded by a plane over the map near it, so only the clusters that could set the seat are read
point by point.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import weak_cache
from cunibs.head.geometry import _project_to_scalp
from cunibs.solver import (
    casing_clearance,
    casing_push,
    contact_map,
    contact_pose,
    contact_tiles,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext

# Contact points are grouped into cubes this size in the coil frame, and the clusters into cubes of
# SUPER_CELLS of them on a side.
CLUSTER_MM = 4.0
SUPER_CELLS = 3
# The spacing of the tiles that bound the map under a cluster's box, and under a group's.
TILE_STEP_MM = (4.0, 8.0)
# Radius of the scalp disc whose mean normal is a press axis or a local normal: about a coil's
# footprint, so the normal follows the head under the coil rather than the facet under its centre.
NORMAL_RADIUS_MM = 20.0
# Contact map lattice spacing. The thickened scalp is a union of planes, cylinders and spheres of
# radius the clearance, so bilinear interpolation between exact nodes is off by at most
# step^2 / (8 clearance) where it is curved: 8 um at 4 mm.
MAP_STEP_MM = 0.5
# Local normal lattice spacing; the normal is a 20 mm average, so it varies slowly.
NORMAL_STEP_MM = 2.0

# Flags contact_pose reports: a lookup past the map or past the normals' lattice, which are
# faults, and a pose with no scalp under its origin, which has no local normal and cannot rest.
OFF_MAP = 1
OFF_NORMALS = 2
OFF_SCALP = 8


@dataclass(frozen=True, eq=False)
class ContactClusters:
    """A coil's contact points in the coil frame (fp32 mm), grouped for bounding.

    ``boxes`` is ``(C, 12)``: each cluster's oriented box, its centre and three half-axis vectors.
    ``ptr`` is the CSR into ``points``, ``(M, 4)`` with the last column 0. Clusters are grouped
    into superclusters the same way: ``supers`` ``(S, 12)``, ``sup_ptr`` the CSR into the clusters,
    and ``sup_rep`` each supercluster's point nearest the head. ``radius_mm`` and
    ``super_radius_mm`` are the largest half diagonals of the two kinds of box, and ``reach_mm`` the
    largest distance of any point from the coil origin.
    """

    boxes: cp.ndarray
    ptr: cp.ndarray
    points: cp.ndarray
    radius_mm: float
    supers: cp.ndarray
    sup_ptr: cp.ndarray
    sup_rep: cp.ndarray
    super_radius_mm: float
    reach_mm: float

    @property
    def margin_mm(self) -> float:
        """How far past a pose's origin a map must reach for its tiles to bound every box."""
        return self.reach_mm + self.super_radius_mm + TILE_STEP_MM[1] + 4.0 * MAP_STEP_MM


def _oriented_boxes(pts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Each group's box along its points' principal axes ``(G, 12)``: centre, then the three
    half-axis vectors. Groups are runs of ``pts`` from ``starts``."""
    n = np.diff(np.append(starts, len(pts)))
    owner = np.repeat(np.arange(len(starts)), n)
    mean = np.add.reduceat(pts, starts, axis=0) / n[:, None]
    d = pts - mean[owner]
    cov = np.add.reduceat(d[:, :, None] * d[:, None, :], starts, axis=0)
    axes = np.linalg.eigh(cov)[1]
    local = np.einsum("pi,pij->pj", d, axes[owner])
    lo = np.minimum.reduceat(local, starts, axis=0)
    hi = np.maximum.reduceat(local, starts, axis=0)
    centre = mean + np.einsum("gij,gj->gi", axes, 0.5 * (lo + hi))
    # fp32 rounding of the points and the box must stay inside it.
    half = 0.5 * (hi - lo) * (1.0 + 1e-5) + 1e-3
    vectors = (axes * half[:, None, :]).transpose(0, 2, 1).reshape(-1, 9)
    return np.concatenate([centre, vectors], axis=1)


@weak_cache
def contact_clusters(coil: Coil) -> ContactClusters:
    """A coil's contact points grouped into :data:`CLUSTER_MM` cubes, and those into cubes of
    :data:`SUPER_CELLS` of them."""
    pts = coil.contact_m * 1e3
    cell = np.floor(pts / CLUSTER_MM).astype(np.int64)
    sup = np.floor_divide(cell, SUPER_CELLS)
    # Sorted by supercluster, then cluster, then descending z, the coil frame's direction to the
    # head.
    order = np.lexsort(
        (-pts[:, 2], cell[:, 2], cell[:, 1], cell[:, 0], sup[:, 2], sup[:, 1], sup[:, 0])
    )
    pts, cell, sup = pts[order], cell[order], sup[order]
    starts = np.flatnonzero(np.concatenate([[True], (cell[1:] != cell[:-1]).any(axis=1)]))
    csup = sup[starts]
    s_starts = np.flatnonzero(np.concatenate([[True], (csup[1:] != csup[:-1]).any(axis=1)]))
    boxes, supers = _oriented_boxes(pts, starts), _oriented_boxes(pts, starts[s_starts])
    # Each supercluster's head-most point is the head-most of its clusters' first points.
    head = pts[starts, 2]
    s_owner = np.repeat(np.arange(len(s_starts)), np.diff(np.append(s_starts, len(starts))))
    best = np.full(len(s_starts), -np.inf)
    np.maximum.at(best, s_owner, head)
    rep = np.empty(len(s_starts), dtype=np.int64)
    pick = head == best[s_owner]
    rep[s_owner[pick][::-1]] = starts[pick][::-1]

    def radius(rows: np.ndarray) -> float:
        return float(np.sqrt((rows[:, 3:] ** 2).sum(axis=1)).max())

    return ContactClusters(
        boxes=cp.asarray(boxes, dtype=cp.float32),
        ptr=cp.asarray(np.append(starts, len(pts)), dtype=cp.int32),
        points=cp.asarray(np.pad(pts, ((0, 0), (0, 1))), dtype=cp.float32),
        radius_mm=radius(boxes),
        supers=cp.asarray(supers, dtype=cp.float32),
        sup_ptr=cp.asarray(np.append(s_starts, len(starts)), dtype=cp.int32),
        sup_rep=cp.asarray(rep, dtype=cp.int32),
        super_radius_mm=radius(supers),
        reach_mm=float(np.linalg.norm(pts, axis=1).max()),
    )


@dataclass(frozen=True, eq=False)
class PressFrame:
    """A map frame in world mm: ``origin`` on the scalp, ``t1`` and ``t2`` across the outward
    press axis ``n0``."""

    origin: npt.NDArray[np.float64]
    t1: npt.NDArray[np.float64]
    t2: npt.NDArray[np.float64]
    n0: npt.NDArray[np.float64]

    @property
    def rows(self) -> list[float]:
        return [*self.origin, *self.t1, *self.t2, *self.n0]

    def to_map(self, points_mm: cp.ndarray) -> cp.ndarray:
        """World points ``(..., 3)`` in the map frame."""
        basis = cp.asarray(np.stack([self.t1, self.t2, self.n0], axis=1))
        return (cp.asarray(points_mm) - cp.asarray(self.origin)) @ basis


@dataclass(frozen=True, eq=False)
class _SkinGeometry:
    """The scalp triangles' centroids and area-weighted outward normals (twice the area), fp64
    world mm: fixed per subject, so every map rotates them rather than recomputing."""

    centroid: cp.ndarray
    weighted: cp.ndarray


@weak_cache
def _skin_geometry(ctx: SolverContext) -> _SkinGeometry:
    verts = ctx.skin_verts
    area2 = cp.linalg.norm(
        cp.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]), axis=1
    )
    return _SkinGeometry(
        centroid=cp.ascontiguousarray(verts.mean(axis=1)),
        weighted=cp.ascontiguousarray(ctx.skin_tri_normals * area2[:, None]),
    )


# Each scalp triangle's area-weighted normal when its closest point lies within the radius of p and
# it faces along f, else zero; the sum is the disc's mean normal. The closest point, not the
# centroid, decides, so a mesh coarser than the disc still has the triangle under p in it.
_disc_terms = cp.ElementwiseKernel(
    "raw float64 verts, raw float64 normals, float64 px, float64 py, float64 pz, "
    "float64 fx, float64 fy, float64 fz, float64 r2",
    "float64 wx, float64 wy, float64 wz",
    """
    const double* v = &verts[9 * i];
    const double* n = &normals[3 * i];
    wx = 0.0;
    wy = 0.0;
    wz = 0.0;
    if (n[0] * fx + n[1] * fy + n[2] * fz <= 0.0) return;
    const double ab[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]};
    const double ac[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
    const double ap[3] = {px - v[0], py - v[1], pz - v[2]};
    const double d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    const double d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    const double bp[3] = {px - v[3], py - v[4], pz - v[5]};
    const double d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    const double d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    const double cq[3] = {px - v[6], py - v[7], pz - v[8]};
    const double d5 = ab[0] * cq[0] + ab[1] * cq[1] + ab[2] * cq[2];
    const double d6 = ac[0] * cq[0] + ac[1] * cq[1] + ac[2] * cq[2];
    const double va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
    double s = 0.0, t = 0.0;
    if (d1 <= 0.0 && d2 <= 0.0) {
    } else if (d3 >= 0.0 && d4 <= d3) {
        s = 1.0;
    } else if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        s = d1 / (d1 - d3);
    } else if (d6 >= 0.0 && d5 <= d6) {
        t = 1.0;
    } else if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        t = d2 / (d2 - d6);
    } else if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s = 1.0 - t;
    } else {
        const double den = 1.0 / (va + vb + vc);
        s = vb * den;
        t = vc * den;
    }
    const double qx = v[0] + s * ab[0] + t * ac[0] - px;
    const double qy = v[1] + s * ab[1] + t * ac[1] - py;
    const double qz = v[2] + s * ab[2] + t * ac[2] - pz;
    if (qx * qx + qy * qy + qz * qz > r2) return;
    const double cx = ab[1] * ac[2] - ab[2] * ac[1];
    const double cy = ab[2] * ac[0] - ab[0] * ac[2];
    const double cz = ab[0] * ac[1] - ab[1] * ac[0];
    const double area2 = sqrt(cx * cx + cy * cy + cz * cz);
    wx = n[0] * area2;
    wy = n[1] * area2;
    wz = n[2] * area2;
    """,
    "cunibs_disc_terms",
)


def press_frames(ctx: SolverContext, points_mm: npt.ArrayLike) -> list[PressFrame]:
    """The map frame at the scalp point nearest each point ``(P, 3)``: its origin there, and its
    press axis the area-weighted outward normal of the scalp within :data:`NORMAL_RADIUS_MM` of
    it, over the triangles facing the same way as the triangle under it. ``t1`` is the world axis
    least aligned with that axis, made perpendicular, so a frame is a function of its point alone."""
    proj, inward = _project_to_scalp(ctx, points_mm)
    terms = cp.empty((int(ctx.skin_verts.shape[0]), 3), dtype=cp.float64)
    sums = cp.empty((len(proj), 6), dtype=cp.float64)
    sums[:, 3:] = proj
    for k in range(len(proj)):
        p, f = proj[k], -inward[k]
        _disc_terms(
            ctx.skin_verts,
            ctx.skin_tri_normals,
            p[0],
            p[1],
            p[2],
            f[0],
            f[1],
            f[2],
            NORMAL_RADIUS_MM**2,
            terms[:, 0],
            terms[:, 1],
            terms[:, 2],
        )
        sums[k, :3] = terms.sum(axis=0)
    sums = cp.asnumpy(sums)
    frames = []
    for row in sums:
        n0, origin = row[:3], row[3:]
        length = float(np.linalg.norm(n0))
        if not (math.isfinite(length) and length > 0.0):
            raise ValueError(
                f"The scalp near {np.array2string(origin, precision=2)} mm has no normal."
            )
        n0 = n0 / length
        t1 = np.cross(n0, np.eye(3)[int(np.argmin(np.abs(n0)))])
        t1 /= np.linalg.norm(t1)
        frames.append(PressFrame(origin=origin, t1=t1, t2=np.cross(n0, t1), n0=n0))
    return frames


# Each lattice node's unnormalised local normal: area-weighted outward normals of the scalp within
# radius of the node's own scalp point, over the triangles facing along the press axis.
# Triangles are binned in columns of the normal radius across the press axis, so a node reads only
# the 3 x 3 columns about its own.
_local_normals = cp.RawKernel(
    r"""
extern "C" __global__ void cunibs_local_normals(
    const float* centroid, const float* wnorm, const int* col_ptr, int ncol, float col0, float r,
    const float* at, int n, float* out) {
    // A warp per node: its lanes take the 3 x 3 columns' triangles in turn and add their sums by a
    // fixed butterfly. A thread per node walked hundreds of triangles alone, a few thousand
    // threads for the whole GPU.
    const int node = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (node >= n) return;
    const float px = at[3 * node], py = at[3 * node + 1], pz = at[3 * node + 2];
    const int ci = (int)floorf((px - col0) / r), cj = (int)floorf((py - col0) / r);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int a = max(ci - 1, 0); a <= min(ci + 1, ncol - 1); ++a) {
        const int lo = col_ptr[a * ncol + max(cj - 1, 0)];
        const int hi = col_ptr[a * ncol + min(cj + 1, ncol - 1) + 1];
        for (int t = lo + lane; t < hi; t += 32) {
            const float dx = centroid[3 * t] - px, dy = centroid[3 * t + 1] - py,
                        dz = centroid[3 * t + 2] - pz;
            if (dx * dx + dy * dy + dz * dz <= r * r) {
                sx += wnorm[3 * t];
                sy += wnorm[3 * t + 1];
                sz += wnorm[3 * t + 2];
            }
        }
    }
    for (int o = 16; o > 0; o /= 2) {
        sx += __shfl_xor_sync(0xffffffffu, sx, o);
        sy += __shfl_xor_sync(0xffffffffu, sy, o);
        sz += __shfl_xor_sync(0xffffffffu, sz, o);
    }
    if (lane == 0) {
        out[3 * node] = sx;
        out[3 * node + 1] = sy;
        out[3 * node + 2] = sz;
    }
}
""",
    "cunibs_local_normals",
)


# Each normal-lattice node (ix, iy) at its map height less the clearance, read as a pose's seat
# reads the map: bilinear, or beside a node no scalp lies under the largest of the others. Where
# none of them has scalp under it the height is NaN, which no triangle is near.
_normal_nodes = cp.ElementwiseKernel(
    "raw float32 h, float64 x0, float64 step, int32 n, float64 nx0, float64 nstep, int32 nn, "
    "float64 clearance",
    "float32 ax, float32 ay, float32 az",
    """
    const long long ix = i / nn, iy = i % nn;
    const double x = nx0 + nstep * (double)ix, y = nx0 + nstep * (double)iy;
    const double fx = (x - x0) / step, fy = (y - x0) / step;
    const long long kx = min(max((long long)floor(fx), 0LL), (long long)n - 2);
    const long long ky = min(max((long long)floor(fy), 0LL), (long long)n - 2);
    const double tx = fx - (double)kx, ty = fy - (double)ky;
    const float h00 = h[kx * n + ky], h01 = h[kx * n + ky + 1];
    const float h10 = h[(kx + 1) * n + ky], h11 = h[(kx + 1) * n + ky + 1];
    double top = fmax(fmax((double)h00, (double)h01), fmax((double)h10, (double)h11));
    if (isfinite(fmin(fmin(h00, h01), fmin(h10, h11)))) {
        const double a = h00 + ty * (double)(h01 - h00);
        const double b = h10 + ty * (double)(h11 - h10);
        top = a + tx * (b - a);
    }
    ax = (float)x;
    ay = (float)y;
    az = isfinite(top) ? (float)(top - clearance) : CUDART_NAN_F;
    """,
    "cunibs_normal_nodes",
    preamble="#include <math_constants.h>",
)


# Each scalp triangle's column of the normals' bins, or past the last for one that faces away.
_normal_cols = cp.ElementwiseKernel(
    "raw float32 centroid, raw float32 wnorm, float32 col0, float32 r, int32 ncol",
    "int32 col",
    """
    if (!(wnorm[3 * i + 2] > 0.0f)) {
        col = ncol * ncol;
    } else {
        const int a = min(max((int)floorf((centroid[3 * i] - col0) / r), 0), ncol - 1);
        const int b = min(max((int)floorf((centroid[3 * i + 1] - col0) / r), 0), ncol - 1);
        col = a * ncol + b;
    }
    """,
    "cunibs_normal_cols",
)


# Points (..., 3) into a frame given as its origin then its three axes, written in fp32: an fp64
# matrix product would run on the consumer GPUs' slow fp64 units.
_into_frame = cp.ElementwiseKernel(
    "raw float64 p, raw float64 f",
    "float32 out",
    """
    const long long r = i / 3, c = i % 3;
    const double x = p[3 * r] - f[0], y = p[3 * r + 1] - f[1], z = p[3 * r + 2] - f[2];
    out = (float)(x * f[3 + 3 * c] + y * f[4 + 3 * c] + z * f[5 + 3 * c]);
    """,
    "cunibs_into_frame",
)


@dataclass(frozen=True, eq=False)
class ContactMap:
    """The clearance height map along one press axis, and the local normals over the window."""

    frame: PressFrame
    clearance_mm: float
    geom: tuple[float, float, float]  # x0, y0, step
    shape: tuple[int, int]
    height: cp.ndarray  # (nx * ny,) float32
    # The bounds over the map's tiles, a cluster's then a group's (see the solver's SeatTiles).
    planes: cp.ndarray  # (T, 4) float32
    tops: cp.ndarray  # (T,) float32
    tile_geom: tuple[float, ...]  # x0, y0, step of each
    tile_shape: tuple[int, ...]  # nx, ny of each
    normal_geom: tuple[float, float, float]
    normal_shape: tuple[int, int]
    # (nnx * nny * 3,) float32, unnormalised; zero at a node no scalp lies under.
    normals: cp.ndarray

    def lookup(self, xy: cp.ndarray) -> cp.ndarray:
        """Bilinear map heights at map-frame points ``(N, 2)``; for tests and diagnostics."""
        x0, y0, step = self.geom
        nx, ny = self.shape
        h = self.height.reshape(nx, ny)
        f = (xy - cp.asarray([x0, y0])) / step
        i = cp.clip(cp.floor(f).astype(cp.int64), 0, cp.asarray([nx - 2, ny - 2]))
        t = f - i
        h00 = h[i[:, 0], i[:, 1]]
        h01 = h[i[:, 0], i[:, 1] + 1]
        h10 = h[i[:, 0] + 1, i[:, 1]]
        h11 = h[i[:, 0] + 1, i[:, 1] + 1]
        a = h00 + t[:, 1] * (h01 - h00)
        b = h10 + t[:, 1] * (h11 - h10)
        return a + t[:, 0] * (b - a)


def _tiles(
    height: cp.ndarray, geom: tuple[float, float, float], n: int, clusters: ContactClusters
) -> tuple[cp.ndarray, cp.ndarray, tuple[float, ...], tuple[int, ...]]:
    """The map's bounds over tiles wide enough for a cluster's box, then for a group's: whichever
    tile's centre is nearest a box's, the box and the nodes its lookups read lie in the tile."""
    x0, _, step = geom
    sizes = []
    for radius, tile_step in zip(
        (clusters.radius_mm, clusters.super_radius_mm), TILE_STEP_MM, strict=True
    ):
        half = math.ceil((radius + 0.5 * tile_step) / step) + 1
        arm = math.floor(-x0 / tile_step)
        sizes.append((2 * arm + 1, half, -arm * tile_step, tile_step))
    counts = [m * m for m, *_ in sizes]
    planes = cp.empty((sum(counts), 4), dtype=cp.float32)
    tops = cp.empty(sum(counts), dtype=cp.float32)
    at = 0
    for (m, half, t0, tile_step), count in zip(sizes, counts, strict=True):
        contact_tiles(
            height,
            list(geom),
            [n, n],
            [t0, t0, tile_step],
            [m, m],
            half,
            planes[at : at + count],
            tops[at : at + count],
            cp.cuda.get_current_stream().ptr,
        )
        at += count
    tile_geom = tuple(v for _, _, t0, st in sizes for v in (t0, t0, st))
    return planes, tops, tile_geom, tuple(m for m, *_ in sizes for _ in range(2))


def build_contact_map(
    ctx: SolverContext,
    frame: PressFrame,
    clearance_mm: float,
    half_width_mm: float,
    window_mm: float | None,
    clusters: ContactClusters,
) -> ContactMap:
    """The contact map over ``half_width_mm`` about the frame origin, with local normals over
    ``window_mm``, and its bounds for ``clusters``' boxes. With ``window_mm`` None the press axis
    is the normal everywhere, so a pose's tilt is measured from the axis itself."""
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError(f"clearance_mm must be non-negative and finite, got {clearance_mm!r}.")
    stream = cp.cuda.get_current_stream().ptr
    rows = cp.asarray(frame.rows)
    verts = cp.empty(ctx.skin_verts.shape, dtype=cp.float32)
    _into_frame(ctx.skin_verts, rows, verts)
    normals = cp.empty(ctx.skin_tri_normals.shape, dtype=cp.float32)
    _into_frame(ctx.skin_tri_normals, cp.concatenate([cp.zeros(3), rows[3:]]), normals)
    step = MAP_STEP_MM
    # An odd count puts a node on the press axis, so the lattice does not move with the width.
    n = 2 * math.ceil(half_width_mm / step) + 1
    x0 = y0 = -0.5 * (n - 1) * step
    bits = cp.empty(n * n, dtype=cp.uint32)
    height = cp.empty(n * n, dtype=cp.float32)
    contact_map(verts, normals, x0, y0, step, n, n, float(clearance_mm), bits, height, stream)
    del bits

    planes, tops, tile_geom, tile_shape = _tiles(height, (x0, y0, step), n, clusters)
    if window_mm is None:
        return ContactMap(
            frame=frame,
            clearance_mm=float(clearance_mm),
            geom=(x0, y0, step),
            shape=(n, n),
            height=height,
            planes=planes,
            tops=tops,
            tile_geom=tile_geom,
            tile_shape=tile_shape,
            normal_geom=(-1.0, -1.0, 2.0),
            normal_shape=(2, 2),
            normals=cp.tile(cp.asarray([0.0, 0.0, 1.0], dtype=cp.float32), 4),
        )
    # Local normals: each lattice node's own scalp point is the node at its map height less the
    # clearance, close enough for a 20 mm average. A node with no scalp under it, past the head's
    # outline or over a hole in the scalp surface such as an ear canal, has none and holds zero:
    # a pose centred in a cell of four such nodes cannot rest (OFF_SCALP).
    nstep = NORMAL_STEP_MM
    nn = math.ceil(2.0 * window_mm / nstep) + 1
    nx0 = -0.5 * (nn - 1) * nstep
    cmap = ContactMap(
        frame=frame,
        clearance_mm=float(clearance_mm),
        geom=(x0, y0, step),
        shape=(n, n),
        height=height,
        planes=planes,
        tops=tops,
        tile_geom=tile_geom,
        tile_shape=tile_shape,
        normal_geom=(nx0, nx0, nstep),
        normal_shape=(nn, nn),
        normals=cp.empty(0, dtype=cp.float32),
    )
    at = cp.empty((nn * nn, 3), dtype=cp.float32)
    _normal_nodes(
        height,
        float(x0),
        float(step),
        np.int32(n),
        float(nx0),
        float(nstep),
        np.int32(nn),
        float(clearance_mm),
        at[:, 0],
        at[:, 1],
        at[:, 2],
    )
    skin = _skin_geometry(ctx)
    centroid = cp.empty(skin.centroid.shape, dtype=cp.float32)
    _into_frame(skin.centroid, rows, centroid)
    wnorm = cp.empty(skin.weighted.shape, dtype=cp.float32)
    _into_frame(skin.weighted, cp.concatenate([cp.zeros(3), rows[3:]]), wnorm)
    r = NORMAL_RADIUS_MM
    col0 = nx0 - r
    ncol = math.ceil((-2.0 * nx0 + 2.0 * r) / r) + 1
    col = cp.empty(int(centroid.shape[0]), dtype=cp.int32)
    _normal_cols(centroid, wnorm, np.float32(col0), np.float32(r), np.int32(ncol), col)
    order = cp.argsort(col, kind="stable")
    col_ptr = cp.searchsorted(col[order], cp.arange(ncol * ncol + 1, dtype=cp.int32)).astype(
        cp.int32
    )
    nmap = cp.empty((nn * nn, 3), dtype=cp.float32)
    _local_normals(
        ((nn * nn * 32 + 255) // 256,),
        (256,),
        (
            cp.ascontiguousarray(centroid[order]),
            cp.ascontiguousarray(wnorm[order]),
            col_ptr,
            np.int32(ncol),
            np.float32(col0),
            np.float32(r),
            at,
            np.int32(nn * nn),
            nmap,
        ),
    )
    object.__setattr__(cmap, "normals", cp.ascontiguousarray(nmap.ravel()))
    return cmap


def seat_arrays(cmap: ContactMap, clusters: ContactClusters) -> tuple:
    """What the solver's pose kernels take of a map and a coil, in their order."""
    return (
        cmap.height,
        list(cmap.geom),
        list(cmap.shape),
        cmap.planes,
        cmap.tops,
        list(cmap.tile_geom),
        list(cmap.tile_shape),
        cmap.normals,
        list(cmap.normal_geom),
        list(cmap.normal_shape),
        clusters.boxes,
        clusters.ptr,
        clusters.points,
        clusters.supers,
        clusters.sup_ptr,
        clusters.sup_rep,
    )


def contact_frames(
    cmap: ContactMap, clusters: ContactClusters, params: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """World frames ``(P, 4, 4)``, seats ``(P,)`` and fault flags ``(P,)`` of poses ``(P, 5)``."""
    params = cp.ascontiguousarray(cp.asarray(params, dtype=cp.float64).reshape(-1, 5))
    n = int(params.shape[0])
    frames = cp.empty((n, 4, 4), dtype=cp.float64)
    seat = cp.empty(n, dtype=cp.float32)
    flags = cp.empty(n, dtype=cp.int32)
    contact_pose(
        params,
        cmap.frame.rows,
        *seat_arrays(cmap, clusters),
        frames,
        seat,
        flags,
        cp.cuda.get_current_stream().ptr,
    )
    return frames, seat, flags


# Scalp triangles are binned in cubes this size for the clearance certificate.
_BIN_MM = 4.0


@dataclass(frozen=True, eq=False)
class ScalpBins:
    """The scalp triangles in fp32 mm about ``origin``, binned by the cells their bounding boxes
    overlap: cell ``(i, j, k)`` holds ``cell_tri[cell_ptr[c]:cell_ptr[c + 1]]``, and
    ``sphere[cell_ptr[c]:cell_ptr[c + 1]]`` their bounding spheres (centroid, radius)."""

    origin: npt.NDArray[np.float64]
    size: float
    shape: tuple[int, int, int]
    tris: cp.ndarray
    # Each triangle's outward unit normal, fp32.
    normals: cp.ndarray
    cell_ptr: cp.ndarray
    cell_tri: cp.ndarray
    sphere: cp.ndarray


@weak_cache
def scalp_bins(ctx: SolverContext) -> ScalpBins:
    verts = ctx.skin_verts
    origin = cp.asnumpy(verts.reshape(-1, 3).min(0)) - _BIN_MM
    rel = verts - cp.asarray(origin)
    top = cp.asnumpy(rel.reshape(-1, 3).max(0))
    shape = tuple(int(x) for x in np.floor(top / _BIN_MM).astype(int) + 2)
    lo = cp.floor(rel.min(axis=1) / _BIN_MM).astype(cp.int64)
    hi = cp.floor(rel.max(axis=1) / _BIN_MM).astype(cp.int64)
    span = hi - lo + 1
    count = span.prod(axis=1)
    owner = cp.repeat(cp.arange(int(count.shape[0])), cp.asnumpy(count).tolist())
    start = cp.concatenate([cp.zeros(1, dtype=cp.int64), cp.cumsum(count)[:-1]])
    k = cp.arange(int(owner.shape[0])) - start[owner]
    sp = span[owner]
    cx = lo[owner, 0] + k // (sp[:, 1] * sp[:, 2])
    cy = lo[owner, 1] + (k // sp[:, 2]) % sp[:, 1]
    cz = lo[owner, 2] + k % sp[:, 2]
    cell = (cx * shape[1] + cy) * shape[2] + cz
    order = cp.argsort(cell, kind="stable")
    cell = cell[order]
    ptr = cp.searchsorted(cell, cp.arange(int(np.prod(shape)) + 1)).astype(cp.int32)
    tris = cp.ascontiguousarray(rel, dtype=cp.float32)
    centre = tris.mean(axis=1)
    radius = cp.sqrt(((tris - centre[:, None]) ** 2).sum(axis=2).max(axis=1))
    cell_tri = cp.ascontiguousarray(owner[order], dtype=cp.int32)
    return ScalpBins(
        origin=origin,
        size=_BIN_MM,
        shape=shape,
        tris=tris,
        normals=cp.ascontiguousarray(ctx.skin_tri_normals, dtype=cp.float32),
        cell_ptr=ptr,
        cell_tri=cell_tri,
        sphere=cp.ascontiguousarray(
            cp.concatenate([centre, radius[:, None]], axis=1)[cell_tri]
        ),
    )


def casing_contacts(
    ctx: SolverContext,
    casing_mm: cp.ndarray,
    frames: cp.ndarray,
    reach_mm: float,
    active: cp.ndarray | None = None,
) -> cp.ndarray:
    """For each frame ``(P, 4, 4)`` placing the casing triangles ``(T, 3, 3)`` (coil frame, fp32
    mm): each triangle's least distance in mm to the scalp, ``inf`` past ``reach_mm`` or where the
    mask ``active`` (``(T,)`` uint8) leaves it out, and the unit vector from the scalp's closest
    point to its own, or the scalp's outward normal where they touch or cross, ``(P, T, 4)``."""
    bins = scalp_bins(ctx)
    frames = cp.ascontiguousarray(frames, dtype=cp.float64).reshape(-1, 4, 4)
    out = cp.empty((int(frames.shape[0]), int(casing_mm.shape[0]), 4), dtype=cp.float32)
    casing_clearance(
        frames,
        casing_mm,
        bins.tris,
        bins.normals,
        bins.cell_ptr,
        bins.cell_tri,
        bins.sphere,
        list(bins.origin),
        float(bins.size),
        list(bins.shape),
        float(reach_mm),
        active,
        out,
        cp.cuda.get_current_stream().ptr,
    )
    return out


def _min_push(normals: np.ndarray, need: np.ndarray) -> np.ndarray:
    """The shortest translation t with ``normals @ t >= need`` (the rows unit vectors).

    Rows whose normals agree to within a hundredth are one row at the largest need, which leaves a
    handful. The minimum is then the shortest t over every active set of at most three rows, each
    solved as an equality, that satisfies every row with non-negative multipliers: three unknowns,
    so at most three rows are active at the optimum."""
    key = np.round(normals / 0.01).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    rows = np.zeros((m, 3))
    req = np.full(m, -np.inf)
    for g in range(m):
        sel = inv == g
        k = int(np.argmax(np.where(sel, need, -np.inf)))
        rows[g] = normals[k]
        req[g] = need[k]
    if not (req > 0.0).any():
        return np.zeros(3)
    idx = np.flatnonzero(req > -1.0)
    best = None
    for size in (1, 2, 3):
        combos = np.array(list(itertools.combinations(idx, size)), dtype=np.int64)
        if combos.size == 0:
            continue
        ns = rows[combos]
        gram = ns @ ns.transpose(0, 2, 1)
        ok = np.abs(np.linalg.det(gram)) >= 1e-10
        if not ok.any():
            continue
        ns, gram, b = ns[ok], gram[ok], req[combos[ok]]
        lam = np.linalg.solve(gram, b[..., None])[..., 0]
        t = (ns * lam[..., None]).sum(axis=1)
        good = (lam >= -1e-12).all(axis=1) & (t @ rows.T >= req - 1e-9).all(axis=1)
        if good.any():
            length = (t * t).sum(axis=1)
            k = int(np.argmin(np.where(good, length, np.inf)))
            best = t[k]
            break
    if best is None:
        raise RuntimeError("no translation clears the casing's contacts")
    return best


# A certified pose clears the scalp by at least the clearance less this, in mm: a micrometre,
# far below the meshes' own resolution and above the fp32 distance's rounding.
CERTIFY_TOL_MM = 1e-3
# Pairs farther apart than the clearance plus this are not measured: the certificate only asks
# whether the casing comes within the clearance, and a pose with no pair in reach clears it.
_CERT_REACH_MM = 0.05


# Casing triangles are split until no edge is longer than this for the certificate, so a triangle's
# bounding box, and with it the scalp it is tested against, stays small.
_CERT_EDGE_MM = 6.0
# Each dipole of a coil without a casing is placed as a triangle this small, so the exact clearance
# kernel measures it as a point.
_POINT_TRI_MM = 1e-3


@weak_cache
def casing_triangles(coil: Coil) -> cp.ndarray:
    """The triangles ``(T, 3, 3)`` (coil frame, fp32 mm) a coil's clearance is measured on: its
    casing split to edges of at most :data:`_CERT_EDGE_MM`, or its dipoles as points for a coil
    without one."""
    if coil.casing_m is None:
        p = coil.positions_m * 1e3
        tri = np.stack(
            [p, p + [_POINT_TRI_MM, 0.0, 0.0], p + [0.0, _POINT_TRI_MM, 0.0]], axis=1
        )
        return cp.asarray(tri, dtype=cp.float32)
    tri = coil.casing_m * 1e3
    while True:
        edge = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(axis=1)
        big = edge > _CERT_EDGE_MM
        if not big.any():
            break
        t = tri[big]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        split = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([ab, b, bc], 1),
                np.stack([ca, bc, c], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
        tri = np.concatenate([tri[~big], split])
    # In Morton order of their centroids, so that the certificate's runs of consecutive triangles
    # are compact and a run far from the scalp is dismissed at once.
    q = np.floor((tri.mean(axis=1) - tri.reshape(-1, 3).min(axis=0)) / _CERT_EDGE_MM)
    q = q.astype(np.int64)
    code = np.zeros(len(tri), dtype=np.int64)
    for b in range(16):
        for d in range(3):
            code |= ((q[:, d] >> b) & 1) << (3 * b + d)
    return cp.asarray(tri[np.argsort(code, kind="stable")], dtype=cp.float32)


def certify_frames(
    ctx: SolverContext, coil_casing_mm: cp.ndarray, clearance_mm: float, frames: cp.ndarray
) -> tuple[cp.ndarray, npt.NDArray[np.float64]]:
    """Each frame moved, if it must be, until its casing triangles clear the scalp by
    ``clearance_mm`` less :data:`CERTIFY_TOL_MM`; returns the frames and their exact clearances.

    A frame short of it is moved by the shortest translation that, to first order, clears every
    casing triangle within reach along its own contact direction (:func:`_min_push`, solved on the
    device). Contact on both sides of a coil that wraps the head is why a single direction is not
    enough. The map seats a pose on sampled casing points, so the move is micrometres."""
    d = float(clearance_mm)
    out = cp.ascontiguousarray(frames, dtype=cp.float64).copy()
    n = int(out.shape[0])
    stream = cp.cuda.get_current_stream().ptr
    status = cp.empty(n, dtype=cp.int32)
    moved = cp.empty(n, dtype=cp.float64)
    clear = cp.empty(n, dtype=cp.float32)
    # A translation by t moves a triangle's distance by at most |t|, so only the triangles within
    # that of the reach can be short after the push; the next pass measures only those.
    active = cp.empty(int(coil_casing_mm.shape[0]), dtype=cp.uint8)
    mask = None
    for it in range(8):
        con = casing_contacts(ctx, coil_casing_mm, out, d + 4 * _CERT_REACH_MM, mask)
        casing_push(
            con, out, d, _CERT_REACH_MM, CERTIFY_TOL_MM, status, moved, clear, active, stream
        )
        mask = active
        # The first push is all but certain, so its check waits for the pass after it.
        if it == 0:
            continue
        st = cp.asnumpy(status)
        if (st == 3).any():
            break
        if (st == 0).all():
            return out, cp.asnumpy(clear).astype(np.float64)
        for i in np.flatnonzero(st == 2):
            dist = con[i, :, 0]
            near = cp.asnumpy(con[i][dist < d + _CERT_REACH_MM]).astype(np.float64)
            push = _min_push(near[:, 1:], d + 0.5 * CERTIFY_TOL_MM - near[:, 0])
            out[i, :3, 3] += cp.asarray(push)
            # The device left this triangle set to its own pushes; widen it by this one.
            mask = cp.maximum(
                mask,
                (con[:, :, 0] < d + _CERT_REACH_MM + float(np.linalg.norm(push))).any(axis=0),
            ).astype(cp.uint8)
    raise RuntimeError("a pose could not be moved clear of the scalp")
