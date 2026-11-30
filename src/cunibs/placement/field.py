"""The reciprocity field on graded lattices in the map frame, sampled only where a pose reads it.

Level ``l`` serves dipoles at lateral radius ``r0 (2^l - 1) <= rho < r0 (2^(l+1) - 1)`` from the
press axis, at spacing ``step0 2^l``. The field falls off away from the target roughly as the
inverse square of that radius, so its interpolation error relative to its own size stays about
constant across levels while its absolute error, which is what a pose's functional sums, falls with
it. A node is sampled the first time a pose reads its cell, through the tree code, and kept in
map-frame components so a pose needs no rotation of the field.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs.adm.qtree import _SCALE_MM
from cunibs.solver import contact_evaluate, contact_refine, field_node_floats, lattice_sample

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.qtree import TreeField
    from cunibs.coil import Coil
    from cunibs.placement.contact import ContactClusters, ContactMap

STEP0_MM = 2.0
R0_MM = 40.0
GROUP_NODES = 4

# Fault flags contact_evaluate reports, beside contact's.
UNSAMPLED = 4


@dataclass(eq=False)
class GradedField:
    """One target's field over one search's lattices."""

    tree: TreeField
    cmap: ContactMap
    r0_mm: float
    levels: cp.ndarray  # (L, 5) int64, packed FieldLevel records
    geometry: list[tuple[float, float, float, float, int, int, int, int]]
    q: cp.ndarray  # (n_nodes * D * 3,) float32
    sampled: cp.ndarray  # (n_nodes,) uint8
    need: cp.ndarray  # (n_nodes,) uint8
    n_sampled: int = 0
    rounds: int = 0
    _basis: cp.ndarray = field(init=False)
    _origin: cp.ndarray = field(init=False)
    _ints: cp.ndarray = field(init=False)
    _floats: cp.ndarray = field(init=False)
    _blocks: cp.ndarray = field(init=False)
    _n_blocks: int = field(init=False)
    _center: cp.ndarray = field(init=False)

    def __post_init__(self) -> None:
        f = self.cmap.frame
        self._basis = cp.asarray(np.ascontiguousarray(np.stack([f.t1, f.t2, f.n0], axis=1)))
        self._origin = cp.asarray(np.asarray(f.origin, dtype=np.float64))
        self._ints = cp.asarray(
            np.array(
                [[nx, ny, nz, off] for *_, nx, ny, nz, off in self.geometry], dtype=np.int64
            )
        )
        self._floats = cp.asarray(
            np.array([[x0, y0, z0, s] for x0, y0, z0, s, *_ in self.geometry], dtype=np.float64)
        )
        blocks, off = [], 0
        for *_, nx, ny, nz, _ in self.geometry:
            nb = [-(-n // GROUP_NODES) for n in (nx, ny, nz)]
            blocks.append([*nb, off])
            off += nb[0] * nb[1] * nb[2]
        self._blocks = cp.asarray(np.array(blocks, dtype=np.int64))
        self._n_blocks = off
        self._center = cp.asarray(np.asarray(self.tree.tree.center, dtype=np.float64))

    @property
    def n_directions(self) -> int:
        return self.tree.n_directions

    def sample_needed(self, dilate: int = 0) -> int:
        """Sample every corner of every cell a pose has asked for (``need`` marks a cell by its
        lowest corner), and with ``dilate`` every node within that many of one on each level, so
        that poses a little way off the asking ones read sampled cells too; returns how many.

        Each block of :data:`GROUP_NODES` nodes a side is one group of the tree's traversal, so a
        node's value depends on its block alone."""
        tf = self.tree
        tree = tf.tree
        n = lattice_sample(
            self.need,
            self.sampled,
            self._ints,
            self._floats,
            self._blocks,
            self._n_blocks,
            GROUP_NODES,
            int(dilate),
            self._origin,
            self._basis.ravel(),
            self._center,
            tree.box,
            tree.pt_lo,
            tree.pt_hi,
            tree.child_lo,
            tree.child_hi,
            tf.slot,
            float(tf.theta),
            int(tree.src.shape[0]),
            tf.order,
            tf.rec,
            self.n_directions,
            _SCALE_MM,
            self.q,
            field_node_floats(self.n_directions),
            cp.cuda.get_current_stream().ptr,
        )
        if n:
            self.n_sampled += n
            self.rounds += 1
        return n


# Per level, the least and greatest finite height within its half-width, as order-preserving int
# keys (a float's bits, its magnitude bits flipped when negative), so that integer atomics give
# the extremes whatever the order.
_level_bounds = cp.RawKernel(
    r"""
extern "C" __global__ void cunibs_level_bounds(
    const float* h, int nx, int ny, double x0, double step, const double* halves, int n_levels,
    int* keys) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)nx * ny) return;
    const float v = h[i];
    if (!isfinite(v)) return;
    const double ax = fabs(x0 + step * (double)(i / ny)), ay = fabs(x0 + step * (double)(i % ny));
    const double ring = fmax(ax, ay);
    int key = __float_as_int(v);
    if (key < 0) key ^= 0x7FFFFFFF;
    for (int l = 0; l < n_levels; ++l) {
        if (ring <= halves[l]) {
            atomicMin(keys + 2 * l, key);
            atomicMax(keys + 2 * l + 1, key);
        }
    }
}
""",
    "cunibs_level_bounds",
)


def graded_field(
    tree: TreeField,
    cmap: ContactMap,
    reach_mm: float,
    window_mm: float,
    step0_mm: float = STEP0_MM,
    r0_mm: float = R0_MM,
) -> GradedField:
    """Empty lattices covering every dipole a pose within ``window_mm`` of the press axis can put
    within ``reach_mm`` of its origin."""
    x0, _, step = cmap.geom
    nx, ny = cmap.shape
    rho_max = window_mm + reach_mm
    n_levels = max(1, math.ceil(math.log2(1.0 + rho_max / r0_mm)))
    steps = [step0_mm * 2**level for level in range(n_levels)]
    halves = [
        (r0_mm * (2 ** (level + 1) - 1) if level < n_levels - 1 else rho_max)
        + 2.0 * steps[level]
        for level in range(n_levels)
    ]
    # Each level's lowest and highest map height within its half-width (square measure).
    keys = cp.asarray(np.tile(np.array([0x7FFFFFFF, -0x80000000], dtype=np.int32), n_levels))
    _level_bounds(
        ((nx * ny + 255) // 256,),
        (256,),
        (
            cmap.height,
            np.int32(nx),
            np.int32(ny),
            np.float64(x0),
            np.float64(step),
            cp.asarray(np.asarray(halves, dtype=np.float64)),
            np.int32(n_levels),
            keys,
        ),
    )
    k = cp.asnumpy(keys).astype(np.int32)
    bounds = np.where(k < 0, k ^ 0x7FFFFFFF, k).astype(np.int32).view(np.float32)
    bounds = bounds.astype(np.float64).reshape(-1, 2)
    packed, geometry = [], []
    off = 0
    for level in range(n_levels):
        s = steps[level]
        half = halves[level]
        # A wing past the head's silhouette can hang below its lowest scalp, by up to the reach.
        z_lo = float(bounds[level, 0]) - cmap.clearance_mm - reach_mm - 2.0 * s
        # A seated origin can sit up to the reach above the scalp, when its contact is a wing at
        # the far end of the coil, and its dipoles up to the reach above that.
        z_hi = float(bounds[level, 1]) + 2.0 * reach_mm + 2.0 * s
        n_lat = math.ceil(2.0 * half / s) + 1
        n_z = math.ceil((z_hi - z_lo) / s) + 1
        lx0 = -0.5 * (n_lat - 1) * s
        geometry.append((lx0, lx0, z_lo, s, n_lat, n_lat, n_z, off))
        rec = np.zeros(5, dtype=np.int64)
        rec.view(np.float32)[:4] = [lx0, lx0, z_lo, 1.0 / s]
        rec.view(np.int32)[4:8] = [n_lat, n_lat, n_z, 0]
        rec[4] = off
        packed.append(rec)
        off += n_lat * n_lat * n_z
    nf = field_node_floats(tree.n_directions)
    # Unsampled nodes read as NaN, so an unchecked read of one cannot pass for a value.
    q = cp.full((off, nf), cp.nan, dtype=cp.float32)
    return GradedField(
        tree=tree,
        cmap=cmap,
        r0_mm=float(r0_mm),
        levels=cp.asarray(np.stack(packed)),
        geometry=geometry,
        q=q.ravel(),
        sampled=cp.zeros(off, dtype=cp.uint8),
        need=cp.zeros(off, dtype=cp.uint8),
    )


@dataclass(frozen=True, eq=False)
class CoilArrays:
    """A coil's dipoles in the coil frame as the evaluator reads them: mm and A m^2, fp32."""

    pos: cp.ndarray
    mom: cp.ndarray


_coil_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def coil_arrays(coil: Coil, merge_mm: float = 0.0) -> CoilArrays:
    """A coil's dipoles as the evaluator reads them. With ``merge_mm`` the dipoles in each cube of
    that size are merged into one, their moments summed at their moment-weighted centroid: the
    reciprocity field varies over centimetres where a coil can sit, so this ranks poses as the full
    coil does at a fraction of the reads, which is what a scan needs."""
    per_coil = _coil_cache.setdefault(coil, {})
    cached = per_coil.get(float(merge_mm))
    if cached is not None:
        return cached
    pos = np.asarray(coil.positions_m, dtype=np.float64) * 1e3
    mom = np.asarray(coil.moments, dtype=np.float64)
    if merge_mm > 0.0:
        cell = np.floor(pos / merge_mm).astype(np.int64)
        _, inv = np.unique(cell, axis=0, return_inverse=True)
        inv = inv.ravel()
        k = int(inv.max()) + 1
        w = np.linalg.norm(mom, axis=1)
        centre = np.zeros((k, 3))
        weight = np.zeros(k)
        summed = np.zeros((k, 3))
        np.add.at(centre, inv, pos * w[:, None])
        np.add.at(weight, inv, w)
        np.add.at(summed, inv, mom)
        pos = centre / np.maximum(weight, 1e-300)[:, None]
        mom = summed
    arrays = CoilArrays(
        pos=cp.asarray(pos, dtype=cp.float32),
        mom=cp.asarray(mom, dtype=cp.float32),
    )
    per_coil[float(merge_mm)] = arrays
    return arrays


def _pose_args(fld: GradedField, clusters: ContactClusters, dipoles: CoilArrays, didt: float):
    cmap = fld.cmap
    return (
        cmap.height,
        list(cmap.geom),
        list(cmap.shape),
        cmap.rmq,
        cmap.normals,
        list(cmap.normal_geom),
        list(cmap.normal_shape),
        clusters.centers,
        clusters.extents,
        clusters.ptr,
        clusters.points,
        clusters.supers,
        clusters.sup_extents,
        clusters.sup_ptr,
        clusters.sup_rep,
        dipoles.pos,
        dipoles.mom,
        fld.levels,
        fld.r0_mm,
        fld.q,
        fld.sampled,
        fld.need,
        fld.n_directions,
        float(didt),
    )


def mark_poses(
    fld: GradedField, clusters: ContactClusters, dipoles: CoilArrays, params: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """Mark every node poses ``(P, 5)`` read; returns their fault flags and their seats."""
    params = cp.ascontiguousarray(cp.asarray(params, dtype=cp.float64).reshape(-1, 5))
    n = int(params.shape[0])
    seat = cp.empty(n, dtype=cp.float32)
    flags = cp.empty(n, dtype=cp.int32)
    contact_evaluate(
        params,
        *_pose_args(fld, clusters, dipoles, 1.0),
        True,
        None,
        cp.empty((n, fld.n_directions)),
        seat,
        flags,
        cp.cuda.get_current_stream().ptr,
    )
    return flags, seat


def evaluate_poses(
    fld: GradedField,
    clusters: ContactClusters,
    dipoles: CoilArrays,
    params: cp.ndarray,
    didt: float,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """The functional ``(P, D)``, seats and flags of poses ``(P, 5)``. Marks first and samples what
    they need, so the evaluation itself never faults."""
    params = cp.ascontiguousarray(cp.asarray(params, dtype=cp.float64).reshape(-1, 5))
    n = int(params.shape[0])
    d = fld.n_directions
    _, seat_in = mark_poses(fld, clusters, dipoles, params)
    fld.sample_needed()
    out = cp.empty((n, d), dtype=cp.float64)
    seat = cp.empty(n, dtype=cp.float32)
    flags = cp.empty(n, dtype=cp.int32)
    # The marking pass seated the same poses, so this one reads only the field.
    contact_evaluate(
        params,
        *_pose_args(fld, clusters, dipoles, didt),
        False,
        seat_in,
        out,
        seat,
        flags,
        cp.cuda.get_current_stream().ptr,
    )
    return out, seat, flags


def evaluate_poses_unchecked(
    fld: GradedField,
    clusters: ContactClusters,
    dipoles: CoilArrays,
    params: cp.ndarray,
    didt: float,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """:func:`evaluate_poses` without marking: a pose that reads an unsampled node returns NaN."""
    params = cp.ascontiguousarray(cp.asarray(params, dtype=cp.float64).reshape(-1, 5))
    n = int(params.shape[0])
    out = cp.empty((n, fld.n_directions), dtype=cp.float64)
    seat = cp.empty(n, dtype=cp.float32)
    flags = cp.empty(n, dtype=cp.int32)
    contact_evaluate(
        params,
        *_pose_args(fld, clusters, dipoles, didt),
        False,
        None,
        out,
        seat,
        flags,
        cp.cuda.get_current_stream().ptr,
    )
    return out, seat, flags


def refine_poses(
    fld: GradedField,
    clusters: ContactClusters,
    dipoles: CoilArrays,
    state: dict[str, cp.ndarray],
    step0: npt.ArrayLike,
    fit: npt.ArrayLike,
    didt: float,
    magnitude: bool,
    cap_rad: float,
    window_mm: float,
    hotspot: npt.ArrayLike,
    tol: float,
    gain: float,
    max_iter: int,
    n_iter: int,
) -> cp.ndarray:
    """Run ``n_iter`` trust-region iterations on ``state`` (``x``, ``fx``, ``step``, ``model``,
    ``iters``, ``done``, ``flags``) in place, each pose's ``hotspot`` kept within ``window_mm`` of
    the press axis; returns each start's flags."""
    n = int(state["x"].shape[0])
    cand = cp.empty((n, 32, 5), dtype=cp.float64)
    score = cp.empty((n, 32), dtype=cp.float64)
    if "contact" not in state:
        state["contact"] = cp.full(n, -1, dtype=cp.int32)
    cand_contact = cp.empty((n, 32), dtype=cp.int32)
    contact_refine(
        state["x"],
        state["fx"],
        state["step"],
        state["model"],
        state["iters"],
        state["done"],
        state["flags"],
        cand,
        score,
        state["contact"],
        cand_contact,
        cp.asarray(step0, dtype=cp.float64),
        cp.asarray(fit, dtype=cp.float64),
        *_pose_args(fld, clusters, dipoles, didt),
        bool(magnitude),
        float(cap_rad),
        (float(window_mm), float(np.asarray(hotspot)[0]), float(np.asarray(hotspot)[1])),
        float(tol),
        float(gain),
        int(n_iter),
        int(max_iter),
        cp.cuda.get_current_stream().ptr,
    )
    return state["flags"]
