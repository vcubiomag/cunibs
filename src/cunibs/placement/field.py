"""The reciprocity field on graded lattices in the map frame, sampled only where a pose reads it.

Level ``l`` serves dipoles at lateral radius ``r0 (2^l - 1) <= rho < r0 (2^(l+1) - 1)`` from the
press axis, at spacing ``step0 2^l``. The field falls off away from the target roughly as the
inverse square of that radius, so its interpolation error relative to its own size stays about
constant across levels while its absolute error, which is what a pose's functional sums, falls with
it. A node is sampled the first time a pose reads near it, through the tree code, and kept in
map-frame components so a pose needs no rotation of the field. Outside the head the field is
analytic, so the tree is sampled coarsely and a tensor cubic refines each lattice to half its
spacing, which poses then read linearly. The coil is read as its equivalent dipoles
(:mod:`cunibs.placement.equivalent`).
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs.adm.qtree import _SCALE_MM
from cunibs.placement.contact import seat_arrays
from cunibs.placement.equivalent import equivalent_dipoles
from cunibs.solver import (
    CONTACT_HINTS,
    contact_evaluate,
    contact_evolve,
    field_node_floats,
    lattice_sample,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.qtree import TreeField
    from cunibs.coil import Coil
    from cunibs.placement.contact import ContactClusters, ContactMap

STEP0_MM = 4.0
R0_MM = 40.0
# A block of this many nodes a side is sampled whole: 64 points, what one warp of the tree code
# sums at once.
GROUP_NODES = 4
# The tree's opening angle for the lattices; its error there is well under the interpolation's.
THETA = 0.8

# Nodes past a marked cell's own that its cubic and its neighbours' read.
_DILATE = 2

# Fault flags contact_evaluate reports, beside contact's.
UNSAMPLED = 4


@dataclass(eq=False)
class GradedField:
    """One target's field over one search's lattices."""

    tree: TreeField
    cmap: ContactMap
    r0_mm: float
    levels: cp.ndarray  # (L, 6) int64, packed FieldLevel records
    geometry: list[tuple[float, float, float, float, int, int, int, int]]
    q: cp.ndarray  # (n_nodes * nf,) float32, nf = D * 3 padded to whole float4s
    sampled: cp.ndarray  # (n_nodes,) uint8
    need: cp.ndarray  # (n_nodes,) uint8
    # The lattices' refinements, half their spacing, from fine_off[l]: what a pose reads.
    fine: cp.ndarray  # (n_fine * nf,) float32
    fine_off: cp.ndarray  # (L,) int64
    n_sampled: int = 0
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

    def sample_needed(self) -> int:
        """Sample the blocks holding a node the marked cells (``need``, each at its lowest corner)
        and their neighbours read through their cubics, and refine every cell that is then
        complete; returns how many nodes were sampled.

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
            _DILATE,
            self._origin,
            self._basis.ravel(),
            self._center,
            tree.box,
            tree.pt_lo,
            tree.pt_hi,
            tree.child_lo,
            tree.child_hi,
            tf.slot,
            THETA,
            int(tree.src.shape[0]),
            tf.order,
            tf.rec,
            self.n_directions,
            _SCALE_MM,
            self.q,
            field_node_floats(self.n_directions),
            self.fine_off,
            self.fine,
            cp.cuda.get_current_stream().ptr,
        )
        if n:
            self.n_sampled += n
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
        + 3.0 * steps[level]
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
    packed, geometry, fine_off = [], [], []
    off = fine = 0
    for level in range(n_levels):
        s = steps[level]
        half = halves[level]
        # A wing past the head's silhouette can hang below its lowest scalp, by up to the reach.
        z_lo = float(bounds[level, 0]) - cmap.clearance_mm - reach_mm - 3.0 * s
        # A seated origin can sit up to the reach above the scalp, when its contact is a wing at
        # the far end of the coil, and its dipoles up to the reach above that.
        z_hi = float(bounds[level, 1]) + 2.0 * reach_mm + 3.0 * s
        n_lat = math.ceil(2.0 * half / s) + 1
        n_z = math.ceil((z_hi - z_lo) / s) + 1
        lx0 = -0.5 * (n_lat - 1) * s
        geometry.append((lx0, lx0, z_lo, s, n_lat, n_lat, n_z, off))
        rec = np.zeros(6, dtype=np.int64)
        rec.view(np.float32)[:4] = [lx0, lx0, z_lo, 1.0 / s]
        rec.view(np.int32)[4:8] = [n_lat, n_lat, n_z, 0]
        rec[4], rec[5] = off, fine
        packed.append(rec)
        fine_off.append(fine)
        off += n_lat * n_lat * n_z
        fine += (2 * n_lat - 1) ** 2 * (2 * n_z - 1)
    nf = field_node_floats(tree.n_directions)
    q = cp.empty(off * nf, dtype=cp.float32)
    return GradedField(
        tree=tree,
        cmap=cmap,
        r0_mm=float(r0_mm),
        levels=cp.asarray(np.stack(packed)),
        geometry=geometry,
        q=q,
        sampled=cp.zeros(off, dtype=cp.uint8),
        need=cp.zeros(off, dtype=cp.uint8),
        # Unsampled nodes read as NaN, so a read of one cannot pass for a value.
        fine=cp.full(fine * nf, cp.nan, dtype=cp.float32),
        fine_off=cp.asarray(np.array(fine_off, dtype=np.int64)),
    )


@dataclass(frozen=True, eq=False)
class CoilArrays:
    """Dipoles in the coil frame as the evaluator reads them: mm and A m^2, fp32."""

    pos: cp.ndarray
    mom: cp.ndarray
    # The largest distance of a dipole from the coil's origin.
    reach_mm: float


_coil_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def coil_arrays(coil: Coil) -> CoilArrays:
    """A coil's equivalent dipoles as the evaluator reads them, cached for as long as the coil
    lives."""
    cached = _coil_cache.get(coil)
    if cached is not None:
        return cached
    pos, mom = equivalent_dipoles(coil)
    arrays = CoilArrays(
        pos=cp.asarray(pos, dtype=cp.float32),
        mom=cp.asarray(mom, dtype=cp.float32),
        reach_mm=float(np.linalg.norm(pos, axis=1).max()),
    )
    _coil_cache[coil] = arrays
    return arrays


def _pose_args(fld: GradedField, clusters: ContactClusters, dipoles: CoilArrays, didt: float):
    return (
        *seat_arrays(fld.cmap, clusters),
        dipoles.pos,
        dipoles.mom,
        fld.levels,
        fld.r0_mm,
        fld.fine,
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


# A run's state in the solver's order.
_STATE = (
    "mean",
    "sigma",
    "cov",
    "factor",
    "width",
    "path_c",
    "path_s",
    "best_x",
    "best_f",
    "gen",
    "done",
    "flags",
    "contact",
    "cand",
    "score",
    "cand_contact",
)


def evolve_state(
    means: npt.ArrayLike, sigma_mm: float, population: int
) -> dict[str, cp.ndarray]:
    """The state of one CMA-ES run per row of ``means`` ``(R, 5)``, each an isotropic distribution
    of standard deviation ``sigma_mm`` in search coordinates, waiting for its first generation's
    nodes."""
    mean = cp.array(means, dtype=cp.float32, order="C").reshape(-1, 5)
    n = int(mean.shape[0])
    eye = cp.ascontiguousarray(cp.broadcast_to(cp.eye(5, dtype=cp.float32), (n, 5, 5)))
    return {
        "mean": mean,
        "sigma": cp.full(n, float(sigma_mm), dtype=cp.float32),
        "cov": eye.copy(),
        "factor": eye,
        "width": cp.full(n, float(sigma_mm), dtype=cp.float32),
        "path_c": cp.zeros((n, 5), dtype=cp.float32),
        "path_s": cp.zeros((n, 5), dtype=cp.float32),
        "best_x": mean.copy(),
        "best_f": cp.full(n, -cp.inf),
        "gen": cp.zeros(n, dtype=cp.int32),
        "done": cp.zeros(n, dtype=cp.int32),
        "flags": cp.full(n, UNSAMPLED, dtype=cp.int32),
        "contact": cp.full((n, CONTACT_HINTS), -1, dtype=cp.int32),
        "cand": cp.empty((n, population, 5), dtype=cp.float32),
        "score": cp.empty((n, population)),
        "cand_contact": cp.empty((n, population), dtype=cp.int32),
    }


def evolve_poses(
    fld: GradedField,
    clusters: ContactClusters,
    dipoles: CoilArrays,
    state: dict[str, cp.ndarray],
    didt: float,
    magnitude: bool,
    lever_mm: float,
    cap_rad: float,
    window_mm: float,
    hotspot: npt.ArrayLike,
    sigma_stop_mm: float,
    max_gen: int,
    seed: int,
    search: int,
    n_gen: int,
    mark: bool = False,
) -> None:
    """Run ``n_gen`` CMA-ES generations on ``state`` (see :func:`evolve_state`) in place. A run
    whose generation reads an unsampled node sets its flag to :data:`UNSAMPLED` and waits; with
    ``mark`` the waiting runs mark what they read instead, for :meth:`GradedField.sample_needed`."""
    contact_evolve(
        *(state[k] for k in _STATE),
        *_pose_args(fld, clusters, dipoles, didt),
        bool(magnitude),
        float(lever_mm),
        float(cap_rad),
        (float(window_mm), float(np.asarray(hotspot)[0]), float(np.asarray(hotspot)[1])),
        float(sigma_stop_mm),
        int(max_gen),
        int(seed),
        int(search),
        int(n_gen),
        bool(mark),
        cp.cuda.get_current_stream().ptr,
    )
