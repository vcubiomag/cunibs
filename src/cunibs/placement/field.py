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
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import weak_cache
from cunibs.adm.reciprocity import THETA_RANK
from cunibs.placement.equivalent import equivalent_dipoles
from cunibs.solver import LATTICE_BLOCK, NO_SCALP, field_node_floats, lattice_sample

if TYPE_CHECKING:
    from cunibs.adm.reciprocity import ReciprocityField
    from cunibs.coil import Coil
    from cunibs.placement.contact import ContactMap

STEP0_MM = 4.0
R0_MM = 40.0


# One level as the native code reads it (FieldLevel): node (i, j, k) sits at
# (x0, y0, z0) + step (i, j, k), and its nodes, its refinement's and its blocks of LATTICE_BLOCK
# nodes a side are numbered from the three offsets. The origin is stored in fp32 so that the
# sampler and the poses place a node at the same point.
LEVEL = np.dtype(
    [
        ("x0", np.float32),
        ("y0", np.float32),
        ("z0", np.float32),
        ("inv", np.float32),
        ("nx", np.int32),
        ("ny", np.int32),
        ("nz", np.int32),
        ("step", np.float32),
        ("node_off", np.int64),
        ("fine_off", np.int64),
        ("block_off", np.int64),
    ]
)


@dataclass(eq=False)
class GradedField:
    """One target's field over one search's lattices."""

    recip: ReciprocityField
    cmap: ContactMap
    levels: cp.ndarray  # (L, 7) int64, packed LEVEL records
    n_blocks: int
    need: cp.ndarray  # (n_nodes,) uint8, the cells poses are waiting for
    # The levels' nodes and their refinements', half the spacing, which are what a pose reads. A
    # node without a value holds NaN, so a read of one cannot pass for a value.
    q: cp.ndarray
    fine: cp.ndarray

    def sample_needed(self) -> None:
        """Sample every block of nodes the marked cells (``need``, each at its lowest corner) and
        their neighbours read through their cubics, and refine every cell that is then complete.

        A block is one group of the tree's walk, so a node's value depends on its block alone."""
        f, tree = self.cmap.frame, self.recip.tree
        lattice_sample(
            tree.box,
            tree.link,
            self.recip.records,
            THETA_RANK,
            self.need,
            self.levels,
            self.n_blocks,
            np.column_stack([f.t1, f.t2, f.n0, f.origin - tree.center_mm]).ravel().tolist(),
            self.q,
            self.fine,
            self.recip.n_directions,
            cp.cuda.get_current_stream().ptr,
        )


def graded_field(
    recip: ReciprocityField, cmap: ContactMap, reach_mm: float, window_mm: float
) -> GradedField:
    """Empty lattices covering every dipole a pose within ``window_mm`` of the press axis can put
    within ``reach_mm`` of its origin."""
    rho_max = window_mm + reach_mm
    # The lowest and highest scalp the coil can be over.
    lowest = cp.where(cmap.height > NO_SCALP, cmap.height, cp.inf).min()
    low, high = cp.asnumpy(cp.stack([lowest, cmap.height.max()])).tolist()
    levels = np.zeros(max(1, math.ceil(math.log2(1.0 + rho_max / R0_MM))), dtype=LEVEL)
    nodes = fine = blocks = 0
    for level, rec in enumerate(levels):
        s = STEP0_MM * 2**level
        half = min(R0_MM * (2 ** (level + 1) - 1), rho_max) + 3.0 * s
        # A wing past the head's silhouette can hang below its lowest scalp, by up to the reach.
        z_lo = low - cmap.clearance_mm - reach_mm - 3.0 * s
        # A seated origin can sit up to the reach above the scalp, when its contact is a wing at
        # the far end of the coil, and its dipoles up to the reach above that.
        z_hi = high + 2.0 * reach_mm + 3.0 * s
        n_lat = math.ceil(2.0 * half / s) + 1
        n_z = math.ceil((z_hi - z_lo) / s) + 1
        shape = (n_lat, n_lat, n_z)
        rec["x0"] = rec["y0"] = -0.5 * (n_lat - 1) * s
        rec["z0"], rec["step"], rec["inv"] = z_lo, s, 1.0 / s
        rec["nx"], rec["ny"], rec["nz"] = shape
        rec["node_off"], rec["fine_off"], rec["block_off"] = nodes, fine, blocks
        nodes += math.prod(shape)
        fine += math.prod(2 * n - 1 for n in shape)
        blocks += math.prod(-(-n // LATTICE_BLOCK) for n in shape)
    floats = field_node_floats(recip.n_directions)
    return GradedField(
        recip=recip,
        cmap=cmap,
        levels=cp.asarray(np.frombuffer(levels, dtype=np.int64).reshape(len(levels), -1)),
        n_blocks=blocks,
        need=cp.zeros(nodes, dtype=cp.uint8),
        q=cp.full((nodes, floats), cp.nan, dtype=cp.float32),
        fine=cp.full((fine, floats), cp.nan, dtype=cp.float32),
    )


@dataclass(frozen=True, eq=False)
class CoilArrays:
    """Dipoles in the coil frame as the evaluator reads them: mm and A m^2, fp32."""

    pos: cp.ndarray
    mom: cp.ndarray
    # The largest distance of a dipole from the coil's origin.
    reach_mm: float


@weak_cache
def coil_arrays(coil: Coil) -> CoilArrays:
    """A coil's equivalent dipoles as the evaluator reads them."""
    pos, mom = equivalent_dipoles(coil)
    return CoilArrays(
        pos=cp.asarray(pos, dtype=cp.float32),
        mom=cp.asarray(mom, dtype=cp.float32),
        reach_mm=float(np.linalg.norm(pos, axis=1).max()),
    )
