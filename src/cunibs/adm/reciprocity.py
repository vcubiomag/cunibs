"""Adjoint (reciprocity) solves: a target's E-field as a sum over a coil's dipoles.

For a target functional ``J = Σ_e α_e ê·E_e`` (a volume-weighted ROI average of the E-field
component along ``ê``), the adjoint potential ``λ`` solving ``K λ = c`` (with ``K`` the forward
stiffness and ``c[n] = Σ_e α_e (ê·∇λ_i)``) gives ``J = Σ_e w_e · dadt_elm_e``, where
``w_e = vol_e·σ_e·(G_e λ)`` and ``w_{e∈ROI} -= α_e ê``. Since ``dadt_elm_e`` is the mean of its four
nodal ``dA/dt`` values, this collapses exactly to a nodal weighting ``J = Σ_n W_n · dadt_node_n``
with ``W_n = ¼ Σ_{e∋n} w_e``. Exchanging that sum with the one over the coil's dipoles gives
``J = didt Σ_j m_j · Q(s_j)`` with ``Q(p) = (μ0/4π) Σ_n W_n × (p - r_n) / |p - r_n|³``, which a tree
code over the nodes evaluates at the dipoles of any placement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import check_didt
from cunibs.adm.target import ResolvedTarget, Target, resolve_target
from cunibs.adm.tree import SourceTree, dipole_clusters, source_tree
from cunibs.fem.solve import (
    DEFAULT_TOLERANCE,
    SolverContext,
    context_of,
    solve_reduced,
)
from cunibs.placement.pose import CoilPose
from cunibs.solver import (
    adjoint_records,
    dipole_functional,
    tree_equivalents,
    tree_record_floats,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.simulation import Subject

# The forward solve's tolerance. At 1e-5 the adjoint moves a functional by some 4e-6 of its
# maximum on a head mesh.
ADJOINT_TOLERANCE = DEFAULT_TOLERANCE

# A cell of nodes is summed through its equivalents once its radius is at most this fraction of its
# distance to the nearest dipole. A functional is then within 2e-5 of its value, and at the second
# within 1e-3 in a third of the time, for searches that only rank placements.
THETA = 0.5
THETA_RANK = 0.8

# One launch places the coil at most this many times, so that a long list neither holds a desktop's
# GPU nor needs much memory.
_FRAMES_A_PASS = 2048


@dataclass(frozen=True, eq=False)
class ReciprocityField:
    """A target's adjoint, ready to turn placements of any coil into the target's E-field.

    ``records`` holds the nodal weights ``W`` and what the tree's cells stand for them with (see
    :class:`~cunibs.adm.tree.SourceTree`).
    """

    ctx: SolverContext
    target: ResolvedTarget
    tree: SourceTree
    records: cp.ndarray

    @property
    def magnitude(self) -> bool:
        """Whether the target is the field's magnitude, which takes three directions."""
        return self.target.magnitude

    @property
    def n_directions(self) -> int:
        return int(self.target.directions.shape[0])


def _adjoint_rhs(ctx: SolverContext, target: ResolvedTarget) -> cp.ndarray:
    """The right-hand sides ``c``, ``(n_nodes, D)``, one column per direction ``ê``.

    An ROI is small beside the mesh, so its elements are summed on the host, in their own order: a
    device scatter would add a node's corners in whatever order the blocks retired.
    """
    elem = target.elem_idx
    tets, g, alpha, directions = (
        cp.asnumpy(a)
        for a in (ctx.tet_nodes[elem], ctx.g[elem], target.weights, target.directions)
    )
    nodes, corner = np.unique(tets, return_inverse=True)
    c = np.zeros((len(nodes), len(directions)))
    values = alpha[:, None, None] * (g.astype(np.float64) @ directions.T)
    np.add.at(c, corner.reshape(-1), values.reshape(-1, len(directions)))
    b = cp.zeros((ctx.n_nodes, len(directions)), dtype=cp.float32)
    b[cp.asarray(nodes)] = cp.asarray(c, dtype=cp.float32)
    return b


def build_reciprocity(
    subject: Subject | SolverContext,
    target: Target | ResolvedTarget,
    *,
    tolerance: float = ADJOINT_TOLERANCE,
) -> ReciprocityField:
    """Solve the target's adjoint, one potential per direction, and keep it for any coil and
    placement. ``tolerance`` is the solves' relative residual."""
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError(f"tolerance must be positive and finite, got {tolerance!r}.")
    ctx = context_of(subject)
    target = resolve_target(ctx, target)
    tree = source_tree(ctx)
    # The operator is the forward one, so its hierarchy is too.
    solver = ctx.solver
    rhs = cp.ascontiguousarray(_adjoint_rhs(ctx, target)[solver.idx], dtype=cp.float64)
    n_dir = int(rhs.shape[1])
    potentials = cp.zeros((ctx.n_nodes, n_dir), dtype=cp.float64)
    potentials[solver.idx], _ = solve_reduced(solver, rhs, tolerance=tolerance)
    stream = cp.cuda.get_current_stream().ptr
    records = cp.empty((tree.n_records, tree_record_floats(n_dir)), dtype=cp.float32)
    adjoint_records(
        potentials,
        ctx.tet_nodes,
        ctx.g,
        ctx.neg_vc,
        cp.ascontiguousarray(target.elem_idx, dtype=cp.int32),
        cp.ascontiguousarray(target.weights, dtype=cp.float32),
        cp.ascontiguousarray(target.directions, dtype=cp.float32),
        ctx.node2corner_ptr,
        ctx.node2corner_idx,
        tree.order,
        tree.src,
        records,
        stream,
    )
    for cells in tree.levels:
        tree_equivalents(cells, tree.box, tree.link, records, n_dir, stream)
    return ReciprocityField(ctx=ctx, target=target, tree=tree, records=records)


def functional(
    recip: ReciprocityField, coil: Coil, frames: cp.ndarray, didt: float, theta: float = THETA
) -> cp.ndarray:
    """:func:`evaluate_frames` on the device, for affines already there, the tree opened at
    ``theta``."""
    tree, dipoles = recip.tree, dipole_clusters(coil)
    rows = cp.array(frames[:, :3], dtype=cp.float64)
    rows[:, :, 3] -= cp.asarray(tree.center_mm)
    rows = cp.ascontiguousarray(rows, dtype=cp.float32)
    n, n_clusters = int(rows.shape[0]), int(dipoles.spheres.shape[0])
    e = cp.empty((n, recip.n_directions), dtype=cp.float64)
    for i in range(0, n, _FRAMES_A_PASS):
        part = rows[i : i + _FRAMES_A_PASS]
        out = cp.empty((int(part.shape[0]), n_clusters, recip.n_directions), dtype=cp.float32)
        dipole_functional(
            tree.box,
            tree.link,
            recip.records,
            theta,
            dipoles.pos,
            dipoles.mom,
            dipoles.ptr,
            dipoles.spheres,
            part,
            out,
            cp.cuda.get_current_stream().ptr,
        )
        e[i : i + _FRAMES_A_PASS] = didt * out.sum(axis=1, dtype=cp.float64)
    return e


def evaluate_frames(
    recip: ReciprocityField,
    coil: Coil,
    transforms: npt.ArrayLike,
    didt: float = 1e6,
) -> npt.NDArray[np.float64]:
    """The target's E-vector ``(P, D)`` for coil-to-head affines ``(P, 4, 4)``, one per placement,
    each a rotation and a translation in **mm**: :func:`evaluate` on the raw matrices."""
    check_didt(didt)
    frames = cp.asarray(transforms, dtype=cp.float64).reshape(-1, 4, 4)
    return cp.asnumpy(functional(recip, coil, frames, didt))


def evaluate(
    recip: ReciprocityField,
    coil: Coil,
    poses: CoilPose | Sequence[CoilPose],
    didt: float = 1e6,
) -> npt.NDArray[np.float64]:
    """The target's E-vector for each pose, one component per adjoint direction, with no FEM solve.

    Returns ``(P, D)``, or ``(D,)`` for a single pose: for magnitude targets ``D=3``
    (orthonormal basis, ``|E| = ‖row‖``); for a directional target ``D=1``.

    ``didt`` is the coil current's rate of change in A/s; the field is linear in it.
    """
    single = isinstance(poses, CoilPose)
    poses = [poses] if single else list(poses)
    for pose in poses:
        if not isinstance(pose, CoilPose):
            raise TypeError(f"expected CoilPose items, got {type(pose).__name__}.")
    frames = np.array([p.matrix for p in poses], dtype=np.float64).reshape(-1, 4, 4)
    e = evaluate_frames(recip, coil, frames, didt)
    return e[0] if single else e
