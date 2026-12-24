"""Solve the P1 FEM system for the TMS E-field on the GPU."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import numpy.typing as npt
from cupy.cuda.device import get_cusparse_handle
from cupy_backends.cuda.libs import cusparse

from cunibs._memory import Arena, build_arena
from cunibs.fem.assembly import (
    assemble_stiffness,
    build_node2corner,
    conductivity_per_tet,
    gradient_operator,
)
from cunibs.fem.placement import coil_dadt_block, compute_coil_transform
from cunibs.fem.recovery import (
    RecoveredField,
    Recovery,
    RecoveryOperator,
    apply_recovery_into,
)
from cunibs.mesh import SKIN_SURFACE_TAG, HeadMesh
from cunibs.solver import (
    BLOCK_SIZES,
    NativeVCycle,
    PcgAmgSolver,
    aggregate_rows,
    reconstruct_e_nodal_block,
    rhs_operator_apply,
    rhs_operator_fill,
    skin_normals,
    tet_lowest_node,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from cunibs.fem.sweep import SweepBasis
    from cunibs.simulation import Subject
    from cunibs.solver import AffineTerms

# Stopping criterion of the mixed PCG: ||r||_2 / ||b||_2 <= DEFAULT_TOLERANCE, on the fp64
# residual. The solve error it leaves, 2.4e-6 relative L2 in gray matter at worst over six heads,
# is ~60x below the cuNIBS-SimNIBS difference and far below discretisation error. 1e-4 is not
# safe: a cortical patch away from the hotspot can still be several percent off when the global
# residual is met.
DEFAULT_TOLERANCE = 1e-5
DEFAULT_MAX_ITERS = 2000


def _csr_f32(a: csp.csr_matrix) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """``(indptr, indices, data)`` in the int32/fp32 layout the native kernels take."""
    return (
        a.indptr.astype(cp.int32, copy=False),
        a.indices.astype(cp.int32, copy=False),
        a.data.astype(cp.float32, copy=False),
    )


def _aggregate(a: csp.csr_matrix) -> tuple[cp.ndarray, cp.ndarray, int]:
    """The l1-Jacobi scaling of ``a``, the coarse row each of its rows joins, and how many there
    are.

    The scaling is 1 / d, with d_i = sign(a_ii) * sum_j |a_ij|. The sign follows the diagonal,
    which is what keeps the smoother positive definite and so the whole V-cycle a valid PCG
    preconditioner. Including the diagonal in the sum is what bounds the smoother's spectrum: for
    SPD ``a``, ``D - A`` is weakly diagonally dominant with a non-negative diagonal, hence PSD, so
    ``rho(D^-1 A) <= 1`` on every level with no estimate needed. Both the Chebyshev interval in
    vcycle.cu and the damping below rest on that bound.
    """
    dinv = cp.empty(a.shape[0], dtype=cp.float32)
    agg = cp.empty(a.shape[0], dtype=cp.int32)
    n_coarse = aggregate_rows(*_csr_f32(a), dinv, agg, cp.cuda.get_current_stream().ptr)
    return dinv, agg, n_coarse


def _product(a: csp.csr_matrix, b: csp.csr_matrix) -> csp.csr_matrix:
    """``a b`` with sorted rows, on the current stream.

    CuPy sets the stream of its cuSPARSE handle in every call but this one, so a thread's first
    product would run on the default stream, in no order with the work before and after it.
    """
    cusparse.setStream(get_cusparse_handle(), cp.cuda.get_current_stream().ptr)
    c = a @ b
    # cuSPARSE does not promise an order within a row.
    c.sum_duplicates()
    return c


# Damping for the prolongator smoother: 4 / (3 rho) minimises the largest eigenvalue the
# smoothed basis leaves behind over [0, rho], and rho <= 1 by the bound in _aggregate.
_SA_DAMPING = 4.0 / 3.0


def _prolongator(
    a: csp.csr_matrix, dinv: cp.ndarray, agg: cp.ndarray, n_coarse: int
) -> csp.csr_matrix:
    """The piecewise-constant map from the aggregates to the rows, after one damped Jacobi pass:
    P = (I - (4/3) D^-1 A) T.

    Smoothing gives each coarse basis function support that overlaps its neighbours' and a
    smooth profile across it, so the coarse space can represent the error the smoother leaves
    behind. It costs fill, in P and again in the Galerkin product built from it.

    ``T`` reproduces the constant, the nullspace of a conductivity operator, and so does ``P``,
    since A 1 = 0. Every Galerkin operator therefore has rows that sum to zero too.
    """
    n = a.shape[0]
    row = cp.repeat(cp.arange(n, dtype=cp.int32), cp.diff(a.indptr))
    values = (a.indices == row) - cp.float32(_SA_DAMPING) * dinv[row] * a.data
    smooth = csp.csr_matrix((values, a.indices, a.indptr), shape=a.shape)
    tentative = csp.csr_matrix(
        (cp.ones(n, dtype=cp.float32), agg, cp.arange(n + 1, dtype=cp.int32)),
        shape=(n, n_coarse),
    )
    return _product(smooth, tentative)


# A level this small is the coarsest and is solved densely, which costs one product with its inverse
# (32 MB at the limit) where smoothing it costs several latency-bound launches per cycle.
_DENSE_ROWS = 4096


class AggregationLevel(NamedTuple):
    """One coarsening step of the hierarchy: its matrix, l1-Jacobi scaling, prolongator and the
    prolongator's transpose, all with sorted rows."""

    a: csp.csr_matrix
    dinv: cp.ndarray
    p: csp.csr_matrix
    r: csp.csr_matrix


def aggregation_levels(
    row_ptr: cp.ndarray,
    col_idx: cp.ndarray,
    values_f32: cp.ndarray,
    dense_rows: int = _DENSE_ROWS,
) -> tuple[list[AggregationLevel], csp.csr_matrix]:
    """Coarsen at least once, and until a level has at most ``dense_rows`` rows or can coarsen no
    further.

    Returns the levels above that one, finest first, and its matrix.
    """
    n = int(row_ptr.shape[0]) - 1
    a = csp.csr_matrix((values_f32, col_idx, row_ptr), shape=(n, n))
    levels: list[AggregationLevel] = []
    while a.shape[0] > dense_rows or not levels:
        dinv, agg, n_coarse = _aggregate(a)
        if n_coarse == a.shape[0]:
            break
        p = _prolongator(a, dinv, agg, n_coarse)
        r = p.T.tocsr()
        levels.append(AggregationLevel(a, dinv, p, r))
        a = _product(_product(r, a), p)
    return levels, a


def _coarse_inverse(a: cp.ndarray) -> cp.ndarray:
    """A symmetric ``m`` with ``a m a = a`` for a dense symmetric ``a`` whose nullspace is the
    constant.

    The diagonal of a coarse matrix spans six decades and more, so what is inverted is ``a`` over
    the square roots ``s`` of its diagonal. The nullspace of that is ``s``, and adding the projector
    onto it changes the inverse by the projector alone.
    """
    if a.shape[0] == 1:
        # What is left of a single node's matrix is rounding error about zero.
        return cp.zeros_like(a)
    s = cp.sqrt(cp.diag(a))
    over = cp.outer(1.0 / s, 1.0 / s)
    null = cp.outer(s, s) / cp.trace(a)
    return (cp.linalg.inv(a * over + null) - null) * over


def build_native_vcycle(
    row_ptr: cp.ndarray,
    col_idx: cp.ndarray,
    values_f32: cp.ndarray,
    dense_rows: int = _DENSE_ROWS,
) -> NativeVCycle:
    """Build the V-cycle preconditioner: aggregate, then upload each level's operators.

    The transfer kernels add up a row in the order it is stored, so the results are reproducible
    because the rows are sorted.

    The V-cycle copies every level into memory of its own, so no CuPy array outlives the build and
    all of it runs in an arena: a rebuild inside a caller's scratch allocator leaves nothing there.
    """

    def half(m: csp.csr_matrix) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        ptr, cols, vals = _csr_f32(m)
        return ptr, cols, vals.astype(cp.float16)

    with build_arena():
        levels, coarse = aggregation_levels(row_ptr, col_idx, values_f32, dense_rows)
        stream = cp.cuda.get_current_stream().ptr
        vc = NativeVCycle()
        for a, dinv, p, r in levels:
            vc.add_level(*_csr_f32(a), dinv, *half(p), *half(r), stream)
        ainv = _coarse_inverse(coarse.todense().astype(cp.float32))
        scale = cp.maximum(cp.abs(ainv).max(axis=1), cp.finfo(cp.float32).tiny)
        ainv = cp.ascontiguousarray((ainv / scale[:, None]).astype(cp.float16))
        vc.set_coarse(ainv, scale, stream)
    return vc


# Morton keys quantise to a 2^21 grid per axis, which is the most that fits three ways into a
# 64-bit key and is far finer than any mesh's node spacing. _spread3's masks are written for that
# width rather than derived from it, so changing this constant alone would be silently wrong.
_MORTON_BITS = 21


def _spread3(v: cp.ndarray) -> cp.ndarray:
    """Insert two zero bits between each of the low 21 bits of ``v``."""
    v = v & cp.uint64(0x1FFFFF)
    v = (v | (v << cp.uint64(32))) & cp.uint64(0x1F00000000FFFF)
    v = (v | (v << cp.uint64(16))) & cp.uint64(0x1F0000FF0000FF)
    v = (v | (v << cp.uint64(8))) & cp.uint64(0x100F00F00F00F00F)
    v = (v | (v << cp.uint64(4))) & cp.uint64(0x10C30C30C30C30C3)
    return (v | (v << cp.uint64(2))) & cp.uint64(0x1249249249249249)


def morton_key[A: (cp.ndarray, np.ndarray)](q: A) -> A:
    """The Morton keys (uint64) of lattice coordinates ``(n, 3)`` below 2^21, on the host or the
    device. Axis 0 takes the lowest bit of each triple."""
    q = q.astype(np.uint64)
    return (
        _spread3(q[:, 0])
        | (_spread3(q[:, 1]) << np.uint64(1))
        | (_spread3(q[:, 2]) << np.uint64(2))
    )


def morton_order(points_mm: cp.ndarray) -> cp.ndarray:
    """Order rows along a 3-D Morton (Z-order) curve over the points' bounding box."""
    lo = points_mm.min(axis=0)
    span = cp.maximum(points_mm.max(axis=0) - lo, 1e-12)
    q = ((points_mm - lo) / span * float((1 << _MORTON_BITS) - 1)).astype(cp.uint64)
    return cp.argsort(morton_key(q), kind="stable").astype(cp.int32)


def invert_permutation(perm: cp.ndarray) -> cp.ndarray:
    """The index that undoes ``perm``."""
    inverse = cp.empty_like(perm)
    inverse[perm] = cp.arange(int(perm.shape[0]), dtype=perm.dtype)
    return inverse


def spatial_order(
    nodes_mm: cp.ndarray, tet_nodes: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Node and tetrahedron permutations that lay a mesh out along a Morton curve.

    Returns the node permutation, its inverse (old node id to new), and the tetrahedron
    permutation.

    Nodes are ordered by position and tetrahedra by their lowest renumbered node. Gmsh order
    bears no relation to position: on a head mesh the four node indices of a tetrahedron span
    ~380k, which is what every element-centric gather pays, and ~9k once ordered.

    A mesh already in this order sorts to the identity, so reordering is idempotent.
    """
    node_perm = morton_order(nodes_mm)
    inverse = invert_permutation(node_perm)
    tets = cp.ascontiguousarray(tet_nodes, dtype=cp.int32)
    lowest = cp.empty(int(tets.shape[0]), dtype=cp.int32)
    tet_lowest_node(inverse, tets, lowest, cp.cuda.get_current_stream().ptr)
    tet_perm = cp.argsort(lowest, kind="stable").astype(cp.int32)
    return node_perm, inverse, tet_perm


class SolverConvergenceError(RuntimeError):
    """The mixed PCG missed tolerance within its iteration budget.

    ``column`` is the offending column of the block, or ``None`` for a single-RHS solve. Blocks
    are contiguous slices of the sweep, so the placement is the block's first index plus it.
    """

    def __init__(
        self,
        iterations: int,
        relative_residual: float,
        tolerance: float,
        *,
        column: int | None = None,
    ) -> None:
        where = "" if column is None else f" (column {column} of the block)"
        super().__init__(
            f"PCG did not converge{where}: {iterations} iterations, relative residual "
            f"{relative_residual:.3e} > tolerance {tolerance:.3e}. It needs more iterations, or "
            "the field is outside fp32's range"
        )
        self.iterations = iterations
        self.relative_residual = relative_residual
        self.tolerance = tolerance
        self.column = column


class ColumnTelemetry(NamedTuple):
    """How the linear solve went for one right-hand side.

    ``iterations`` is that column's own count, the iteration at which its residual first met
    tolerance and it froze, not the block's.
    """

    iterations: int
    relative_residual: float


@dataclass(eq=False)
class PotentialSolver:
    """The stiffness matrix with its preconditioner, for the nodal potentials of one mesh.

    The matrix fixes a potential up to a constant, which no field depends on, so none is imposed:
    a solve returns the potential its iteration lands on, near zero mean. ``tolerance`` and
    ``max_iters`` are the stopping rule a solve uses unless it is given its own.
    """

    precond: NativeVCycle
    pcg: PcgAmgSolver
    tolerance: float
    max_iters: int


def prepare_solver(
    a: csp.csr_matrix,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iters: int = DEFAULT_MAX_ITERS,
) -> PotentialSolver:
    """Build the preconditioned solver for the stiffness matrix ``a``."""
    with build_arena():
        csr = _csr_f32(a)
        precond = build_native_vcycle(*csr)
        pcg = PcgAmgSolver(*csr, cp.cuda.get_current_stream().ptr)
    return PotentialSolver(precond, pcg, tolerance, max_iters)


def apply_operator(
    solver: PotentialSolver,
    x: cp.ndarray,
    terms: AffineTerms | None = None,
    coef: np.ndarray | None = None,
) -> cp.ndarray:
    """``A x`` in fp32 for ``x`` ``(n_nodes, m)`` of any width, ``A`` being the solver's matrix, or
    ``terms`` at the coefficients ``coef``."""

    def apply(block: cp.ndarray) -> cp.ndarray:
        y = cp.empty_like(block)
        sigma = None if coef is None else np.tile(coef, (block.shape[1], 1))
        solver.pcg.apply(block, y, cp.cuda.get_current_stream().ptr, terms, sigma)
        return y

    return by_blocks(apply, x)


def solve_potential(
    solver: PotentialSolver,
    b: cp.ndarray,
    x0: cp.ndarray | None = None,
    *,
    tolerance: float | None = None,
    max_iters: int | None = None,
) -> tuple[cp.ndarray, list[ColumnTelemetry]]:
    """Solve for the potentials of the ``k`` right-hand sides ``b`` ``(n_nodes, k)``, k up to
    :data:`MAX_BLOCK`; returns them, ``(n_nodes, k)``, and each column's telemetry.

    A right-hand side with a potential sums to zero, as one assembled from a field does; the mean
    of any other is taken off. Each column is an independent solve that stops where it would have
    alone, and they share the reads of the matrix and the hierarchy. ``x0`` ``(n_nodes, k)`` is
    where they start, zero when not given. ``tolerance`` and ``max_iters`` default to the
    solver's.
    """
    n = solver.pcg.n
    if b.ndim != 2 or b.shape[0] != n or not 1 <= b.shape[1] <= MAX_BLOCK:
        raise ValueError(f"b must be ({n}, k), one row per mesh node, got {b.shape}.")
    tolerance = solver.tolerance if tolerance is None else tolerance
    max_iters = solver.max_iters if max_iters is None else max_iters
    k = int(b.shape[1])
    b = _pad_block(b, k)
    x = cp.empty(b.shape, dtype=cp.float64)
    _, rels, iters = solver.pcg.solve(
        solver.precond,
        b,
        x,
        tolerance,
        max_iters,
        cp.cuda.get_current_stream().ptr,
        None if x0 is None else _pad_block(x0, k),
    )
    for c in range(k):
        # Written so that a NaN residual, from a field too small or large for fp32, is a miss.
        if not rels[c] <= tolerance:
            raise SolverConvergenceError(
                iters[c], rels[c], tolerance, column=c if k > 1 else None
            )
    return cp.ascontiguousarray(x[:, :k]), [
        ColumnTelemetry(iters[c], rels[c]) for c in range(k)
    ]


MAX_BLOCK = BLOCK_SIZES[-1]


def _pad_block(B: cp.ndarray, k: int) -> cp.ndarray:
    """An (n, k) block in fp32, padded to a compiled solve width by replicating a column.

    A replicated column costs bandwidth but no extra matrix reads.
    """
    k_pad = next(s for s in BLOCK_SIZES if s >= k)
    if k_pad == k:
        return cp.ascontiguousarray(B, dtype=cp.float32)
    padded = cp.empty((int(B.shape[0]), k_pad), dtype=cp.float32)
    padded[:, :k] = B
    padded[:, k:] = B[:, k - 1 : k]
    return padded


def by_blocks(
    f: Callable[[cp.ndarray], cp.ndarray], x: cp.ndarray, width: int = MAX_BLOCK
) -> cp.ndarray:
    """``f`` of each run of up to ``width`` columns of ``x`` ``(n, m)``, as an fp32 block of a
    compiled width, with the columns it returns joined."""
    out = []
    for start in range(0, x.shape[1], width):
        columns = x[:, start : start + width]
        k = int(columns.shape[1])
        out.append(f(_pad_block(columns, k))[:, :k])
    return cp.ascontiguousarray(out[0] if len(out) == 1 else cp.concatenate(out, axis=1))


def _assemble_rhs(ctx: SolverContext, dadt_block: cp.ndarray) -> cp.ndarray:
    """``(n_nodes, k)`` float32 RHS from an interleaved ``(n_nodes, k, 3)`` nodal dA/dt."""
    n, k, _ = dadt_block.shape
    b = cp.empty((n, k), dtype=cp.float32)
    rhs_operator_apply(
        ctx.rhs_indptr, ctx.rhs_op, dadt_block, b, cp.cuda.get_current_stream().ptr
    )
    return b


def build_rhs_operator(
    a: csp.csr_matrix,
    g: cp.ndarray,
    neg_vc: cp.ndarray,
    tet_nodes: cp.ndarray,
    ptr: cp.ndarray,
    idx: cp.ndarray,
) -> cp.ndarray:
    """The forward RHS as an operator on nodal dA/dt, packed over the stiffness pattern of ``a``.

    The RHS is linear in the nodal field once dA/dt reaches an element as the mean of its nodes,
    so ``b_i = sum_j B_ij . a_j`` with ``B_ij = sum_{e owns i, j} (neg_vc_e / 4) g[e, i]``. The
    result is ``(nnz, 4)`` float32, a nonzero's three components and then its column's bits.
    ``g`` and ``neg_vc`` are float64 so that B is contracted before it is rounded.
    """
    op = cp.empty((int(a.indices.shape[0]), 4), dtype=cp.float32)
    rhs_operator_fill(
        cp.ascontiguousarray(g, dtype=cp.float64),
        cp.ascontiguousarray(neg_vc * 0.25, dtype=cp.float64),
        tet_nodes,
        ptr,
        idx,
        a.indptr,
        a.indices,
        op,
        cp.cuda.get_current_stream().ptr,
    )
    return op


@dataclass(eq=False)
class SolverContext:
    """GPU state shared by all placements for one mesh."""

    mesh: HeadMesh
    nodes_mm: cp.ndarray
    tet_nodes: cp.ndarray
    tet_tags: cp.ndarray
    n_nodes: int
    g: cp.ndarray
    vols: cp.ndarray
    # Where every metric and ROI locates an element. HeadMesh computes the same thing on the
    # host, which costs a second on a head mesh, so device consumers take it from here.
    tet_barycenters_mm: cp.ndarray
    neg_vc: cp.ndarray
    solver: PotentialSolver
    node2corner_ptr: cp.ndarray
    node2corner_idx: cp.ndarray
    # The forward RHS operator from build_rhs_operator, over the stiffness pattern's rows.
    rhs_indptr: cp.ndarray
    rhs_op: cp.ndarray
    # (n_tri, 3, 3) corner coordinates of the scalp triangles, and their outward normals.
    skin_verts: cp.ndarray
    skin_tri_normals: cp.ndarray
    # The same triangles as skin_verts, as node indices rather than gathered coordinates, and on
    # the device: mesh.skin_tris fetches to the host on first read.
    skin_tris: cp.ndarray
    # Filled on first use by ensure_recovery, never by build_context, so a run that asks for no
    # recovery pays neither the build nor the memory. Subject populates it under its own lock.
    recovery: dict[Recovery, RecoveryOperator] = field(default_factory=dict)
    # Set only by ensure_sweep_basis. While present, every placement block solve starts from its
    # Galerkin seed rather than from zero.
    sweep_basis: SweepBasis | None = None


def context_of(subject: Subject | SolverContext) -> SolverContext:
    """The solver context of ``subject``, which may also be a context already.

    Lets every public function that needs the mesh's GPU state take the :class:`Subject` a user
    holds, rather than making them reach for ``subject.context``.
    """
    return subject if isinstance(subject, SolverContext) else subject.context


def _spatially_ordered(
    mesh: HeadMesh, arena: Arena
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Reorder a mesh along a Morton curve, as device arrays the arena keeps.

    This order is the one every array in the context carries, and so the one a caller reads
    results against. Surface rows keep their file order; only the node ids they name move, so the
    surface tags do not move at all.
    """
    nodes_in = cp.asarray(mesh.nodes_mm)
    tets_in = cp.asarray(mesh.tet_nodes)
    node_perm, inverse, tet_perm = spatial_order(nodes_in, tets_in)
    tets_permuted = tets_in[tet_perm]
    tags_in = cp.asarray(mesh.tet_tags)
    surf = cp.asarray(mesh.surf_tris)
    with arena.resident():
        nodes_mm = cp.ascontiguousarray(nodes_in[node_perm])
        tet_nodes = cp.ascontiguousarray(inverse[tets_permuted])
        tet_tags = cp.ascontiguousarray(tags_in[tet_perm])
        surf_tris = cp.ascontiguousarray(inverse[surf]) if surf.shape[0] else surf
        surf_tags = cp.asarray(mesh.surf_tags)
    return nodes_mm, tet_nodes, tet_tags, surf_tris, surf_tags


def skin_triangle_normals(nodes_mm: cp.ndarray, skin_tris: cp.ndarray) -> cp.ndarray:
    """Smoothed outward normal per skin triangle, the surface a placement projects onto.

    Area-weighted face normals are spread to the triangles' nodes and gathered back twice, and the
    result is the normalised mean of each triangle's three node normals. The spread is a reduction
    over the triangles meeting at a node: it runs over a node-to-corner CSR built by a stable sort,
    in that CSR's order, so it reduces in the same order on every run.
    """
    tris = cp.ascontiguousarray(skin_tris, dtype=cp.int32)
    out = cp.empty((int(tris.shape[0]), 3), dtype=cp.float64)
    if tris.shape[0] == 0:
        return out
    ptr, idx = build_node2corner(tris, int(nodes_mm.shape[0]))
    skin_normals(
        cp.ascontiguousarray(nodes_mm, dtype=cp.float64),
        tris,
        ptr,
        idx,
        out,
        cp.cuda.get_current_stream().ptr,
    )
    return out


# Each tetrahedron's corner mean, gathered in one pass. Corners pair (0, 2) and (1, 3), the
# order cupy's mean over a corner axis sums in, so this matches HeadMesh.tet_barycenters_mm.
_barycentres = cp.ElementwiseKernel(
    "raw float64 x, raw int32 t",
    "float64 y",
    """
    const long long e = i / 3;
    const long long c = i % 3;
    const double p = x[3LL * t[4 * e] + c], q = x[3LL * t[4 * e + 1] + c];
    const double r = x[3LL * t[4 * e + 2] + c], s = x[3LL * t[4 * e + 3] + c];
    y = ((p + r) + (q + s)) / 4.0;
    """,
    "cunibs_barycentres",
)


def build_context(mesh: HeadMesh) -> SolverContext:
    """Build the GPU state shared by all placements.

    The mesh is first laid out along a Morton curve, and ``ctx.mesh`` is that reordering: it is
    what every array here, and every field a solve returns, is indexed by.

    Assemble ``g``, volumes, and stiffness in float64. Store ``g``, volumes, and
    ``-volume * conductivity`` in float32 for placement kernels.

    The context's arrays come from the caller's allocator; everything else is a temporary of the
    build's arena.
    """
    with build_arena() as arena:
        nodes_mm, tet_nodes, tet_tags, surf_tris, surf_tags = _spatially_ordered(mesh, arena)
        with arena.resident():
            skin_tris = cp.ascontiguousarray(surf_tris[surf_tags == SKIN_SURFACE_TAG])
        n_nodes = int(nodes_mm.shape[0])

        g, vols = gradient_operator(nodes_mm, tet_nodes)
        n_invalid = int(cp.count_nonzero((vols <= 0.0) | ~cp.isfinite(vols)))
        if n_invalid:
            subject = "tetrahedron has" if n_invalid == 1 else "tetrahedra have"
            raise ValueError(f"{n_invalid} {subject} zero or non-finite volume")
        cond = conductivity_per_tet(tet_tags)
        ptr, idx = (arena.keep(a) for a in build_node2corner(tet_nodes, n_nodes))
        stiffness = assemble_stiffness(
            g, vols, cond, n_nodes, tet_nodes, node2corner=(ptr, idx)
        )
        # The solver build below is the peak of the whole context, so everything it does not read
        # is finished and dropped first: the RHS operator is the last reader of the float64 g.
        rhs_op = arena.keep(
            build_rhs_operator(stiffness, g, -(vols * cond), tet_nodes, ptr, idx)
        )
        rhs_indptr = arena.keep(stiffness.indptr)
        with arena.resident():
            g32 = g.astype(cp.float32)
            vols32 = vols.astype(cp.float32)
        neg_vc = arena.keep(-(vols32 * cond.astype(cp.float32)))
        del g, vols, cond
        with arena.resident():
            solver = prepare_solver(stiffness)
        del stiffness

        with arena.resident():
            barycenters = cp.empty((int(tet_nodes.shape[0]), 3), dtype=cp.float64)
            _barycentres(nodes_mm, tet_nodes, barycenters)
            skin_verts = nodes_mm[skin_tris]
        skin_tri_normals = arena.keep(skin_triangle_normals(nodes_mm, skin_tris))
    # Device arrays throughout, so reading any of the mesh on the host is a caller's decision
    # rather than a cost of building the context.
    return SolverContext(
        HeadMesh(nodes_mm, tet_nodes, tet_tags, surf_tris, surf_tags, validate=False),
        nodes_mm,
        tet_nodes,
        tet_tags,
        n_nodes,
        g32,
        vols32,
        barycenters,
        neg_vc,
        solver,
        ptr,
        idx,
        rhs_indptr,
        rhs_op,
        skin_verts,
        skin_tri_normals,
        skin_tris,
    )


class PlacementResult(TypedDict):
    """Arrays produced for one placement, plus how its linear solve went.

    ``E``/``magnE`` are whichever field the run's ``recovery`` mode asked for. ``E`` and ``v`` are
    present only when the caller asked for them, and ``E_slots`` only when a recovery mode ran and
    the caller asked for it.

    ``iterations``/``relative_residual`` are this placement's own, not its block's: in a k-RHS
    solve every column freezes at its own residual.
    """

    transform: npt.NDArray[np.float64]
    E: NotRequired[cp.ndarray]
    magnE: cp.ndarray
    v: NotRequired[cp.ndarray]
    iterations: int
    relative_residual: float
    E_slots: NotRequired[cp.ndarray]


def _check_operator(
    ctx: SolverContext, recovery: RecoveryOperator | None, nodal: bool, where: str
) -> None:
    """Validate a recovery operator handed to the FEM layer.

    This layer takes a built operator rather than a mode name because building one costs a full
    pass over the mesh and hundreds of megabytes of transient, so it must not happen inside a
    caller's scratch allocator or under a lock it does not hold.
    """
    if isinstance(recovery, str):
        raise TypeError(
            f"{where} takes a prebuilt RecoveryOperator, not the mode name {recovery!r}. Call "
            f"cunibs.fem.ensure_recovery(ctx, {recovery!r}) and pass the result, or use "
            f"Subject.simulate(..., recovery={recovery!r}), which builds it for you."
        )
    if nodal and recovery is None:
        raise ValueError(
            "nodal=True needs a recovery operator: the raw per-tetrahedron field has no nodal "
            "form. Pass one from cunibs.fem.ensure_recovery(ctx, 'harmonic')."
        )
    if recovery is None:
        return
    corners = int(recovery.slot_of_corner.shape[0])
    expected = 4 * int(ctx.tet_nodes.shape[0])
    if corners != expected:
        raise ValueError(
            f"recovery={recovery.mode!r} was built for a mesh with {corners // 4} tetrahedra "
            f"but this context has {expected // 4}. Build the operator from the same context "
            "you are solving on."
        )


def solve_placement(
    ctx: SolverContext,
    dip_pos_m: npt.ArrayLike,
    dip_moment: npt.ArrayLike,
    center_mm: npt.ArrayLike,
    handle_mm: npt.ArrayLike,
    distance_mm: float,
    didt: float,
    *,
    recovery: RecoveryOperator | None = None,
    nodal: bool = False,
    vectors: bool = True,
    potential: bool = True,
) -> PlacementResult:
    """Solve one placement and return device arrays plus the host transform.

    The width-1 case of :func:`solve_placements_block`, so a placement's result is the same
    whichever of the two solved it. ``recovery`` is a prebuilt operator from
    :func:`~cunibs.fem.ensure_recovery`, or ``None`` for the raw per-tetrahedron field; see
    :func:`_check_operator` for why this layer will not build one. ``nodal`` additionally keeps
    the recovered field on its slots, and ``vectors``/``potential`` keep ``E`` and ``v``.
    """
    (result,) = solve_placements_block(
        ctx,
        dip_pos_m,
        dip_moment,
        compute_coil_transform(ctx, center_mm, handle_mm, distance_mm)[None],
        didt,
        recovery=recovery,
        nodal=nodal,
        vectors=vectors,
        potential=potential,
    )
    return result


def solve_placements_block(
    ctx: SolverContext,
    dip_pos_m: npt.ArrayLike,
    dip_moment: npt.ArrayLike,
    transforms: npt.ArrayLike,
    didt: float,
    *,
    recovery: RecoveryOperator | None = None,
    nodal: bool = False,
    tissues: Collection[int] | None = None,
    vectors: bool = True,
    potential: bool = True,
) -> list[PlacementResult]:
    """Solve up to MAX_BLOCK placements with block kernels end to end.

    ``transforms`` are the placements' ``(k, 4, 4)`` coil-to-head affines in mm:
    :attr:`~cunibs.CoilPose.matrix`, or :func:`~cunibs.fem.compute_coil_transforms` for scalp
    points. All stages that read large placement-independent arrays (tet connectivity, the RHS
    operator, g) run once per chunk rather than once per placement, and the linear solve shares
    every stiffness/hierarchy read across the k columns.

    Every chunk width reaches the same arithmetic, and :func:`solve_placement` is k = 1.

    ``recovery`` is a prebuilt operator from :func:`~cunibs.fem.ensure_recovery`, or ``None``
    for the raw per-tetrahedron field; see :func:`_check_operator` for why this layer will not
    build one. It is another placement-independent array read once per chunk, and its per-slot
    reduction order does not depend on k, so a placement's recovered field is the same at every
    block width. ``tissues`` limits the recovered field to those tissues' elements, leaving the
    rest of ``E`` and ``magnE`` unwritten; see :func:`~cunibs.fem.apply_recovery_into`.

    ``vectors`` and ``potential`` say whether each result carries ``E`` and ``v``. ``magnE`` is
    always computed; ``E`` is otherwise neither stored nor, where the field is reconstructed per
    element and nothing else reads it, written.
    """
    transforms = np.ascontiguousarray(cp.asnumpy(transforms), dtype=np.float64)
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError(
            f"solve_placements_block: transforms must be (k, 4, 4), got {transforms.shape}"
        )
    k = int(transforms.shape[0])
    _check_operator(ctx, recovery, nodal, "solve_placements_block")
    if not 1 <= k <= MAX_BLOCK:
        raise ValueError(f"solve_placements_block: k={k} is outside [1, MAX_BLOCK={MAX_BLOCK}]")
    on_potential = recovery is not None and recovery.on_potential
    stream = cp.cuda.get_current_stream().ptr
    n_tet = int(ctx.tet_nodes.shape[0])

    device_transforms = cp.asarray(transforms)

    # Staged interleaved, so that a node's k values are one contiguous gather for the RHS operator
    # and for the per-element field, which averages them onto each element as it reconstructs.
    dadt_block = coil_dadt_block(dip_pos_m, dip_moment, device_transforms, didt, ctx.nodes_mm)

    b = _assemble_rhs(ctx, dadt_block)
    x0 = None if ctx.sweep_basis is None else ctx.sweep_basis.seed(b)
    v_block, telemetry = solve_potential(ctx.solver, b, x0)
    del b, x0

    # The potential path never reads the raw field, so it neither reconstructs nor allocates one.
    # An element-consuming recovery reads the raw E and replaces its magnitude, and with no
    # recovery the raw field is the result.
    es: list[cp.ndarray] = []
    magns: list[cp.ndarray] = []
    if not on_potential:
        if vectors or recovery is not None:
            es = [cp.empty((n_tet, 3), dtype=cp.float32) for _ in range(k)]
        if recovery is None:
            magns = [cp.empty(n_tet, dtype=cp.float32) for _ in range(k)]
        reconstruct_e_nodal_block(v_block, ctx.tet_nodes, ctx.g, dadt_block, es, magns, stream)

    slots: list[cp.ndarray] = []
    if recovery is not None:
        rec = RecoveredField.allocate(recovery, n_tet, k, vectors=vectors)
        apply_recovery_into(
            recovery,
            rec,
            elements=None if on_potential else es,
            potential=v_block,
            dadt_nodes=dadt_block if on_potential else None,
            tissues=tissues,
        )
        slots, es, magns = rec.E_slots, rec.E, rec.magnE
    del dadt_block

    results: list[PlacementResult] = [
        {
            "transform": transforms[i],
            "magnE": magns[i],
            "iterations": telemetry[i].iterations,
            "relative_residual": telemetry[i].relative_residual,
        }
        for i in range(k)
    ]
    for i, result in enumerate(results):
        if vectors:
            result["E"] = es[i]
        if potential:
            result["v"] = cp.ascontiguousarray(v_block[:, i])
        if nodal:
            result["E_slots"] = slots[i]
    return results
