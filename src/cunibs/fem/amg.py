"""The algebraic multigrid hierarchy that preconditions the potential solve."""

from __future__ import annotations

from typing import NamedTuple

import cupy as cp
import cupyx.scipy.sparse as csp
from cupy.cuda.device import get_cusparse_handle
from cupy_backends.cuda.libs import cusparse

from cunibs._memory import build_arena
from cunibs.solver import NativeVCycle, aggregate_rows


def csr_f32(a: csp.csr_matrix) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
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
    n_coarse = aggregate_rows(*csr_f32(a), dinv, agg, cp.cuda.get_current_stream().ptr)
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
    row = a.tocoo(copy=False).row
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


def _coarse_inverse(a: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """``(m D, d)`` for a dense symmetric ``a`` whose nullspace is the constant, ``d`` being its
    diagonal and ``m`` symmetric with ``a m a = a``.

    The diagonal of a coarse matrix spans six decades and more, so what is inverted is ``a`` over
    the square roots ``s`` of its diagonal. The nullspace of that is ``s``, and adding the projector
    onto it changes the inverse by the projector alone.
    """
    if a.shape[0] == 1:
        # What is left of a single node's matrix is rounding error about zero.
        return cp.zeros_like(a), cp.ones(1, dtype=a.dtype)
    s = cp.sqrt(cp.diag(a))
    null = cp.outer(s, s) / cp.trace(a)
    inverse = cp.linalg.inv(a * cp.outer(1.0 / s, 1.0 / s) + null) - null
    return inverse * cp.outer(1.0 / s, s), s * s


def build_native_vcycle(
    row_ptr: cp.ndarray,
    col_idx: cp.ndarray,
    values_f32: cp.ndarray,
    dense_rows: int = _DENSE_ROWS,
) -> NativeVCycle:
    """Build the V-cycle preconditioner: aggregate, then upload each level's operators.

    The transfer kernels add up a row in the order it is stored, so the results are reproducible
    because the rows are sorted. A level works on right-hand sides over its l1 diagonal ``D``, so
    what restricts one to the next level is ``D_c^-1 P^T D``.

    The V-cycle copies every level into memory of its own, so no CuPy array outlives the build and
    all of it runs in an arena: a rebuild inside a caller's scratch allocator leaves nothing there.
    """

    def half(m: csp.csr_matrix) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        ptr, cols, vals = csr_f32(m)
        return ptr, cols, vals.astype(cp.float16)

    with build_arena():
        levels, coarse = aggregation_levels(row_ptr, col_idx, values_f32, dense_rows)
        ainv, coarsest = _coarse_inverse(coarse.todense().astype(cp.float32))
        diagonals = [1.0 / level.dinv for level in levels] + [coarsest]
        stream = cp.cuda.get_current_stream().ptr
        # Over the root of its energy r . D^-1 r, any right-hand side has iterates of about the same
        # size, one over the root of a typical D. fp16 then has room to spare on either side: a head
        # solves in as many iterations with units 256 times smaller or larger than these.
        vc = NativeVCycle(16.0 * float(cp.exp(0.5 * cp.log(diagonals[0]).mean())))
        for (a, dinv, p, r), d, below in zip(levels, diagonals, diagonals[1:], strict=False):
            r.data *= d[r.indices] / below[r.tocoo(copy=False).row]
            # Around an aggregate cut off by a poor conductor, R grows with the contrast. The coarse
            # level then works in larger units, which keep R within fp16's range.
            excess = cp.maximum(cp.abs(r.data).max() / 2.0**15, 1.0)
            r.data /= excess
            p.data *= excess
            vc.add_level(*csr_f32(a), dinv, *half(p), *half(r), stream)
        vc.set_coarse(cp.ascontiguousarray(ainv.astype(cp.float16)), stream)
    return vc
