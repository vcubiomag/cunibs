"""The mixed-precision multigrid CG solve for the nodal potentials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np

from cunibs._memory import build_arena
from cunibs.fem.amg import build_native_vcycle, csr_f32
from cunibs.solver import BLOCK_SIZES, NativeVCycle, PcgAmgSolver

if TYPE_CHECKING:
    from collections.abc import Callable

    import cupyx.scipy.sparse as csp

    from cunibs.solver import AffineTerms

# Stopping criterion of the mixed PCG: ||r||_2 / ||b||_2 <= DEFAULT_TOLERANCE, on the fp64
# residual. The solve error it leaves, 2.4e-6 relative L2 in gray matter at worst over six heads,
# is ~60x below the cuNIBS-SimNIBS difference and far below discretisation error. 1e-4 is not
# safe: a cortical patch away from the hotspot can still be several percent off when the global
# residual is met.
DEFAULT_TOLERANCE = 1e-5
DEFAULT_MAX_ITERS = 2000

# The most columns the block kernels take at once.
MAX_BLOCK = BLOCK_SIZES[-1]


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
        csr = csr_f32(a)
        precond = build_native_vcycle(*csr)
        pcg = PcgAmgSolver(*csr, cp.cuda.get_current_stream().ptr)
    return PotentialSolver(precond, pcg, tolerance, max_iters)


def block_width(k: int) -> int:
    """The narrowest compiled solve width that holds ``k`` columns."""
    return next(width for width in BLOCK_SIZES if width >= k)


def _pad_block(B: cp.ndarray, k: int) -> cp.ndarray:
    """An (n, k) block in fp32, padded to a compiled solve width by replicating a column.

    A replicated column costs bandwidth but no extra matrix reads.
    """
    k_pad = block_width(k)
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
