"""One placement's potentials at the draws of a conductivity ensemble."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs.fem.potential import SolverConvergenceError, block_width, by_blocks
from cunibs.fem.sweep import expand_in, project_onto
from cunibs.solver import rhs_assemble_parts

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.solver import NativeVCycle
    from cunibs.uq.assembly import ConductivityUQPrecompute
    from cunibs.uq.config import ConductivityDraws

# Tolerance for the sensitivity solves that span the warm-start basis. Deliberately far looser
# than the draw tolerance: the basis only has to point in the right directions for an initial
# guess that CG then refines to the solver's tolerance anyway, so its accuracy sets the rate and
# never the answer.
_SENSITIVITY_TOL = 1e-3

# Second-order sensitivities kept in the warm-start basis: one block solve. The strongest pairs
# carry nearly all of what the full set would take off a draw's iterations.
_SECOND_ORDER_PAIRS = 8

# Relative eigenvalue below which a basis direction counts as dependent on the others and is
# dropped, in the ensemble-centre energy norm. The fp32 products carry noise of about 1e-6.
_BASIS_RTOL = 1e-5


def placement_rhs(pre: ConductivityUQPrecompute, dadt: cp.ndarray) -> cp.ndarray:
    """The parts of the right-hand side for the nodal ``dadt`` ``(n_nodes, 3)``, as
    ``(n_nodes, n_terms)``.

    The right-hand side is linear in the conductivities as the matrix is, so a draw's is the sum of
    these columns under the coefficients its operator takes
    (:meth:`~cunibs.uq.ConductivityUQPrecompute.affine_coefficients`).
    """
    ctx = pre.ctx
    parts = cp.empty((pre.terms.n_terms, ctx.n_nodes), dtype=cp.float32)
    rhs_assemble_parts(
        dadt,
        ctx.g,
        pre.neg_vc,
        pre.tet_part,
        ctx.tet_nodes,
        ctx.node2corner_ptr,
        ctx.node2corner_idx,
        parts,
        cp.cuda.get_current_stream().ptr,
    )
    return cp.ascontiguousarray(parts.T)


def _combine(columns: cp.ndarray, weights: npt.NDArray[np.float64]) -> cp.ndarray:
    """``columns`` ``(n, m)`` summed under each row of ``weights`` ``(k, m)``, as ``(n, k)``."""
    return expand_in(columns, cp.asarray(weights.T, dtype=cp.float32, order="C"))


def _solve_block(
    pre: ConductivityUQPrecompute,
    precond: NativeVCycle,
    b: cp.ndarray,
    coefs: npt.NDArray[np.float64],
    tolerance: float,
    x0: cp.ndarray | None = None,
) -> tuple[cp.ndarray, list[float], int]:
    """``A(sigma_c) x_c = b_c`` for the columns of a block, each under its row of ``coefs``.

    Returns the solutions in fp64, their relative residuals and the block's iterations.
    """
    solver = pre.ctx.solver
    x = cp.empty(b.shape, dtype=cp.float64)
    iterations, residuals, _ = solver.pcg.solve(
        precond,
        b,
        x,
        tolerance,
        solver.max_iters,
        cp.cuda.get_current_stream().ptr,
        x0,
        pre.terms,
        coefs,
    )
    return x, residuals, iterations


def _cholesky_solve(
    e: npt.NDArray[np.float64], rhs: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Solve ``e[d] y[d] = rhs[d]`` for every draw ``d``, ``e`` (N, m, m) SPD.

    Written as elementwise operations along the draw axis, with every sum accumulated in a fixed
    order: a batched LAPACK or BLAS call may pick its summation order by size or alignment, and a
    draw's guess must not depend on how many draws it was formed with.
    """
    n, m = rhs.shape
    lo = np.zeros((n, m, m))
    for j in range(m):
        # Column j for every row i >= j at once, each entry still taking its terms in q order.
        acc = e[:, j:, j].copy()
        for q in range(j):
            acc = acc - lo[:, j:, q] * lo[:, j, q, None]
        lo[:, j, j] = np.sqrt(acc[:, 0])
        lo[:, j + 1 :, j] = acc[:, 1:] / lo[:, j, j, None]
    z = np.zeros((n, m))
    for i in range(m):
        acc = rhs[:, i].copy()
        for q in range(i):
            acc = acc - lo[:, i, q] * z[:, q]
        z[:, i] = acc / lo[:, i, i]
    y = np.zeros((n, m))
    for i in reversed(range(m)):
        acc = z[:, i].copy()
        for q in range(i + 1, m):
            acc = acc - lo[:, q, i] * y[:, q]
        y[:, i] = acc / lo[:, i, i]
    return y


class ReducedBasis:
    """The initial guess of every draw's solve: a reduced-basis Galerkin solution.

    Both A(sigma) and b(sigma) are affine in sigma, so the solution x(sigma) is a smooth function of
    P conductivities and lies close to a low-dimensional space. The basis is the solution at the
    ensemble centre c, its first derivatives and the strongest second derivatives:

        A_c dx/ds_t = b_t - A_t x_c,
        A_c d2x/ds_s ds_t = -(A_s dx/ds_t + A_t dx/ds_s),

    and a draw's guess is the Galerkin solution in that span with the draw's own operator,
    ``x0 = V y``, ``(V^T A(sigma) V) y = V^T b(sigma)``, which is the A(sigma)-best point of the
    span. Both reduced quantities are affine in sigma too, so ``V^T A_t V`` and ``V^T b_t`` are
    formed once and a draw costs an m-by-m solve. The second derivatives kept are those with the
    largest ``spread_s spread_t |rhs|``, weighted by how often the pair appears in the Taylor
    series.

    Every per-placement quantity is a function of the mesh, the placement, and the draws' centre
    and spread, and a draw's guess reads nothing else but its own sigma. Keep it that way. x0
    cannot move a draw outside the solver's tolerance, but it does decide where inside it the draw
    lands, so anything reaching x0 from the ensemble (a basis grown from earlier draws, a
    size-dependent batched solve) makes a draw's last digits depend on the batch.
    """

    def __init__(
        self,
        pre: ConductivityUQPrecompute,
        precond: NativeVCycle,
        b_terms: cp.ndarray,
        center: npt.NDArray[np.float64],
        spread: npt.NDArray[np.float64],
        width: int,
    ) -> None:
        p = len(pre.perturbed_tags)
        coef = pre.affine_coefficients(center[None])

        def solve(rhs: cp.ndarray, tolerance: float) -> cp.ndarray:
            def block(b: cp.ndarray) -> cp.ndarray:
                x, _, _ = _solve_block(
                    pre, precond, b, np.repeat(coef, b.shape[1], axis=0), tolerance
                )
                return x.astype(cp.float32)

            return by_blocks(block, rhs, width)

        at_center = solve(_combine(b_terms, coef), pre.ctx.solver.tolerance)
        ax = cp.concatenate([pre.apply_part(at_center, t) for t in range(p)], axis=1)
        first = solve(b_terms[:, pre.affine_has_base :] - ax, _SENSITIVITY_TOL)
        a_first = [pre.apply_part(first, t) for t in range(p)]

        pairs = [(s, t) for s in range(p) for t in range(s, p)]
        rhs = cp.stack([-(a_first[s][:, t] + a_first[t][:, s]) for s, t in pairs])
        weight = np.array([(1.0 if s != t else 0.5) * spread[s] * spread[t] for s, t in pairs])
        score = weight * cp.asnumpy(cp.linalg.norm(rhs, axis=1))
        strongest = np.argsort(-score, kind="stable")[:_SECOND_ORDER_PAIRS]
        second = solve(rhs[strongest].T, _SENSITIVITY_TOL)
        self._v = v = cp.concatenate([at_center, first, second], axis=1)
        del ax, a_first, rhs

        parts = [*([None] if pre.affine_has_base else []), *range(p)]

        def reduced(block: cp.ndarray) -> cp.ndarray:
            return cp.concatenate([project_onto(v, pre.apply_part(block, t)) for t in parts])

        m = int(v.shape[1])
        e_terms = cp.asnumpy(by_blocks(reduced, v)).reshape(len(parts), m, m)
        e_terms = 0.5 * (e_terms + e_terms.swapaxes(1, 2)).astype(np.float64)
        # An A_c-orthonormal basis, once per placement: a draw's reduced matrix is then the
        # identity plus the draw's departure from the centre, so a plain Cholesky solves it, and
        # directions the others already span are dropped here rather than per draw.
        # The columns differ in scale by orders of magnitude, so they are equilibrated first and
        # the cutoff only sees dependence, not size. A zero column, which a zero field makes of all
        # of them, has an eigenvalue of zero and is dropped with the dependent ones.
        g = np.tensordot(coef[0], e_terms, axes=1)
        energy = np.diag(g)
        d = np.divide(1.0, np.sqrt(energy), out=np.zeros_like(energy), where=energy > 0.0)
        w, u = np.linalg.eigh(g * d[:, None] * d[None, :])
        live = w > _BASIS_RTOL * w[-1]
        tr = d[:, None] * u[:, live] / np.sqrt(w[live])
        self._e_terms = np.einsum("ji,tjk,kl->til", tr, e_terms, tr)
        self._b_terms = cp.asnumpy(project_onto(v, b_terms)).T @ tr
        # The guess is V (tr y): tr goes onto each draw's coordinates rather than onto V.
        self._tr = tr

    def coordinates(self, coefs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Coordinates in V ``(N, m)`` of the guesses for draws with affine coefficients
        ``coefs``, each its own draw's arithmetic whatever N is."""
        n, m = coefs.shape[0], self._tr.shape[1]
        e = np.zeros((n, m, m))
        rhs = np.zeros((n, m))
        for t in range(coefs.shape[1]):
            e = e + coefs[:, t, None, None] * self._e_terms[t][None]
            rhs = rhs + coefs[:, t, None] * self._b_terms[t][None]
        y = _cholesky_solve(e, rhs)
        out = np.zeros((n, self._tr.shape[0]))
        for j in range(m):
            out = out + y[:, j, None] * self._tr[None, :, j]
        return out

    def guess(self, coordinates: npt.NDArray[np.float64]) -> cp.ndarray:
        """The guesses ``(n_nodes, k)`` at ``k`` rows of :meth:`coordinates`."""
        return _combine(self._v, coordinates)


def _by_effort(draws: ConductivityDraws, *, scale_free: bool) -> npt.NDArray[np.intp]:
    """The draws, those whose solves take the fewest iterations first.

    How far a draw's conductivities sit from the centre its warm start and preconditioner are built
    at predicts that. ``scale_free`` is for a matrix that scales with them, every tissue varying:
    the right-hand side then does too, so a draw and its multiples have one solution and one
    iteration count, and only the ratios matter.
    """
    log_ratio = np.log(draws.sigma / draws.center)
    if scale_free:
        log_ratio -= log_ratio.mean(axis=1, keepdims=True)
    return np.argsort(np.sqrt((log_ratio**2).sum(axis=1)), kind="stable")


class DrawSolver:
    """Solves one placement at every draw, ``width`` of them at a time.

    The draws of a block are the columns of one affine solve: column c's matrix is A(sigma_c),
    applied from the per-tissue parts without ever being assembled, and every part's read is
    shared across the block. Each starts from the :class:`ReducedBasis` guess and is preconditioned
    with the hierarchy at the ensemble's centre. Convergence is measured against ``|b|``, not the
    initial residual, so a good guess saves iterations and no accuracy.

    A draw's solution is its own arithmetic, whichever draws it is solved with.
    """

    def __init__(
        self,
        pre: ConductivityUQPrecompute,
        dadt: cp.ndarray,
        draws: ConductivityDraws,
        width: int,
    ) -> None:
        self._pre = pre
        self._sigma = draws.sigma
        self._precond = pre.preconditioner_at_center(draws.center)
        self._b_terms = placement_rhs(pre, dadt)
        self._basis = ReducedBasis(
            pre, self._precond, self._b_terms, draws.center, draws.spread, width
        )
        self._coefs = pre.affine_coefficients(draws.sigma)
        self._coordinates = self._basis.coordinates(self._coefs)
        # A block runs until its slowest column converges, so each takes draws of like effort.
        self.order = _by_effort(draws, scale_free=not pre.affine_has_base)
        self.blocks = np.split(self.order, range(width, len(self.order), width))

    def solve(self, block: npt.NDArray[np.intp]) -> cp.ndarray:
        """The potentials ``(n_nodes, len(block))`` in fp64 of the draws at those indices."""
        k = len(block)
        tolerance = self._pre.ctx.solver.tolerance
        # A width the kernels take, made up with repeats of the last draw that nothing reads.
        columns = np.pad(block, (0, block_width(k) - k), mode="edge")
        coefs = self._coefs[columns]
        b = _combine(self._b_terms, coefs)
        x0 = self._basis.guess(self._coordinates[columns])
        x, residuals, _ = _solve_block(self._pre, self._precond, b, coefs, tolerance, x0)
        for c, draw in enumerate(block):
            # Written so that a NaN residual is a miss.
            if not residuals[c] <= tolerance:
                x[:, c] = self._rescue(draw, b[:, c : c + 1], x[:, c : c + 1])[:, 0]
        return cp.ascontiguousarray(x[:, :k])

    def _rescue(self, draw: int, b: cp.ndarray, x: cp.ndarray) -> cp.ndarray:
        """Continue a draw that missed tolerance from ``x``, on a hierarchy of its own.

        That takes a draw far from the centre, so the hierarchy is thrown away: it is no better a
        default for the next one.
        """
        tolerance = self._pre.ctx.solver.tolerance
        x, (residual,), iterations = _solve_block(
            self._pre,
            self._pre.preconditioner_for(self._sigma[draw]),
            cp.ascontiguousarray(b),
            self._coefs[[draw]],
            tolerance,
            cp.ascontiguousarray(x, dtype=cp.float32),
        )
        if not residual <= tolerance:
            raise SolverConvergenceError(iterations, residual, tolerance)
        return x
