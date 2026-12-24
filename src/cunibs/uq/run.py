"""The Monte Carlo conductivity-UQ sampling loop."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs import metrics
from cunibs._common import NO_ROIS
from cunibs.adm.target import check_target
from cunibs.fem.placement import coil_dadt_at_nodes
from cunibs.fem.recovery import RecoveredField, RecoveryOperator, apply_recovery_into
from cunibs.fem.solve import (
    MAX_BLOCK,
    SolverConvergenceError,
    _check_operator,
    by_blocks,
)
from cunibs.fem.sweep import project_onto
from cunibs.placement.pose import CoilPose
from cunibs.solver import (
    SUMMARY_LAYOUT,
    accumulate_moments,
    basis_expand,
    dadt_node_to_element,
    reconstruct_e_nodal_block,
    rhs_assemble_parts,
)
from cunibs.uq.result import ConductivityUQResult, SobolMaps, check_output_names
from cunibs.uq.sobol import map_expansion

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from cunibs.adm.target import ResolvedTarget
    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext
    from cunibs.placement.pose import Placement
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


# The per-draw statistics probe at most 16 quantiles, one of which may be the focality anchor.
_MAX_PERCENTILES = 15
# Per-draw focality is the volume at or above this fraction of the 99.9th percentile, and the
# per-draw centre of gravity is that volume's, as in the region summary.
_FOCALITY_FRACTION = metrics.CENTER_OF_GRAVITY_FRACTION
_CENTER_OF_GRAVITY, _QUANTILES = SUMMARY_LAYOUT[2], SUMMARY_LAYOUT[5]

# How many blocks of fields the Sobol maps stage before a pass over the coefficients. A pass reads
# and writes every coefficient, which is most of its memory traffic, so its cost per draw falls
# with the draws it takes. At four blocks of eight a pass runs at the memory's rate on a consumer
# card and is bound by its arithmetic on a data-centre one.
MAP_BLOCKS = 4


@functools.cache
def _add_coefficients(terms: int, depth: int) -> cp.ElementwiseKernel:
    """Adds ``depth`` staged draws' fields to each element's ``terms`` expansion coefficients.

    ``staged`` is ``(depth, n_tet)``, ``w`` ``(terms, depth)`` and ``coef`` ``(terms, n)``. A
    coefficient takes the draws one after another in the order staged, so it does not depend on
    how they were blocked. A row past the staged draws carries zero weights.
    """
    # An element's coefficients stay in registers across the draws. Updating them in memory one
    # term at a time runs at 70% of this rate, and sharing a weight between several elements of
    # one thread is no faster.
    return cp.ElementwiseKernel(
        "raw float32 staged, raw float32 w, raw int32 index, bool gather, int64 n_tet, int64 n",
        "raw float32 coef",
        f"""
        const long long e = gather ? (long long)index[i] : i;
        float c[{terms}];
        for (int k = 0; k < {terms}; ++k) c[k] = coef[(long long)k * n + i];
        for (int j = 0; j < {depth}; ++j) {{
            const float y = staged[(long long)j * n_tet + e];
            for (int k = 0; k < {terms}; ++k) c[k] = fmaf(w[k * {depth} + j], y, c[k]);
        }}
        for (int k = 0; k < {terms}; ++k) coef[(long long)k * n + i] = c[k];
        """,
        f"cunibs_uq_add_coefficients_{terms}_{depth}",
    )


@functools.cache
def _share_kernel(involved: bytes, first_order: bytes, tissues: int) -> cp.ElementwiseKernel:
    """Each tissue's first-order and total share of an element's variance, from its
    coefficients. Every sum takes its terms one at a time in term order."""
    uses = np.frombuffer(involved, dtype=np.bool_).reshape(-1, tissues)
    alone = np.frombuffer(first_order, dtype=np.bool_).reshape(-1, tissues)
    body = [
        "float c, v = 0.0f;",
        *(f"float f{t} = 0.0f, t{t} = 0.0f;" for t in range(tissues)),
    ]
    for k in range(uses.shape[0]):
        body.append(f"c = coef[{k}LL * n + i]; v = fmaf(c, c, v);")
        for t in np.flatnonzero(uses[k]):
            body.append(f"t{t} = fmaf(c, c, t{t});")
            if alone[k, t]:
                body.append(f"f{t} = fmaf(c, c, f{t});")
    body += [
        # An element whose field does not vary has no shares.
        "const float scale = v > 0.0f ? 1.0f / v : 0.0f;",
        "const long long e = gather ? (long long)index[i] : i;",
    ]
    for t in range(tissues):
        body.append(f"first[{t}LL * n_tet + e] = f{t} * scale;")
        body.append(f"total[{t}LL * n_tet + e] = t{t} * scale;")
    return cp.ElementwiseKernel(
        "raw float32 coef, raw int32 index, bool gather, int64 n_tet, int64 n",
        "raw float32 first, raw float32 total",
        "\n".join(body),
        "cunibs_uq_sobol_shares",
    )


def _dadt_node_to_elm(dadt_nodes: cp.ndarray, tet_nodes: cp.ndarray) -> cp.ndarray:
    """Average nodal dA/dt over each tetrahedron."""
    dadt_elm = cp.empty((int(tet_nodes.shape[0]), 3), dtype=cp.float32)
    dadt_node_to_element(
        cp.ascontiguousarray(dadt_nodes),
        tet_nodes,
        dadt_elm,
        cp.cuda.get_current_stream().ptr,
    )
    return dadt_elm


def _placement_rhs(
    ctx: SolverContext, pre: ConductivityUQPrecompute, dadt_nodes: cp.ndarray
) -> cp.ndarray:
    """The parts of one placement's right-hand side, ``(n_nodes, n_terms)``.

    The right-hand side is linear in the conductivities as the matrix is, so a draw's is the sum of
    these columns under the coefficients its operator takes
    (:meth:`~cunibs.uq.assembly.ConductivityUQPrecompute.affine_coefficients`).
    """
    parts = cp.empty((pre.terms.n_terms, ctx.n_nodes), dtype=cp.float32)
    rhs_assemble_parts(
        _dadt_node_to_elm(dadt_nodes, ctx.tet_nodes),
        ctx.g,
        pre.neg_vc,
        pre.tet_part,
        ctx.node2corner_ptr,
        ctx.node2corner_idx,
        parts,
        cp.cuda.get_current_stream().ptr,
    )
    return cp.ascontiguousarray(parts.T)


def _solve_columns(
    pre: ConductivityUQPrecompute,
    precond: NativeVCycle,
    rhs: cp.ndarray,
    coef: np.ndarray,
    tolerance: float,
    stream: int,
    width: int,
) -> cp.ndarray:
    """Solve ``A(sigma) x = rhs`` in fp32 for each column of ``rhs``, in block widths.

    ``coef`` is the one draw's affine coefficients every column shares. The columns are
    independent, so they go through the block solver purely to share the operator and hierarchy
    reads.
    """
    solver = pre.ctx.solver

    def solve(block: cp.ndarray) -> cp.ndarray:
        x = cp.empty(block.shape, dtype=cp.float64)
        sigma = np.tile(coef, (block.shape[1], 1))
        solver.pcg.solve(
            precond, block, x, tolerance, solver.max_iters, stream, None, pre.terms, sigma
        )
        return x.astype(cp.float32)

    return by_blocks(solve, rhs, width)


def _cholesky_solve(e: np.ndarray, rhs: np.ndarray) -> np.ndarray:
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


class _ReducedBasis:
    """The x0 the sampling loop starts every draw from: a reduced-basis Galerkin solve.

    Both A(sigma) and b(sigma) are affine in sigma, so the solution x(sigma) is a smooth function of
    P conductivities and lies close to a low-dimensional space. The basis is the solution at the
    ensemble centre c (``draws.center``), its first derivatives and the strongest second
    derivatives:

        A_c dx/ds_t = b_t - A_t x_c,
        A_c d2x/ds_s ds_t = -(A_s dx/ds_t + A_t dx/ds_s),

    and a draw's guess is the Galerkin solution in that span with the draw's own operator,
    ``x0 = V y``, ``(V^T A(sigma) V) y = V^T b(sigma)``, which is the A(sigma)-best point of the
    span. Both reduced quantities are affine in sigma too, so ``V^T A_t V`` and ``V^T b_t`` are
    formed once and a draw costs an m-by-m solve. The second derivatives kept are those with the
    largest ``std(s_s) std(s_t) |rhs|``, weighted by how often the pair appears in the Taylor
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
        x_center: cp.ndarray,
        coef_center: np.ndarray,
        std: np.ndarray,
        stream: int,
        solve_width: int = MAX_BLOCK,
    ) -> None:
        p = len(pre.perturbed_tags)
        solve = functools.partial(
            _solve_columns,
            pre,
            precond,
            coef=coef_center,
            tolerance=_SENSITIVITY_TOL,
            stream=stream,
            width=solve_width,
        )
        ax = cp.concatenate([pre.apply_part(x_center, t) for t in range(p)], axis=1)
        first = solve(b_terms[:, pre.affine_has_base :] - ax)
        a_first = [pre.apply_part(first, t) for t in range(p)]

        pairs = [(s, t) for s in range(p) for t in range(s, p)]
        rhs = cp.stack([-(a_first[s][:, t] + a_first[t][:, s]) for s, t in pairs])
        weight = np.array([(1.0 if s != t else 0.5) * std[s] * std[t] for s, t in pairs])
        score = weight * cp.asnumpy(cp.linalg.norm(rhs, axis=1))
        strongest = np.argsort(-score, kind="stable")[:_SECOND_ORDER_PAIRS]
        second = solve(rhs[strongest].T)
        self._v = v = cp.concatenate([x_center, first, second], axis=1)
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
        g = np.tensordot(coef_center, e_terms, axes=1)
        energy = np.diag(g)
        d = np.divide(1.0, np.sqrt(energy), out=np.zeros_like(energy), where=energy > 0.0)
        w, u = np.linalg.eigh(g * d[:, None] * d[None, :])
        live = w > _BASIS_RTOL * w[-1]
        tr = d[:, None] * u[:, live] / np.sqrt(w[live])
        self._e_terms = np.einsum("ji,tjk,kl->til", tr, e_terms, tr)
        self._b_terms = cp.asnumpy(project_onto(v, b_terms)).T @ tr
        # The guess is V (tr y): tr goes onto each draw's coordinates rather than onto V.
        self._tr = tr

    @property
    def width(self) -> int:
        return int(self._tr.shape[1])

    def coefficients(self, coef: np.ndarray) -> np.ndarray:
        """Coordinates in V (N, m) of the guesses for draws with affine coefficients ``coef``.

        Each draw's own arithmetic, whatever N is.
        """
        n = coef.shape[0]
        e = np.zeros((n, self.width, self.width))
        rhs = np.zeros((n, self.width))
        for t in range(coef.shape[1]):
            e = e + coef[:, t, None, None] * self._e_terms[t][None]
            rhs = rhs + coef[:, t, None] * self._b_terms[t][None]
        y = _cholesky_solve(e, rhs)
        out = np.zeros((n, self._tr.shape[0]))
        for j in range(self.width):
            out = out + y[:, j, None] * self._tr[None, :, j]
        return out

    def guess_into(self, y: cp.ndarray, out: cp.ndarray, stream: int) -> None:
        """``out = V y`` for the coordinates ``y`` (m, k) of k guesses."""
        basis_expand(self._v, y, out, stream)


def check_percentiles(percentiles: Sequence[float]) -> tuple[float, ...]:
    """The per-draw percentiles a run records, validated."""
    out = tuple(float(p) for p in percentiles)
    if not out:
        raise ValueError("percentiles must name at least one percentile.")
    if len(set(out)) != len(out):
        raise ValueError(f"percentiles names a percentile twice: {out}.")
    # One quantile slot is kept for the focality anchor when 99.9 is not among them.
    if len(out) > _MAX_PERCENTILES:
        raise ValueError(
            f"A run records at most {_MAX_PERCENTILES} percentiles, got {len(out)}."
        )
    metrics.check_percentiles(out)
    return out


def run_conductivity_uq(
    ctx: SolverContext,
    pre: ConductivityUQPrecompute,
    coil: Coil,
    placement: Placement | CoilPose,
    draws: ConductivityDraws,
    *,
    pose: CoilPose | None = None,
    didt: float = 1e6,
    record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
    percentiles: Sequence[float] = metrics.DEFAULT_PERCENTILES,
    recovery: RecoveryOperator | None = None,
    tissues: Collection[int] | None = None,
    region: metrics.RegionSlice | None = None,
    width: int = MAX_BLOCK,
    sobol_maps: bool = False,
) -> ConductivityUQResult:
    """Solve one placement at every conductivity vector of ``draws``; return |E| statistics.

    ``draws`` comes from :meth:`~cunibs.uq.ConductivityUQConfig.draw` or is built directly, and
    must vary the tissues ``pre`` was built for. ``placement`` is recorded in the result. The coil
    sits at ``pose``, or at ``placement`` when that is a :class:`~cunibs.CoilPose`; a
    :class:`~cunibs.Placement` needs its pose from :meth:`~cunibs.Subject.place`.

    ``didt`` is the coil current's rate of change in A/s; the field is linear in it.

    The coil field and the per-tissue RHS/stiffness components are σ-independent and built once.
    Each draw's operator is applied from the stiffness components with its own conductivities and
    its RHS is a small GEMV, solved against a preconditioner built at ``draws.center``. A draw
    that misses tolerance falls back to a per-draw preconditioner rebuild, so accuracy never
    depends on the preconditioner tracking the sample.

    Every draw records the gray-matter ``percentiles`` of ``|E|``, the volume at or above half the
    99.9th percentile, and the centre of gravity of that volume. ``record_rois``, a
    ``{name: ResolvedTarget}`` mapping, adds each draw's volume-weighted mean ``|E|`` per named
    ROI. The reductions run in-place into device-resident per-draw arrays, so they add no host sync
    inside the loop.

    ``recovery`` post-processes each draw's field before any statistic is taken, so the moment
    arrays and the per-draw scalars all describe the same field. It is a prebuilt operator from
    :func:`~cunibs.fem.ensure_recovery`, or ``None`` for the raw per-tetrahedron field.
    ``tissues`` limits it to those tissues' elements, which leaves the moment arrays defined only
    there, and zero elsewhere.

    ``region`` is the gray-matter slice the per-draw scalars and ``mean_field`` are taken over,
    built here when not given. On a mesh with no gray matter they are skipped.

    ``width`` is how many draws solve at once, a power of two up to ``MAX_BLOCK``. It sets the
    device memory a block takes and changes no result.

    ``sobol_maps`` also fits a polynomial chaos expansion to ``|E|`` in every element the moments
    cover and returns each tissue's first-order and total Sobol index there
    (:class:`~cunibs.uq.SobolMaps`). It needs draws from a configuration, whose prior the
    expansion is orthonormal to, and holds one float per element for every term and for each
    of ``MAP_BLOCKS`` blocks of draws on the device.
    """
    _check_operator(ctx, recovery, False, "run_conductivity_uq")
    if draws.tags != tuple(pre.perturbed_tags):
        raise ValueError(
            f"the draws vary tissues {draws.tags} but the precompute was built for "
            f"{tuple(pre.perturbed_tags)}. Build it with "
            "build_conductivity_uq_precompute(ctx, draws.tags), or use "
            "Subject.simulate_conductivity_uq, which matches them for you."
        )
    percentiles = check_percentiles(percentiles)
    check_output_names(record_rois)
    for roi in record_rois.values():
        check_target(roi, int(ctx.tet_tags.shape[0]))
    sigmas = draws.sigma
    expansion = None
    if sobol_maps:
        if draws.config is None:
            raise ValueError(
                "Sobol maps need draws from a ConductivityUQConfig, whose tissues are "
                "independent; these draws were supplied directly."
            )
        expansion = map_expansion(draws.config.prior, draws.tags, sigmas)
    n_draws = draws.n_samples

    if pose is None:
        if not isinstance(placement, CoilPose):
            raise TypeError(
                "run_conductivity_uq needs the coil's pose: pass pose=subject.place(coil, "
                "placement), or a CoilPose as the placement."
            )
        pose = placement
    transform = pose.matrix
    dadt_nodes = coil_dadt_at_nodes(
        coil.positions_m, coil.moments, transform, didt, ctx.nodes_mm
    )
    # One field shared by every draw, read nodally by the reconstruct and the harmonic recovery,
    # which average it onto the elements themselves where they need it.
    dadt_shared = dadt_nodes.reshape(-1, 1, 3)
    b_terms = _placement_rhs(ctx, pre, dadt_nodes)

    # Every draw solves against the hierarchy at the ensemble centre; a draw that misses
    # tolerance builds a matched one for itself (``pre.preconditioner_for``) and throws it away.
    center = draws.center
    solver = pre.ctx.solver
    precond = pre.preconditioner_at_center(center)

    n_tet = int(ctx.tet_nodes.shape[0])
    stream = cp.cuda.get_current_stream().ptr

    # The solution at the ensemble centre is the reduced basis's first direction. Solves measure
    # convergence against ‖b‖, not the initial residual, so a warm-started draw still meets the same
    # accuracy criterion.
    coef_center = pre.affine_coefficients(center[None])[0]
    b_center = cp.empty((ctx.n_nodes, 1), dtype=cp.float32)
    basis_expand(b_terms, cp.asarray(coef_center[:, None], dtype=cp.float32), b_center, stream)
    x_center = _solve_columns(pre, precond, b_center, coef_center, solver.tolerance, stream, 1)
    del b_center
    basis = _ReducedBasis(
        pre, precond, b_terms, x_center, coef_center, draws.spread, stream, width
    )
    del x_center

    # Draws are solved width at a time as columns of one affine block solve: column c's matrix
    # is A(sigma_c), applied from the per-tissue parts without ever being assembled, and every
    # part's read is shared across the block. A short last block repeats its final draw, which
    # costs a column and changes nothing, since columns are independent and the repeat is never
    # read back. The loop's buffers are allocated after the basis, whose build is the larger
    # peak, and rewritten in place per block.
    b_blk = cp.empty((ctx.n_nodes, width), dtype=cp.float32)
    x0_blk = cp.empty((ctx.n_nodes, width), dtype=cp.float32)
    x_blk = cp.empty((ctx.n_nodes, width), dtype=cp.float64)

    # Only magnitudes reach a statistic. With no recovery the reconstruct writes them alone; an
    # element-consuming recovery reads the raw E and writes its own magnitudes.
    on_potential = recovery is not None and recovery.on_potential
    e_bufs: list[cp.ndarray] = []
    magns: list[cp.ndarray] = []
    rec = None
    # The Sobol maps stage several blocks of fields, so each block's are written there. Zeroed,
    # since a recovery limited to some tissues leaves the other elements unwritten.
    stage = None
    if expansion is not None:
        stage = cp.zeros((MAP_BLOCKS * width, n_tet), dtype=cp.float32)
    if recovery is None:
        magns = (
            [cp.empty(n_tet, dtype=cp.float32) for _ in range(width)]
            if stage is None
            else list(stage[:width])
        )
    else:
        if not on_potential:
            e_bufs = [cp.empty((n_tet, 3), dtype=cp.float32) for _ in range(width)]
        rec = RecoveredField.allocate(
            recovery,
            n_tet,
            width,
            zeroed=tissues is not None,
            vectors=False,
            magnE=None if stage is None else list(stage[:width]),
        )
    # magn_stat is what every statistic below reads: binding it once is what keeps the moments
    # and the per-draw scalars describing the same field.
    magn_stat = magns if rec is None else rec.magnE

    gm = region or metrics.region_slice(
        ctx.vols, ctx.tet_barycenters_mm, ctx.tet_tags, "gray_matter"
    )
    qs, anchor = metrics.probe_quantiles(percentiles)
    n_pct = len(percentiles)
    # The moments cover the elements the recovery writes, which the statistics must be among.
    if tissues is None:
        mom_idx = None
        n_mom = n_tet
    else:
        recovered = cp.isin(ctx.tet_tags, cp.asarray(sorted(tissues)))
        read = [gm.index, *(roi.elem_idx for roi in record_rois.values())]
        if not all(bool(recovered[cp.asarray(elements)].all()) for elements in read):
            raise ValueError(
                "tissues must include gray matter and the tissues of every ROI in record_rois, "
                "which the per-draw statistics are taken over."
            )
        mom_idx = cp.flatnonzero(recovered).astype(cp.int32)
        n_mom = int(mom_idx.shape[0])
    mean = cp.zeros(n_mom, dtype=cp.float32)
    squares = cp.zeros(n_mom, dtype=cp.float32)
    staged = 0
    if expansion is not None and stage is not None:
        # The constant term carries no variance, so the maps keep no coefficient for it.
        weights = cp.asarray(expansion.weights[1:], dtype=cp.float32)
        map_coef = cp.zeros((weights.shape[0], n_mom), dtype=cp.float32)
        stage_weights = cp.empty((weights.shape[0], stage.shape[0]), dtype=cp.float32)
        no_index = cp.empty(0, dtype=cp.int32)
    rois = metrics.pack_rois(record_rois)
    roi_names = rois.names
    roi_out = cp.empty((width, len(roi_names)), dtype=cp.float32)
    roi_s = cp.empty((n_draws, len(roi_names)), dtype=cp.float64)
    pct_s = cp.empty((n_draws, len(percentiles)), dtype=cp.float64)
    foc_s = cp.empty(n_draws, dtype=cp.float64)
    cog_s = cp.empty((n_draws, 3), dtype=cp.float64)

    # A block runs until its slowest column converges, so draws are blocked with those that will
    # take about as long. How far a draw's sigma sits from the centre the warm start was built at
    # predicts that. With every tissue varying, A and b both scale with sigma, so x(c sigma) =
    # x(sigma), and CG against a fixed preconditioner takes the same iterates for a scaled
    # operator: only the ratios matter, and the common scale is projected out of the distance. A
    # draw's own result does not depend on the block it lands in, so the order changes no draw;
    # the moments are summed in it.
    log_ratio = np.log(sigmas / center)
    if not pre.affine_has_base:
        log_ratio -= log_ratio.mean(axis=1, keepdims=True)
    schedule = np.argsort(np.sqrt((log_ratio**2).sum(axis=1)), kind="stable")
    schedule_dev = cp.asarray(schedule)
    blocks = np.append(schedule, np.repeat(schedule[-1:], -n_draws % width)).reshape(-1, width)
    # Every draw's coefficients and warm-start coordinates at once: each is its own draw's
    # arithmetic, so forming them together gives the same values and keeps the host off the path
    # between blocks.
    coefs = pre.affine_coefficients(sigmas)
    coef_blocks, coord_blocks = (
        cp.asarray(a[blocks].swapaxes(1, 2), dtype=cp.float32, order="C")
        for a in (coefs, basis.coefficients(coefs))
    )
    for i, cols in enumerate(blocks):
        start = i * width
        block = cols[: n_draws - start]
        if stage is not None:
            magn_stat[:] = [stage[staged + c] for c in range(width)]
        # Each column's right-hand side and initial guess are the arithmetic a lone draw gets,
        # column by column, so neither depends on which block the draw landed in.
        basis_expand(b_terms, coef_blocks[i], b_blk, stream)
        basis.guess_into(coord_blocks[i], x0_blk, stream)
        _, rels, _ = solver.pcg.solve(
            precond,
            b_blk,
            x_blk,
            solver.tolerance,
            solver.max_iters,
            stream,
            x0_blk,
            pre.terms,
            coefs[cols],
        )
        for c, k in enumerate(block):
            if rels[c] <= solver.tolerance:
                continue
            # Rare extreme draw: the shared preconditioner missed tolerance, so build one matched
            # to this sample and restart from the failed iterate against the draw's own operator,
            # discarding the hierarchy afterwards.
            draw_precond = pre.preconditioner_for(sigmas[k])
            x_draw = cp.ascontiguousarray(x_blk[:, c : c + 1])
            retry_iters, retry_rels, _ = solver.pcg.solve(
                draw_precond,
                cp.ascontiguousarray(b_blk[:, c : c + 1]),
                x_draw,
                solver.tolerance,
                solver.max_iters,
                stream,
                x_draw.astype(cp.float32),
                pre.terms,
                coefs[[k]],
            )
            if not retry_rels[0] <= solver.tolerance:
                raise SolverConvergenceError(int(retry_iters), retry_rels[0], solver.tolerance)
            x_blk[:, c] = x_draw[:, 0]

        if not on_potential:
            reconstruct_e_nodal_block(
                x_blk, ctx.tet_nodes, ctx.g, dadt_shared, e_bufs, magns, stream
            )
        if recovery is not None and rec is not None:
            apply_recovery_into(
                recovery,
                rec,
                elements=None if on_potential else e_bufs,
                potential=x_blk,
                dadt_nodes=dadt_shared if on_potential else None,
                tissues=tissues,
            )

        fields = magn_stat[: len(block)]
        accumulate_moments(fields, mom_idx, start, mean, squares, stream)
        drawn = schedule_dev[start : start + len(block)]
        if stage is not None:
            stage_weights[:, staged : staged + len(block)] = weights[:, drawn]
            staged += len(block)
            if staged + width > stage.shape[0] or i + 1 == len(blocks):
                stage_weights[:, staged:] = 0.0
                _add_coefficients(*stage_weights.shape)(
                    stage,
                    stage_weights,
                    no_index if mom_idx is None else mom_idx,
                    mom_idx is not None,
                    np.int64(n_tet),
                    np.int64(n_mom),
                    map_coef,
                    size=n_mom,
                )
                staged = 0
        if not gm.empty:
            table = gm.summary_table(fields, qs, anchor, [_FOCALITY_FRACTION])
            pct_s[drawn] = table[:, _QUANTILES : _QUANTILES + n_pct]
            foc_s[drawn] = table[:, _QUANTILES + len(qs)]
            cog_s[drawn] = table[:, _CENTER_OF_GRAVITY : _CENTER_OF_GRAVITY + 3]
        if roi_names:
            metrics.roi_means(fields, rois, roi_out[: len(block)])
            roi_s[drawn] = roi_out[: len(block)]

    del b_blk, x0_blk, x_blk, e_bufs, magns, rec, magn_stat
    std = cp.sqrt(squares / max(n_draws - 1, 1))
    floor = 1e-12 * float(mean.max()) if n_mom else 0.0
    cov = cp.where(mean > floor, std / mean, cp.float32(0.0))
    if mom_idx is not None:
        # Elements outside the recovered tissues hold zero, as their fields did.
        full = [cp.zeros(n_tet, dtype=cp.float32) for _ in range(3)]
        for dst, src in zip(full, (mean, std, cov), strict=True):
            dst[mom_idx] = src
        mean, std, cov = full
    maps = None
    if expansion is not None and stage is not None:
        del stage
        involved, first_order = expansion.involved[1:], expansion.first_order[1:]
        n_tissues = involved.shape[1]
        # Elements outside the recovered tissues hold zero, as their fields did.
        new = cp.empty if mom_idx is None else cp.zeros
        first = new((n_tissues, n_tet), dtype=cp.float32)
        total = new((n_tissues, n_tet), dtype=cp.float32)
        _share_kernel(involved.tobytes(), first_order.tobytes(), n_tissues)(
            map_coef,
            no_index if mom_idx is None else mom_idx,
            mom_idx is not None,
            np.int64(n_tet),
            np.int64(n_mom),
            first,
            total,
            size=n_mom,
        )
        del map_coef
        maps = SobolMaps(tuple(pre.perturbed_tags), first, total)

    pct_host = cp.asnumpy(pct_s)
    return ConductivityUQResult(
        mean_magnE=mean,
        std_magnE=std,
        cov_magnE=cov,
        mean_field=None if gm.empty else gm.summarize(mean),
        n_samples=n_draws,
        perturbed_tags=tuple(pre.perturbed_tags),
        sigma_samples=sigmas,
        config=draws.config,
        vols=ctx.vols,
        tet_tags=ctx.tet_tags,
        barycenters_mm=ctx.tet_barycenters_mm,
        placement=placement,
        pose=pose,
        coil_name=coil.name,
        didt=didt,
        recovery=recovery.mode if recovery is not None else "raw",
        percentile_samples=(
            {}
            if gm.empty
            else {f"p{p:g}": pct_host[:, j].copy() for j, p in enumerate(percentiles)}
        ),
        focality_samples=None if gm.empty else cp.asnumpy(foc_s),
        center_of_gravity_samples=None if gm.empty else cp.asnumpy(cog_s),
        roi_samples={name: cp.asnumpy(roi_s[:, j]) for j, name in enumerate(roi_names)},
        sobol_maps=maps,
    )
