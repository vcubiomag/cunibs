"""The Monte Carlo conductivity-UQ sampling loop."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs import metrics
from cunibs._common import NO_ROIS
from cunibs.adm.target import check_elements
from cunibs.fem.placement import coil_dadt_at_nodes
from cunibs.fem.recovery import RecoveredField, RecoveryOperator, apply_recovery_into
from cunibs.fem.solve import (
    MAX_BLOCK,
    SolverConvergenceError,
    _check_operator,
    _pad_block,
)
from cunibs.placement.pose import CoilPose
from cunibs.solver import (
    dadt_node_to_element,
    draw_stats,
    draw_stats_work_size,
    gram,
    gram_work_size,
    reconstruct_e_nodal_block,
    rhs_assemble_parts,
    row_dot_f32,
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
# guess that CG then refines to the solver's tolerance anyway, so its accuracy sets the rate and never
# the answer.
_SENSITIVITY_TOL = 1e-3

# Second-order sensitivities kept in the warm-start basis: two block solves. The strongest pairs
# carry nearly all of what the full set would take off a draw's iterations, for a third of the
# setup.
_SECOND_ORDER_PAIRS = 16

# Relative eigenvalue below which a basis direction counts as dependent on the others and is
# dropped, in the ensemble-centre energy norm.
_BASIS_RTOL = 1e-12


# The per-draw percentiles of gray-matter |E| a run records by default: the focality anchor, which
# SimNIBS also reports as its robust peak.
# The per-draw statistics probe at most 16 quantiles, one of which may be the focality anchor.
_MAX_PERCENTILES = 15
# Per-draw focality is the volume at or above this fraction of the 99.9th percentile, and the
# per-draw centre of gravity is that volume's, as in the region summary.
_FOCALITY_FRACTION = metrics.CENTER_OF_GRAVITY_FRACTION

# The per-tetrahedron moments of |E| from the running sums, in one pass and straight to float32,
# each step rounded on its own so that no contraction moves a digit.
_moments = cp.ElementwiseKernel(
    "float64 s, float64 q, float64 n, float64 dof, float64 floor",
    "float32 mean_out, float32 std_out, float32 cov_out",
    """
    const double mean = __ddiv_rn(s, n);
    const double var = __ddiv_rn(__dsub_rn(q, __ddiv_rn(__dmul_rn(s, s), n)), dof);
    const double sd = sqrt(var < 0.0 ? 0.0 : var);
    mean_out = (float)mean;
    std_out = (float)sd;
    cov_out = (float)(mean > floor ? __ddiv_rn(sd, mean) : 0.0);
    """,
    "cunibs_uq_moments",
)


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


# Column c of the block's right-hand side, b(sigma_c) = b_base + sum_t sigma_ct b_t, on the reduced
# rows. Each entry sums its terms in tissue order on its own, so a draw's right-hand side does not
# depend on the block it lands in.
_rhs_block = cp.ElementwiseKernel(
    "raw float32 b_base, raw float32 b_tissue, raw int32 idx, raw float32 sigma, int32 p, "
    "int64 n_nodes, int32 width",
    "float64 b",
    """
    const long long row = i / width;
    const int c = (int)(i - row * width);
    const long long node = idx[row];
    float s = 0.f;
    for (int t = 0; t < p; ++t) s = fmaf(sigma[c * p + t], b_tissue[t * n_nodes + node], s);
    b = (double)(b_base[node] + s);
    """,
    "cunibs_uq_rhs_block",
)


def _rhs_into(
    out: cp.ndarray,
    b_base: cp.ndarray,
    b_tissue: cp.ndarray,
    idx: cp.ndarray,
    sigma: cp.ndarray,
) -> None:
    """``out`` (n_red, k) = the right-hand sides at the k rows of float32 ``sigma``."""
    p, n_nodes = int(b_tissue.shape[0]), int(b_tissue.shape[1])
    _rhs_block(
        b_base, b_tissue, idx, cp.ascontiguousarray(sigma), p, n_nodes, int(out.shape[1]), out
    )


def _gram(
    v: cp.ndarray, pieces: list[tuple[cp.ndarray, bool]], *, upper: bool = False
) -> np.ndarray:
    """``v^T w`` on the host for a tall, narrow ``v``, with ``w`` given as column pieces in order.

    Each piece is ``(array, transposed)``: an ``(n, k)`` array, or a ``(k, n)`` one whose rows are
    w's columns. With ``upper`` (w as wide as v) only the upper triangle is summed and mirrored.
    """
    m = int(v.shape[1])
    k = sum(int(a.shape[0] if t else a.shape[1]) for a, t in pieces)
    out = cp.empty((m, k), dtype=cp.float64)
    work = cp.empty(gram_work_size(m, k), dtype=cp.float64)
    gram(
        v,
        [cp.ascontiguousarray(a) for a, _ in pieces],
        [t for _, t in pieces],
        upper,
        work,
        out,
        cp.cuda.get_current_stream().ptr,
    )
    return cp.asnumpy(out)


# Row j of the second-order right-hand sides, -(A_s dx/ds_t + A_t dx/ds_s) for the pair
# (s_j, t_j), read from the stacked first-order products a[s] = A_s dx/ds, (P, n, P). Each pair's
# right-hand side is one contiguous row, so its norm is a contiguous reduction.
_second_order_rhs = cp.ElementwiseKernel(
    "raw float64 a, raw int32 s, raw int32 t, int64 n, int32 p",
    "float64 out",
    """
    const int j = (int)(i / n);
    const long long row = i - (long long)j * n;
    out = -(a[((long long)s[j] * n + row) * p + t[j]] + a[((long long)t[j] * n + row) * p + s[j]]);
    """,
    "cunibs_uq_second_order_rhs",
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
    ctx: SolverContext, pre: ConductivityUQPrecompute, dadt_elm: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """Per-tissue RHS decomposition for one placement.

    The RHS is linear in σ exactly like the matrix: ``b(σ) = b_base + Σ_t σ_t·b_t``, where ``b_t``
    is the RHS assembled from tissue ``t``'s elements alone. All ``P+1`` vectors come from one pass
    over the mesh, and a draw's RHS is then a small combination of them.
    """
    p = len(pre.perturbed_tags)
    parts = cp.empty((p + 1, ctx.n_nodes), dtype=cp.float32)
    rhs_assemble_parts(
        dadt_elm,
        ctx.g,
        pre.neg_vc,
        pre.tet_part,
        ctx.node2corner_ptr,
        ctx.node2corner_idx,
        parts,
        cp.cuda.get_current_stream().ptr,
    )
    return parts[p], parts[:p]


def _fixed_point_volumes(vols: cp.ndarray) -> tuple[cp.ndarray, int, float]:
    """A region's volumes as integers, their exact total, and the integers per m^3.

    The scale keeps the total below 2^62, so every partial sum of them is exact and its double is
    within a part in 2^52 of it.
    """
    scale = 2.0**61 / float(vols.sum())
    wq = cp.floor(vols * scale).astype(cp.uint64)
    return wq, int(wq.sum()), scale


def _solve_columns(
    pre: ConductivityUQPrecompute,
    precond: NativeVCycle,
    rhs: cp.ndarray,
    coef: np.ndarray,
    tolerance: float,
    stream: int,
    width: int,
) -> cp.ndarray:
    """Solve ``A(sigma) x = rhs`` for each column of ``rhs``, in block widths.

    ``coef`` is the one draw's affine coefficients every column shares. The columns are
    independent, so they go through the block solver purely to share the operator and hierarchy
    reads.
    """
    n, k = rhs.shape
    out = cp.empty((n, k), dtype=cp.float64)
    for start in range(0, k, width):
        columns = min(width, k - start)
        b = _pad_block(cp.ascontiguousarray(rhs[:, start : start + columns]), columns)
        x = cp.empty_like(b)
        rows = np.ascontiguousarray(np.broadcast_to(coef, (b.shape[1], coef.shape[0])))
        pre.solver.pcg.solve_affine_block(
            precond, pre.terms, b, x, rows, tolerance, pre.solver.max_iters, stream
        )
        out[:, start : start + columns] = x[:, :columns]
    return out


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
    ensemble centre c (``draws.center``), its first derivatives and the strongest
    second derivatives:

        A_c dx/ds_t = b_t - A_t x_c,
        A_c d2x/ds_s ds_t = -(A_s dx/ds_t + A_t dx/ds_s),

    and a draw's guess is the Galerkin solution in that span with the draw's own operator,
    ``x0 = V y``, ``(V^T A(sigma) V) y = V^T b(sigma)``, which is the A(sigma)-best point of the span.
    Both reduced quantities are affine in sigma too, so ``V^T A_t V`` and ``V^T b_t`` are formed once
    and a draw costs an m-by-m solve. The second derivatives kept are those with the largest
    ``std(s_s) std(s_t) |rhs|``, weighted by how often the pair appears in the Taylor series.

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
        b_base: cp.ndarray,
        b_tissue: cp.ndarray,
        x_center: cp.ndarray,
        coef_center: np.ndarray,
        std: np.ndarray,
        stream: int,
        solve_width: int = MAX_BLOCK,
    ) -> None:
        idx = pre.idx
        p = len(pre.perturbed_tags)
        # A_t x_c and b_t on the reduced rows, one contiguous row per tissue.
        ax = cp.stack([pre.apply_part(x_center, t) for t in range(p)])
        bt = b_tissue[:, idx].astype(cp.float64)
        rhs1 = cp.ascontiguousarray((bt - ax).T)
        sens = _solve_columns(
            pre, precond, rhs1, coef_center, _SENSITIVITY_TOL, stream, solve_width
        )
        del rhs1
        a_sens = cp.stack([pre.apply_part(sens, t) for t in range(p)])  # (P, n, P)
        n = int(sens.shape[0])

        pairs = [(s, t) for s in range(p) for t in range(s, p)]
        pair_s = cp.asarray([s for s, _ in pairs], dtype=cp.int32)
        pair_t = cp.asarray([t for _, t in pairs], dtype=cp.int32)
        rhs_all = cp.empty((len(pairs), n), dtype=cp.float64)
        _second_order_rhs(a_sens, pair_s, pair_t, n, p, rhs_all)
        weight = np.array([(1.0 if s != t else 0.5) * std[s] * std[t] for s, t in pairs])
        score = weight * cp.asnumpy(cp.linalg.norm(rhs_all, axis=1))
        keep = np.sort(np.argsort(-score, kind="stable")[:_SECOND_ORDER_PAIRS])
        rhs2 = cp.ascontiguousarray(rhs_all[cp.asarray(keep)].T)
        del rhs_all
        sens2 = _solve_columns(
            pre, precond, rhs2, coef_center, _SENSITIVITY_TOL, stream, solve_width
        )
        del rhs2
        m = 1 + p + int(sens2.shape[1])
        v = cp.empty((n, m), dtype=cp.float64)
        v[:, 0] = x_center
        v[:, 1 : 1 + p] = sens
        v[:, 1 + p :] = sens2
        del sens

        # V^T A_t V per tissue, symmetric, from its columns as they come: A_t x_c and A_t dx/ds are
        # already to hand from the right-hand sides, and only the second-order columns need a
        # product of their own.
        e_tissue = [
            _gram(
                v,
                [(ax[t : t + 1], True), (a_sens[t], False), (pre.apply_part(sens2, t), False)],
                upper=True,
            )
            for t in range(p)
        ]
        del ax, a_sens, sens2
        e_terms = np.stack(e_tissue)
        if pre.affine_has_base:
            base = _gram(v, [(pre.apply_part(v, None), False)], upper=True)
            e_terms = np.concatenate([base[None], e_terms])
        b_base_red = b_base[idx].astype(cp.float64)[None]
        b_terms = _gram(v, [(b_base_red, True), (bt, True)]).T  # (1 + P, m)
        del bt, b_base_red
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
        self._b_terms = (b_terms if pre.affine_has_base else b_terms[1:]) @ tr
        # The guess is V (tr y): tr goes onto each draw's coordinates rather than onto V.
        self._tr = tr
        # The guess only seeds the solve, so it is formed in fp32.
        self._v = v.astype(cp.float32)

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
        """``out[:, c] = V y[c]`` for the k rows of ``y``."""
        row_dot_f32(self._v, cp.ascontiguousarray(y, dtype=cp.float32), out, stream)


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
        check_elements(roi, int(ctx.tet_tags.shape[0]))
    sigmas_host = draws.sigma
    expansion = None
    if sobol_maps:
        if draws.config is None:
            raise ValueError(
                "Sobol maps need draws from a ConductivityUQConfig, whose tissues are "
                "independent; these draws were supplied directly."
            )
        expansion = map_expansion(draws.config.prior, draws.tags, sigmas_host)
    sigmas = cp.asarray(sigmas_host)
    sig_f32 = sigmas.astype(cp.float32)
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
    b_base, b_tissue = _placement_rhs(ctx, pre, _dadt_node_to_elm(dadt_nodes, ctx.tet_nodes))

    # Every draw solves against the hierarchy at the ensemble centre; a draw that misses
    # tolerance builds a matched one for itself (``pre.preconditioner_for``) and throws it away.
    center = draws.center
    pcg = pre.solver.pcg
    precond = pre.preconditioner_at_center(center)

    n_tet = int(ctx.tet_nodes.shape[0])
    n_red = int(pre.idx.shape[0])
    stream = cp.cuda.get_current_stream().ptr

    # The solution at the ensemble centre is the reduced basis's first direction. Solves measure
    # convergence against ‖b‖, not the initial residual, so a warm-started draw still meets the same
    # accuracy criterion.
    coef_center = pre.affine_coefficients(center[None])[0]
    b_center = cp.empty((n_red, 1), dtype=cp.float64)
    _rhs_into(b_center, b_base, b_tissue, pre.idx, cp.asarray(center[None], dtype=cp.float32))
    x_center = _solve_columns(
        pre, precond, b_center, coef_center, pre.solver.tolerance, stream, 1
    )[:, 0]
    del b_center
    basis = _ReducedBasis(
        pre, precond, b_base, b_tissue, x_center, coef_center, draws.spread, stream, width
    )
    del x_center

    # Draws are solved width at a time as columns of one affine block solve: column c's matrix
    # is A(sigma_c), applied from the per-tissue parts without ever being assembled, and every
    # part's read is shared across the block. A short last block repeats its final draw, which
    # costs a column and changes nothing, since columns are independent and the repeat is never
    # read back. The loop's buffers are allocated after the basis, whose build is the larger
    # peak, and rewritten in place per block. Each block's guess goes into x_blk, which the solve
    # takes as its start before it writes the answer there.
    b_blk = cp.empty((n_red, width), dtype=cp.float64)
    x_blk = cp.empty((n_red, width), dtype=cp.float64)
    v_blk = cp.zeros((ctx.n_nodes, width), dtype=cp.float64)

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
    sum_e = cp.zeros(n_mom, dtype=cp.float64)
    sumsq_e = cp.zeros(n_mom, dtype=cp.float64)
    staged = 0
    if expansion is not None and stage is not None:
        # The constant term carries no variance, so the maps keep no coefficient for it.
        weights = cp.asarray(expansion.weights[1:], dtype=cp.float32)
        map_coef = cp.zeros((weights.shape[0], n_mom), dtype=cp.float32)
        stage_weights = cp.empty((weights.shape[0], stage.shape[0]), dtype=cp.float32)
        no_index = cp.empty(0, dtype=cp.int32)
    position = cp.full(n_tet, -1, dtype=cp.int32)
    position[gm.index] = cp.arange(int(gm.index.shape[0]), dtype=cp.int32)
    gm_pos = position if mom_idx is None else position[mom_idx]
    del position
    wq, total_wq, scale = (
        _fixed_point_volumes(gm.vols)
        if not gm.empty
        else (
            cp.empty(0, dtype=cp.uint64),
            0,
            1.0,
        )
    )
    stats = cp.empty((width, n_pct + 4), dtype=cp.float64)
    stats_work = cp.empty(
        draw_stats_work_size(width, len(qs), int(gm.index.shape[0])), dtype=cp.uint8
    )
    rois = metrics.pack_rois(record_rois)
    roi_names = rois.names
    roi_out = cp.empty((width, len(roi_names)), dtype=cp.float64)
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
    log_ratio = cp.log(sigmas / cp.asarray(center)[None, :])
    if not pre.affine_has_base:
        log_ratio = log_ratio - log_ratio.mean(axis=1, keepdims=True)
    log_dist = cp.asnumpy(cp.sqrt((log_ratio**2).sum(axis=1)))
    del log_ratio
    schedule = np.argsort(log_dist, kind="stable").tolist()
    schedule_dev = cp.asarray(schedule)
    # Every draw's warm-start coordinates at once: each is its own draw's arithmetic, so forming
    # them together gives the same values and keeps the host off the path between blocks.
    coords = cp.asarray(
        basis.coefficients(pre.affine_coefficients(sigmas_host)), dtype=cp.float32
    )
    for start in range(0, n_draws, width):
        block = schedule[start : start + width]
        if stage is not None:
            magn_stat[:] = [stage[staged + c] for c in range(width)]
        cols = block + [block[-1]] * (width - len(block))
        # Each column's right-hand side and initial guess are the arithmetic a lone draw gets,
        # column by column, so neither depends on which block the draw landed in.
        _rhs_into(b_blk, b_base, b_tissue, pre.idx, sig_f32[cp.asarray(cols)])
        coef = pre.affine_coefficients(sigmas_host[cols])
        basis.guess_into(coords[cp.asarray(cols)], x_blk, stream)
        _, rels, _ = pcg.solve_affine_block(
            precond,
            pre.terms,
            b_blk,
            x_blk,
            coef,
            pre.solver.tolerance,
            pre.solver.max_iters,
            stream,
            x_blk,
        )
        for c, k in enumerate(block):
            if rels[c] <= pre.solver.tolerance:
                continue
            # Rare extreme draw: the shared preconditioner missed tolerance, so build one matched
            # to this sample and restart from the failed iterate against the draw's own operator,
            # discarding the hierarchy afterwards.
            draw_precond = pre.preconditioner_for(sigmas_host[k])
            b_red = cp.ascontiguousarray(b_blk[:, c : c + 1])
            x_red = cp.ascontiguousarray(x_blk[:, c : c + 1])
            retry_iters, retry_rels, _ = pcg.solve_affine_block(
                draw_precond,
                pre.terms,
                b_red,
                x_red,
                pre.affine_coefficients(sigmas_host[k : k + 1]),
                pre.solver.tolerance,
                pre.solver.max_iters,
                stream,
                x_red,
            )
            if not retry_rels[0] <= pre.solver.tolerance:
                raise SolverConvergenceError(
                    int(retry_iters), retry_rels[0], pre.solver.tolerance
                )
            x_blk[:, c] = x_red[:, 0]

        v_blk[pre.idx] = x_blk
        if not on_potential:
            reconstruct_e_nodal_block(
                v_blk, ctx.tet_nodes, ctx.g, dadt_shared, e_bufs, magns, stream
            )
        if recovery is not None and rec is not None:
            apply_recovery_into(
                recovery,
                rec,
                elements=None if on_potential else e_bufs,
                potential=v_blk,
                dadt_nodes=dadt_shared if on_potential else None,
                tissues=tissues,
            )

        # The block's moments and per-draw statistics in three passes over its fields, all on
        # the device.
        fields = magn_stat[: len(block)]
        out = stats[: len(block)]
        draw_stats(
            fields,
            mom_idx,
            gm_pos,
            sum_e,
            sumsq_e,
            gm.index,
            wq,
            gm.vols,
            gm.barycenters_mm,
            total_wq,
            scale,
            list(qs),
            n_pct,
            anchor,
            _FOCALITY_FRACTION,
            stats_work,
            out,
            stream,
        )
        drawn = schedule_dev[start : start + len(block)]
        if stage is not None:
            stage_weights[:, staged : staged + len(block)] = weights[:, drawn]
            staged += len(block)
            if staged + width > stage.shape[0] or start + width >= n_draws:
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
            pct_s[drawn] = out[:, :n_pct]
            foc_s[drawn] = out[:, n_pct]
            cog_s[drawn] = out[:, n_pct + 1 :]
        if roi_names:
            metrics.roi_means(fields, rois, roi_out[: len(block)])
            roi_s[drawn] = roi_out[: len(block)]

    del b_blk, x_blk, v_blk, e_bufs, magns, rec, magn_stat
    # max(sum_e / n) is max(sum_e) / n exactly: dividing by a positive n rounds monotonically.
    floor = 1e-12 * (float(sum_e.max()) / n_draws) if n_mom else 0.0
    moments = [cp.empty(n_mom, dtype=cp.float32) for _ in range(3)]
    _moments(sum_e, sumsq_e, float(n_draws), float(max(n_draws - 1, 1)), floor, *moments)
    if mom_idx is not None:
        # Elements outside the recovered tissues hold zero, as their fields did.
        full = [cp.zeros(n_tet, dtype=cp.float32) for _ in range(3)]
        for dst, src in zip(full, moments, strict=True):
            dst[mom_idx] = src
        moments = full
    mean, std, cov = moments
    del moments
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
        sigma_samples=sigmas_host,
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
