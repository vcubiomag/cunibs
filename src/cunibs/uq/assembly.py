"""Precompute the per-tissue stiffness components that make each MC sample a cheap value swap.

K is linear in the per-tissue conductivities: ``K(σ).data = K_base.data + Σ_t σ_t·Kt.data`` on a
fixed CSR sparsity pattern. Assembling each tissue's geometric contribution once lets the solver
apply every draw's operator from those parts, with no draw's matrix ever assembled.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs._memory import build_arena
from cunibs.fem.assembly import (
    assemble_stiffness,
    conductivity_per_tet,
    fill_stiffness_values,
    gradient_operator,
    stiffness_pattern,
)
from cunibs.fem.solve import (
    SolverContext,
    apply_operator,
    build_native_vcycle,
)
from cunibs.solver import AffineTerms, NativeVCycle

if TYPE_CHECKING:
    import cupyx.scipy.sparse as csp


@dataclass(eq=False)
class ConductivityUQPrecompute:
    """Reusable state for conductivity UQ on one mesh, amortised across placements/samples.

    The precompute solves on the forward solver: its buffers and stopping rule. What it adds is
    the draws' operator ``A(sigma)`` as ``terms``, so a block of draws is solved without any
    draw's matrix being assembled, and a hierarchy built at the ensemble's centre
    (:attr:`~cunibs.uq.ConductivityDraws.center`), which every draw is preconditioned with.
    """

    perturbed_tags: tuple[int, ...]
    ctx: SolverContext
    terms: AffineTerms  # the parts of A(sigma), base first when there is one
    affine_has_base: bool  # whether terms lead with the fixed base, absent when all vary
    # Per tetrahedron, for the right-hand sides: the term it belongs to and -volume x conductivity,
    # with conductivity one in a varying tissue.
    tet_part: cp.ndarray  # (n_tet,) int8
    neg_vc: cp.ndarray  # (n_tet,) float32
    # The last ensemble centre and its hierarchy, so the placements of one sweep build it once.
    _center: bytes | None = field(default=None, init=False, repr=False)
    _center_precond: NativeVCycle | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def affine_coefficients(self, sigmas: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Host ``(k, n_terms)`` coefficients of the affine operator for draws ``sigmas``."""
        sig = np.asarray(cp.asnumpy(sigmas), dtype=np.float64).reshape(
            -1, len(self.perturbed_tags)
        )
        if not self.affine_has_base:
            return np.ascontiguousarray(sig)
        return np.ascontiguousarray(np.hstack([np.ones((sig.shape[0], 1)), sig]))

    def apply_part(self, x: cp.ndarray, tissue: int | None) -> cp.ndarray:
        """``A_t x`` in fp32 for ``x`` ``(n_nodes, m)``, over one part of the stiffness.

        The part is perturbed tissue ``tissue``, an index into ``perturbed_tags``, at unit
        conductivity, or the fixed base for ``None``.
        """
        if tissue is None and not self.affine_has_base:
            raise ValueError("every tissue is perturbed, so there is no fixed base part")
        term = 0 if tissue is None else tissue + int(self.affine_has_base)
        return apply_operator(self.ctx.solver, x, self.terms, np.eye(self.terms.n_terms)[term])

    def preconditioner_at_center(self, center: npt.NDArray[np.float64]) -> NativeVCycle:
        """The V-cycle every draw of an ensemble centred at ``center`` is preconditioned with.

        The centre is :attr:`~cunibs.uq.ConductivityDraws.center`, which can sit far from the
        nominal conductivities the forward hierarchy was built at. The last one is kept.
        """
        key = np.ascontiguousarray(center, dtype=np.float64).tobytes()
        with self._lock:
            if self._center != key:
                self._center_precond = None
                self._center_precond = self.preconditioner_for(center)
                self._center = key
            assert self._center_precond is not None
            return self._center_precond

    def preconditioner_for(self, sigma: npt.ArrayLike) -> NativeVCycle:
        """Build a V-cycle matched to one conductivity vector.

        A draw the shared preconditioner fails to converge gets one of its own, which is not
        cached: an extreme draw's hierarchy is no better a default for the next draw.
        """
        ctx = self.ctx
        with build_arena():
            cond = conductivity_per_tet(ctx.tet_tags)
            for tag, value in zip(self.perturbed_tags, np.ravel(sigma), strict=True):
                cond[ctx.tet_tags == tag] = value
            g, vols = gradient_operator(ctx.nodes_mm, ctx.tet_nodes)
            a = assemble_stiffness(
                g,
                vols,
                cond,
                int(ctx.n_nodes),
                ctx.tet_nodes,
                (ctx.node2corner_ptr, ctx.node2corner_idx),
            )
            return build_native_vcycle(a.indptr, a.indices, a.data)


def _stiffness_parts(
    ctx: SolverContext, perturbed_tags: tuple[int, ...]
) -> tuple[csp.csr_matrix, cp.ndarray]:
    """The stiffness split by tissue: its pattern, and values ``(1 + P, nnz)``, the base (the
    tissues held fixed, at nominal σ) then each perturbed tissue at unit σ."""
    tets, ptr, idx = ctx.tet_nodes, ctx.node2corner_ptr, ctx.node2corner_idx
    g, vols = gradient_operator(ctx.nodes_mm, tets)
    pattern = stiffness_pattern(tets, int(ctx.n_nodes), ptr, idx)

    # Every component is assembled over the whole mesh with zero conductivity outside its own
    # tets, which gives them all the one pattern.
    parts = cp.empty((1 + len(perturbed_tags), pattern.nnz), dtype=cp.float32)
    fixed = conductivity_per_tet(ctx.tet_tags)
    fixed[cp.isin(ctx.tet_tags, cp.asarray(perturbed_tags))] = 0.0
    conds = [fixed, *((ctx.tet_tags == tag).astype(cp.float64) for tag in perturbed_tags)]
    for i, cond in enumerate(conds):
        fill_stiffness_values(pattern, g, vols, cond, tets, ptr, idx)
        parts[i] = pattern.data
    return pattern, parts


def build_conductivity_uq_precompute(
    ctx: SolverContext, perturbed_tags: tuple[int, ...]
) -> ConductivityUQPrecompute:
    """Assemble the per-tissue stiffness components as the terms of an affine operator."""
    with build_arena():
        pattern, parts = _stiffness_parts(ctx, perturbed_tags)
        # The base is a part whose coefficient is always 1, and is left out when nothing is held
        # fixed. It is row 0, so the parts handed over are one contiguous block either way.
        has_base = bool(cp.any(parts[0]))
        terms = AffineTerms(
            pattern.indptr,
            pattern.indices,
            parts if has_base else parts[1:],
            cp.cuda.get_current_stream().ptr,
        )

    tet_part = cp.zeros(ctx.tet_tags.shape, dtype=cp.int8)
    cond = conductivity_per_tet(ctx.tet_tags).astype(cp.float32)
    for t, tag in enumerate(perturbed_tags):
        tet_part[ctx.tet_tags == tag] = t + has_base
        cond[ctx.tet_tags == tag] = 1.0
    return ConductivityUQPrecompute(
        perturbed_tags=perturbed_tags,
        ctx=ctx,
        terms=terms,
        affine_has_base=has_base,
        tet_part=tet_part,
        neg_vc=cp.ascontiguousarray(-(ctx.vols * cond)),
    )
