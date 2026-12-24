"""Solve placements of a coil for the E-field on the GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired, TypedDict

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs.fem.placement import coil_dadt_block, compute_coil_transform
from cunibs.fem.potential import MAX_BLOCK, solve_potential
from cunibs.fem.recovery import evaluate_field
from cunibs.solver import rhs_operator_apply

if TYPE_CHECKING:
    from cunibs.fem.context import SolverContext
    from cunibs.fem.recovery import RecoveryOperator


def assemble_rhs(ctx: SolverContext, dadt_block: cp.ndarray) -> cp.ndarray:
    """``(n_nodes, k)`` float32 RHS from an interleaved ``(n_nodes, k, 3)`` nodal dA/dt."""
    n, k, _ = dadt_block.shape
    b = cp.empty((n, k), dtype=cp.float32)
    rhs_operator_apply(
        ctx.rhs_indptr, ctx.rhs_op, dadt_block, b, cp.cuda.get_current_stream().ptr
    )
    return b


class PlacementResult(TypedDict):
    """Arrays produced for one placement, plus how its linear solve went.

    ``E``, ``magnE`` and ``E_slots`` are one column of a :class:`~cunibs.fem.FieldBlock`. ``E`` and
    ``v`` are present only when the caller asked for them, and ``E_slots`` when a recovery ran.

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
    vectors: bool = True,
    potential: bool = True,
) -> PlacementResult:
    """Solve one placement and return device arrays plus the host transform.

    The width-1 case of :func:`solve_placements_block`, which has the parameters it shares.
    """
    (result,) = solve_placements_block(
        ctx,
        dip_pos_m,
        dip_moment,
        compute_coil_transform(ctx, center_mm, handle_mm, distance_mm)[None],
        didt,
        recovery=recovery,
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
    vectors: bool = True,
    potential: bool = True,
) -> list[PlacementResult]:
    """Solve up to MAX_BLOCK placements with block kernels end to end.

    ``transforms`` are the placements' ``(k, 4, 4)`` coil-to-head affines in mm:
    :attr:`~cunibs.CoilPose.matrix`, or :func:`~cunibs.fem.compute_coil_transforms` for scalp
    points. All stages that read large placement-independent arrays (tet connectivity, the RHS
    operator, g, the recovery) run once per chunk rather than once per placement, and the linear
    solve shares every stiffness/hierarchy read across the k columns.

    Every chunk width reaches the same arithmetic, so a placement's result does not depend on the
    placements it is solved with.

    ``recovery`` says how the field is reported: see :func:`~cunibs.fem.evaluate_field`.
    ``vectors`` and ``potential`` say whether each result carries ``E`` and ``v``, each of which
    costs an array to write.
    """
    transforms = np.ascontiguousarray(cp.asnumpy(transforms), dtype=np.float64)
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError(
            f"solve_placements_block: transforms must be (k, 4, 4), got {transforms.shape}"
        )
    k = int(transforms.shape[0])
    if not 1 <= k <= MAX_BLOCK:
        raise ValueError(f"solve_placements_block: k={k} is outside [1, MAX_BLOCK={MAX_BLOCK}]")

    # Interleaved, so that a node's k values are one contiguous gather for the RHS operator and for
    # the per-element field, which averages them onto each element as it reconstructs.
    dadt = coil_dadt_block(dip_pos_m, dip_moment, cp.asarray(transforms), didt, ctx.nodes_mm)
    b = assemble_rhs(ctx, dadt)
    x0 = None if ctx.sweep_basis is None else ctx.sweep_basis.seed(b)
    v, telemetry = solve_potential(ctx.solver, b, x0)
    del b, x0
    field = evaluate_field(ctx, v, dadt, recovery, vectors=vectors)
    del dadt

    results: list[PlacementResult] = []
    for i in range(k):
        result: PlacementResult = {
            "transform": transforms[i],
            "magnE": field.magnE[i],
            "iterations": telemetry[i].iterations,
            "relative_residual": telemetry[i].relative_residual,
        }
        if vectors:
            result["E"] = field.E[i]
        if potential:
            result["v"] = cp.ascontiguousarray(v[:, i])
        if recovery is not None:
            result["E_slots"] = field.E_slots[i]
        results.append(result)
    return results
