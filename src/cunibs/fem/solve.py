"""Solve placements of a coil for the E-field on the GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired, TypedDict

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs.fem.placement import coil_dadt_block, compute_coil_transform
from cunibs.fem.potential import MAX_BLOCK, solve_potential
from cunibs.fem.recovery import RecoveredField, RecoveryOperator, apply_recovery_into
from cunibs.solver import reconstruct, rhs_operator_apply

if TYPE_CHECKING:
    from collections.abc import Collection

    from cunibs.fem.context import SolverContext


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


def check_operator(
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
    :func:`check_operator` for why this layer will not build one. ``nodal`` additionally keeps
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
    for the raw per-tetrahedron field; see :func:`check_operator` for why this layer will not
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
    check_operator(ctx, recovery, nodal, "solve_placements_block")
    if not 1 <= k <= MAX_BLOCK:
        raise ValueError(f"solve_placements_block: k={k} is outside [1, MAX_BLOCK={MAX_BLOCK}]")
    on_potential = recovery is not None and recovery.on_potential
    stream = cp.cuda.get_current_stream().ptr
    n_tet = int(ctx.tet_nodes.shape[0])

    device_transforms = cp.asarray(transforms)

    # Staged interleaved, so that a node's k values are one contiguous gather for the RHS operator
    # and for the per-element field, which averages them onto each element as it reconstructs.
    dadt_block = coil_dadt_block(dip_pos_m, dip_moment, device_transforms, didt, ctx.nodes_mm)

    b = assemble_rhs(ctx, dadt_block)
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
        reconstruct(v_block, ctx.tet_nodes, ctx.g, dadt_block, es, magns, stream)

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
