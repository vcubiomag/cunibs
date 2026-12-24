"""GPU P1 FEM backend for the TMS E-field (cupy + custom CUDA kernels)."""

from cunibs.fem.assembly import TISSUE_CONDUCTIVITY
from cunibs.fem.context import SolverContext, build_context
from cunibs.fem.placement import (
    coil_dadt_at_nodes,
    coil_dadt_block,
    compute_coil_transform,
    compute_coil_transforms,
)
from cunibs.fem.potential import (
    MAX_BLOCK,
    ColumnTelemetry,
    SolverConvergenceError,
    solve_potential,
)
from cunibs.fem.recovery import (
    RECOVERY_MODES,
    FieldBlock,
    Recovery,
    RecoveryOperator,
    ensure_recovery,
    evaluate_field,
    outer_boundary_nodes,
    validate_recovery,
)
from cunibs.fem.solve import PlacementResult, solve_placement, solve_placements_block
from cunibs.fem.sweep import ensure_sweep_basis

__all__ = [
    "MAX_BLOCK",
    "RECOVERY_MODES",
    "TISSUE_CONDUCTIVITY",
    "ColumnTelemetry",
    "FieldBlock",
    "PlacementResult",
    "Recovery",
    "RecoveryOperator",
    "SolverContext",
    "SolverConvergenceError",
    "build_context",
    "coil_dadt_at_nodes",
    "coil_dadt_block",
    "compute_coil_transform",
    "compute_coil_transforms",
    "ensure_recovery",
    "ensure_sweep_basis",
    "evaluate_field",
    "outer_boundary_nodes",
    "solve_placement",
    "solve_placements_block",
    "solve_potential",
    "validate_recovery",
]
