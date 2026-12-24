"""Reciprocity-based TMS coil-placement evaluation.

A few one-time adjoint solves, reusing the forward AMG hierarchy, turn a target into weights on the
head's nodes. The target E-field of any placement of any coil is then a sum over its dipoles.
"""

from cunibs.adm.optimize import OptimizeResult, optimize, optimize_placement
from cunibs.adm.reciprocity import (
    ReciprocityField,
    build_reciprocity,
    evaluate,
    evaluate_frames,
)
from cunibs.adm.target import ResolvedTarget, Target, resolve_target

__all__ = [
    "OptimizeResult",
    "ReciprocityField",
    "ResolvedTarget",
    "Target",
    "build_reciprocity",
    "evaluate",
    "evaluate_frames",
    "optimize",
    "optimize_placement",
    "resolve_target",
]
