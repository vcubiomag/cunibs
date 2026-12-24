"""Specify a cortical target for reciprocity-based E-field evaluation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs._common import as_point
from cunibs.fem.context import context_of
from cunibs.metrics import Region, region_mask
from cunibs.solver import roi_means

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from cunibs.fem.context import SolverContext
    from cunibs.simulation import Subject

# Offset past which resolve_target warns that the point lies outside its region. A scalp
# coordinate lands 10-20 mm from gray matter.
FAR_FROM_REGION_MM = 5.0


@dataclass(frozen=True, init=False, eq=False)
class Target:
    """Define the cortical target of a reciprocity solve.

    ``position_mm`` is the target location. ``direction`` fixes the E-field component of interest;
    ``None`` requests the direction-free magnitude (three adjoint solves). ``region`` restricts the
    target to a tissue type. ``radius_mm`` averages the functional over all region elements whose
    barycentre lies within the ball; ``0`` selects the single nearest element.

    The functional is linear in the field: the volume-weighted ROI mean of the raw per-element
    ``E``, then its component along ``direction``, or its norm for a magnitude target.
    """

    position_mm: npt.NDArray[np.float64]
    direction: npt.NDArray[np.float64] | None
    region: Region
    radius_mm: float

    def __init__(
        self,
        position_mm: npt.ArrayLike,
        direction: npt.ArrayLike | None = None,
        *,
        region: Region = "gray_matter",
        radius_mm: float = 0.0,
    ) -> None:
        position = as_point(position_mm)
        if not np.isfinite(position).all():
            raise ValueError("position_mm must be finite.")
        if not (np.isfinite(radius_mm) and radius_mm >= 0.0):
            raise ValueError(f"radius_mm must be non-negative and finite, got {radius_mm!r}.")
        object.__setattr__(self, "position_mm", position)
        if direction is None:
            object.__setattr__(self, "direction", None)
        else:
            d = as_point(direction)
            n = float(np.linalg.norm(d))
            if n == 0.0 or not np.isfinite(n):
                raise ValueError("direction must be finite and non-zero.")
            object.__setattr__(self, "direction", d / n)
        object.__setattr__(self, "region", region)
        object.__setattr__(self, "radius_mm", float(radius_mm))


@dataclass(eq=False)
class ResolvedTarget:
    """Target reduced to weighted mesh elements and the adjoint directions."""

    elem_idx: cp.ndarray  # (K,) int32 element indices in the ROI
    weights: cp.ndarray  # (K,) float64, sum to 1 (volume-weighted ROI average)
    directions: cp.ndarray  # (D, 3) float64 orthonormal adjoint directions
    magnitude: bool  # True when directions are the canonical basis for |E|
    barycenter_mm: cp.ndarray  # (3,) float64 ROI centroid
    # How far the requested position lies outside the region, in mm: outside the ball about the
    # nearest element's barycentre that holds the element.
    offset_mm: float = 0.0


def check_target(target: ResolvedTarget, n_elements: int) -> None:
    """Reject a target the kernels cannot read: one resolved on another subject can name elements
    past the mesh, and one built by hand can hold no elements or a block of directions no solve
    takes."""
    if not isinstance(target, ResolvedTarget):
        raise TypeError(
            f"Expected a region resolved on the subject, got {type(target).__name__}; resolve "
            "it with Subject.roi or cunibs.adm.resolve_target."
        )
    idx = target.elem_idx
    if idx.size == 0 or target.weights.shape != idx.shape:
        raise ValueError(
            f"A target needs at least one element and a weight for each, got {idx.size} "
            f"elements and {target.weights.size} weights."
        )
    shape = target.directions.shape
    if shape not in ((1, 3), (3, 3)):
        raise ValueError(f"A target's directions must be (1, 3) or (3, 3), got {shape}.")
    if not (int(idx.min()) >= 0 and int(idx.max()) < n_elements):
        raise ValueError(
            f"The target names elements outside this mesh's {n_elements}; "
            "was it resolved on another subject?"
        )


class RoiSet:
    """Named ROIs on a mesh of ``n_elements``, packed so that one pass takes a field's mean over
    each."""

    def __init__(self, rois: Mapping[str, ResolvedTarget], n_elements: int) -> None:
        targets = list(rois.values())
        for target in targets:
            check_target(target, n_elements)
        self.names = tuple(rois)
        if targets:
            sizes = [int(t.elem_idx.shape[0]) for t in targets]
            self._ptr = cp.asarray(np.cumsum([0, *sizes]), dtype=cp.int32)
            self._elem = cp.concatenate([t.elem_idx for t in targets], dtype=cp.int32)
            self._weight = cp.concatenate([t.weights for t in targets], dtype=cp.float32)

    def means(self, fields: Sequence[cp.ndarray]) -> cp.ndarray:
        """Each fp32 field's volume-weighted mean over each ROI, ``(len(fields), n_roi)`` fp32.

        Every mean is summed in a fixed order, so it does not depend on the fields it shares the
        call with.
        """
        out = cp.empty((len(fields), len(self.names)), dtype=cp.float32)
        if self.names:
            stream = cp.cuda.get_current_stream().ptr
            roi_means(fields, self._ptr, self._elem, self._weight, out, stream)
        return out


def resolve_target(
    subject: Subject | SolverContext, target: Target | ResolvedTarget
) -> ResolvedTarget:
    """Map a :class:`Target` to ROI elements, weights, and adjoint directions.

    A :class:`ResolvedTarget` is returned as it is, so anything that takes a target takes either.
    When no region element lies within ``radius_mm`` the ROI falls back to the nearest one, and
    ``offset_mm`` on the result says how far away that was. Past :data:`FAR_FROM_REGION_MM` it
    also warns, because the point was then most likely given in the wrong frame or region.
    """
    ctx = context_of(subject)
    if isinstance(target, ResolvedTarget):
        check_target(target, int(ctx.tet_nodes.shape[0]))
        return target
    barys = ctx.tet_barycenters_mm
    region_ids = cp.flatnonzero(region_mask(ctx.tet_tags, target.region)).astype(cp.int32)
    if region_ids.shape[0] == 0:
        raise ValueError(f"Region {target.region!r} contains no elements.")

    x2, y2, z2 = cp.square(barys[region_ids] - cp.asarray(target.position_mm)).T
    d2 = x2 + y2 + z2
    at = cp.argmin(d2)
    nearest = region_ids[at]
    sel = nearest[None]
    if target.radius_mm > 0.0:
        within = region_ids[d2 <= target.radius_mm**2]
        if within.size:
            sel = within
    corners = ctx.nodes_mm[ctx.tet_nodes[nearest]] - barys[nearest]
    reach_mm = cp.linalg.norm(corners, axis=1).max()
    offset_mm = max(float(cp.sqrt(d2[at]) - reach_mm), 0.0)
    if offset_mm > FAR_FROM_REGION_MM:
        warnings.warn(
            f"The target at {np.array2string(target.position_mm, precision=1)} mm lies "
            f"{offset_mm:.1f} mm outside {target.region}, so the ROI is the nearest "
            f"{target.region} instead. Check that the point is in mesh coordinates and that the "
            "region is the tissue it lies in.",
            stacklevel=2,
        )

    vols = ctx.vols[sel].astype(cp.float64)
    weights = vols / vols.sum()
    centroid = (weights[:, None] * barys[sel]).sum(0)

    if target.direction is None:
        directions = cp.eye(3, dtype=cp.float64)
        magnitude = True
    else:
        directions = cp.asarray(target.direction, dtype=cp.float64)[None]
        magnitude = False

    return ResolvedTarget(
        elem_idx=cp.ascontiguousarray(sel),
        weights=cp.ascontiguousarray(weights),
        directions=cp.ascontiguousarray(directions),
        magnitude=magnitude,
        barycenter_mm=centroid,
        offset_mm=offset_mm,
    )
