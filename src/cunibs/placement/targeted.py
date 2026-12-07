"""The strongest coil pose resting on the scalp for a cortical target."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from cunibs.adm.target import ResolvedTarget, Target, resolve_target
from cunibs.placement.pose import DEFAULT_CLEARANCE_MM, DEFAULT_MAX_TILT_DEG, CoilPose

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.placement.search import ContactSearch
    from cunibs.simulation import Subject


@dataclass(frozen=True, eq=False)
class TargetedPlacement:
    """The pose a targeted search settled on, and how good it is.

    ``pose`` rests on the scalp at the search's clearance and carries its exact clearance and its
    tilt from the scalp normal. ``E`` is the target functional at that pose in V/m at the
    search's ``didt``: one component per adjoint direction, ``(1,)`` for a directional target and
    ``(3,)`` for a magnitude target. ``objective`` is what the search maximised, the component
    along the target direction or the magnitude.

    ``search`` is the raw :class:`~cunibs.placement.search.ContactSearch`: every run's best pose,
    how many runs agree with the returned one, the surrogate objective, the window and the stage
    timings.
    """

    pose: CoilPose
    objective: float
    E: npt.NDArray[np.float64]
    target: ResolvedTarget
    didt: float
    search: ContactSearch


def target_coil(
    subject: Subject,
    coil: Coil,
    target: Target | ResolvedTarget | npt.ArrayLike,
    *,
    clearance_mm: float = DEFAULT_CLEARANCE_MM,
    radius_mm: float = 25.0,
    max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
    didt: float = 1e6,
    **search_options: Any,
) -> TargetedPlacement:
    """Run :func:`~cunibs.placement.search.search_contact` and wrap its best pose."""
    from cunibs.placement.search import search_contact

    if not isinstance(target, Target | ResolvedTarget):
        target = Target(target)
    roi = resolve_target(subject, target)
    result = search_contact(
        subject,
        coil,
        roi,
        clearance_mm=clearance_mm,
        radius_mm=radius_mm,
        max_tilt_deg=max_tilt_deg,
        didt=didt,
        **search_options,
    )
    a, b = (float(x) for x in result.params[3:5])
    pose = CoilPose._placed(
        result.pose,
        result.clearance_mm,
        math.degrees(math.hypot(a, b)),
        certified=(coil, subject.context),
    )
    return TargetedPlacement(
        pose=pose,
        objective=float(result.objective),
        E=np.asarray(result.E, dtype=np.float64),
        target=roi,
        didt=float(didt),
        search=result,
    )
