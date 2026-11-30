"""Coil placement: coil poses, sites the coil rests on, and the search for the best pose.

:class:`~cunibs.Subject` places coils through :meth:`~cunibs.Subject.place`,
:meth:`~cunibs.Subject.seat` and :meth:`~cunibs.Subject.target`. The modules here hold the pieces
those are built from: :mod:`~cunibs.placement.contact` (contact maps and the exact casing
clearance), :mod:`~cunibs.placement.rest` (the rest pose over a site),
:mod:`~cunibs.placement.clearance` (a posed coil's clearance) and
:mod:`~cunibs.placement.search` (the targeted search).
"""

from cunibs.placement.pose import (
    CoilIntersectsHeadWarning,
    CoilPose,
    Placement,
    scalp_normal_poses,
)

__all__ = ["CoilIntersectsHeadWarning", "CoilPose", "Placement", "scalp_normal_poses"]
