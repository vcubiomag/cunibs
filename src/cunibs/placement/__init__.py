"""Coil placement: coil poses and the sites the coil rests on.

:class:`~cunibs.Subject` places coils through :meth:`~cunibs.Subject.place` and
:meth:`~cunibs.Subject.seat`. The modules here hold the pieces those are built from:
:mod:`~cunibs.placement.contact` (contact maps and the exact casing clearance),
:mod:`~cunibs.placement.rest` (the rest pose over a site) and :mod:`~cunibs.placement.clearance`
(a posed coil's clearance).
"""

from cunibs.placement.pose import (
    CoilIntersectsHeadWarning,
    CoilPose,
    Placement,
    scalp_normal_poses,
)

__all__ = ["CoilIntersectsHeadWarning", "CoilPose", "Placement", "scalp_normal_poses"]
