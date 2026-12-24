"""A coil resting on the scalp over a site, the way a clinician seats it.

The coil's origin is held on the line through the site along the scalp's mean normal there, and
the coil is pressed down that line until its casing rests at the clearance. Its handle angle is
fixed. Of the tilts within the cap, the rest is the one that lets the coil sit lowest along the
line: a flat coil comes to rest on its rim, a bent coil on its wings.

The seat height at one tilt is the contact map's (see :mod:`cunibs.placement.contact`) largest
height less axial offset over the casing's sample points, so a batch of tilts costs one launch.
The search scores an opening grid over the whole cap, then zooms in on the lowest few of its local
minima, since a bent coil can rest in more than one way. Every rest is then certified against the
exact casing triangles.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from cunibs.placement.contact import (
    ContactMap,
    PressFrame,
    build_contact_map,
    certify_frames,
    coil_reach_mm,
    contact_frames,
    contact_seats,
    press_frames,
)
from cunibs.placement.pose import (
    CoilPose,
    Placement,
    is_midline_label,
    midline_message,
    on_midline_axis,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.fem.context import SolverContext

# The opening grid's tilt step, and how many of its local minima are searched from. A rest in a
# narrow valley of the seat height between two contacts lies between grid tilts, and a search on a
# square lattice stalls in such a valley wherever no lattice direction runs along it. So each
# start refines a profile instead: on 2 _PROFILE + 1 tilts a along one axis, the lowest seat
# over 2 _PROFILE + 1 tilts b across it, centred on the valley the level before traced. Each of the
# _LEVELS divides the step by _ZOOM, so its window spans _PROFILE / _ZOOM steps of the level before
# on either side; the last step, 0.004 degrees, moves a coil's rim by under 10 um.
_GRID_DEG = 1.0
_STARTS = 2
_PROFILE = 16
_ZOOM = 4
_LEVELS = 4
# Within this distance of the midsagittal plane a site given as a point counts as on the midline.
MIDLINE_MM = 5.0
# A posterior direction shorter than this fraction of the site's distance from the ear axis is
# too close to that axis to define one.
_POSTERIOR_MIN = 0.05


def axis_map(
    ctx: SolverContext, coil: Coil, frame: PressFrame, clearance_mm: float
) -> ContactMap:
    """The contact map along ``frame``'s press axis, wide enough for a coil whose origin stays on
    the axis, a pose's tilt on it measured from that axis."""
    return build_contact_map(ctx, frame, clearance_mm, coil_reach_mm(coil), normal_mm=0.0)


def rest_tilt(
    cmap: ContactMap, coil: Coil, theta: float, max_tilt_deg: float
) -> npt.NDArray[np.float64]:
    """The tilt ``(a, b)`` in radians, within ``max_tilt_deg``, at which the coil with its origin
    on the press axis and handle angle ``theta`` sits lowest."""
    cap = math.radians(max_tilt_deg)
    if cap == 0.0:
        return np.zeros(2)

    def seats(ab: np.ndarray) -> np.ndarray:
        """The seat heights of tilts ``(..., 2)``, ``inf`` past the cap."""
        out = np.full(ab.shape[:-1], np.inf)
        within = np.hypot(ab[..., 0], ab[..., 1]) <= cap
        params = np.zeros((int(within.sum()), 5))
        params[:, 2], params[:, 3:] = theta, ab[within]
        out[within] = contact_seats(cmap, coil, params)
        return out

    step = math.radians(_GRID_DEG)
    m = math.ceil(cap / step)
    axis = step * np.arange(-m, m + 1)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    seat = seats(grid)
    pad = np.pad(seat, 1, constant_values=np.inf)
    around = [np.roll(pad, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    raised = seat > np.min(around, axis=0)[1:-1, 1:-1]
    # Local minima first, lowest first; the remaining starts, if any, are the lowest other tilts.
    start = grid.reshape(-1, 2)[np.lexsort((seat.ravel(), raised.ravel()))[:_STARTS]]

    k = np.arange(len(start))
    span = np.arange(-_PROFILE, _PROFILE + 1)
    # The valley's track, b against a, starts flat through each start.
    a = start[:, :1] + step * span
    b = np.broadcast_to(start[:, 1:], a.shape)
    centre = start[:, :1]
    for _ in range(_LEVELS):
        step /= _ZOOM
        fine = centre + step * span
        across = np.stack([np.interp(*track) for track in zip(fine, a, b, strict=True)])
        across = across[:, :, None] + step * span
        ab = np.stack(np.broadcast_arrays(fine[:, :, None], across), axis=-1)
        seat = seats(ab)
        low = np.argmin(seat, axis=2)[:, :, None]
        a, b = fine, np.take_along_axis(across, low, 2)[:, :, 0]
        profile = np.take_along_axis(seat, low, 2)[:, :, 0]
        best = np.argmin(profile, axis=1)
        centre = a[k, best][:, None]
    run = int(np.argmin(profile[k, best]))
    return np.array([a[run, best[run]], b[run, best[run]]])


def _resolve_center(
    site: Placement, electrodes: Mapping[str, npt.NDArray[np.float64]]
) -> npt.NDArray[np.float64]:
    if not isinstance(site.center, str):
        return np.asarray(site.center)
    if site.center not in electrodes:
        if not electrodes:
            raise ValueError(
                f"Placement center {site.center!r} is an electrode label, but this subject has "
                "no EEG positions. Load the mesh with Subject.from_mesh from a CHARM m2m folder "
                "or an .h5 saved with eeg_positions, pass electrodes= to Subject, or give the "
                "centre as a point in mm."
            )
        raise ValueError(
            f"{site.center!r} is not one of this subject's electrodes: "
            f"{', '.join(sorted(electrodes))}."
        )
    return np.asarray(electrodes[site.center], dtype=np.float64)


def handle_axis(
    frame: PressFrame, site: Placement, fiducials: Mapping[str, npt.NDArray[np.float64]]
) -> npt.NDArray[np.float64]:
    """The site's handle direction, a unit vector across the press axis.

    The posterior direction at a site is the tangent of the circle about the axis through the
    preauricular points (LPA to RPA) that runs from the nasion over the vertex to the inion, so it
    stays parallel to the midsagittal plane and turns downward over the occiput. The lateral
    direction runs along the scalp away from the midsagittal plane, the plane through the midpoint
    of the preauricular points normal to the axis between them, so it turns downward beside the
    ears.
    """
    missing = [k for k in ("LPA", "RPA") if k not in fiducials]
    if missing:
        raise ValueError(
            f"handle_deg needs the subject's fiducials, and it has no {' or '.join(missing)}. "
            "Load the mesh with Subject.from_mesh from a CHARM m2m folder or an .h5 saved with "
            "eeg_positions, pass fiducials= to Subject, or place the coil with a CoilPose."
        )
    n0, c = frame.n0, frame.origin
    lpa = np.asarray(fiducials["LPA"], dtype=np.float64)
    rpa = np.asarray(fiducials["RPA"], dtype=np.float64)
    left = (lpa - rpa) / np.linalg.norm(lpa - rpa)
    r = c - 0.5 * (lpa + rpa)
    post = np.cross(r, left)
    post -= (post @ n0) * n0
    if np.linalg.norm(post) < _POSTERIOR_MIN * np.linalg.norm(r):
        raise ValueError(
            "The site lies on the axis through the preauricular points, where the posterior "
            "direction is undefined; place the coil with a CoilPose."
        )
    post /= np.linalg.norm(post)
    phi = math.radians(site.handle_deg)
    if on_midline_axis(site.handle_deg):
        h = math.cos(phi) * post
    else:
        side = float(r @ left)
        if isinstance(site.center, str):
            midline = is_midline_label(site.center)
        else:
            midline = abs(side) <= MIDLINE_MM
        if midline:
            where = (
                site.center
                if isinstance(site.center, str)
                else (f"The point {np.array2string(site.center, precision=1)} mm")
            )
            raise ValueError(midline_message(where, site.handle_deg))
        # Away from the midsagittal plane along the scalp: outward over the vertex and downward
        # beside the ears, where the scalp faces along the axis and has no outward tangent.
        lateral = np.cross(post, n0) if side > 0.0 else np.cross(n0, post)
        h = math.cos(phi) * post + math.sin(phi) * lateral
    return h / np.linalg.norm(h)


def place_sites(
    ctx: SolverContext,
    coil: Coil,
    sites: Sequence[Placement],
    electrodes: Mapping[str, npt.NDArray[np.float64]],
    fiducials: Mapping[str, npt.NDArray[np.float64]],
) -> list[CoilPose]:
    """Each site's rest pose, certified to clear the scalp by its clearance.

    All sites are resolved, their handles included, before any is searched, so a bad site raises
    before the device does any work for the others."""
    centers = [_resolve_center(s, electrodes) for s in sites]
    presses = press_frames(ctx, np.stack(centers))
    axes = [handle_axis(f, s, fiducials) for f, s in zip(presses, sites, strict=True)]
    frames, tilts = np.empty((len(sites), 4, 4)), np.empty(len(sites))
    for i, (press, site, h) in enumerate(zip(presses, sites, axes, strict=True)):
        theta = math.atan2(float(h @ press.t2), float(h @ press.t1))
        cmap = axis_map(ctx, coil, press, site.clearance_mm)
        tilt = rest_tilt(cmap, coil, theta, site.max_tilt_deg)
        frames[i] = contact_frames(cmap, coil, [0.0, 0.0, theta, *tilt])[0]
        tilts[i] = math.degrees(math.hypot(*tilt))
    clear = np.empty(len(sites))
    wanted = np.array([s.clearance_mm for s in sites])
    # Sites sharing a clearance are certified together.
    for clearance in np.unique(wanted):
        same = wanted == clearance
        frames[same], clear[same] = certify_frames(ctx, coil, clearance, frames[same])
    return [
        CoilPose._placed(*pose, certified=(coil, ctx))
        for pose in zip(frames, clear, tilts, sites, strict=True)
    ]
