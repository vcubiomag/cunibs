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
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs.head.geometry import _project_to_scalp
from cunibs.placement.contact import (
    MAP_STEP_MM,
    NORMAL_RADIUS_MM,
    ContactMap,
    PressFrame,
    build_contact_map,
    certificate_casing,
    certify_frames,
    contact_clusters,
    contact_frames,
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
    from cunibs.fem.solve import SolverContext
    from cunibs.placement.contact import ContactClusters

# The opening grid's tilt step, and how many of its local minima are searched from. A rest in a
# narrow valley of the seat height between two contacts lies between grid tilts, and a search on a
# square lattice stalls in such a valley wherever no lattice direction runs along it. So each
# start refines a profile instead: on 2 _PROFILE + 1 tilts a along one axis, the lowest seat
# over 2 _PROFILE + 1 tilts b across it, centred on the valley the level before traced. Each
# level divides the step by _ZOOM, from the grid's to _MIN_STEP_DEG, so its window spans
# _PROFILE / _ZOOM steps of the level before on either side.
_GRID_DEG = 1.0
_STARTS = 2
_PROFILE = 16
_ZOOM = 4
_MIN_STEP_DEG = 1e-3
# Within this distance of the midsagittal plane a site given as a point counts as on the midline.
MIDLINE_MM = 5.0
# A posterior direction shorter than this fraction of the site's distance from the ear axis is
# too close to that axis to define one.
_POSTERIOR_MIN = 0.05
# Each casing point is placed as a triangle this small when a coil has no casing, so the exact
# clearance kernel measures its dipoles as points.
_POINT_TRI_MM = 1e-3
_point_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def casing_triangles(coil: Coil) -> cp.ndarray:
    """The triangles ``(T, 3, 3)`` (coil frame, fp32 mm) that a coil's clearance is measured on:
    its casing, or its dipoles as points for a coil without one."""
    if coil.casing_m is not None:
        return certificate_casing(coil.casing_m)
    cached = _point_cache.get(coil)
    if cached is None:
        p = coil.positions_m * 1e3
        tri = np.stack(
            [p, p + [_POINT_TRI_MM, 0.0, 0.0], p + [0.0, _POINT_TRI_MM, 0.0]], axis=1
        )
        cached = cp.asarray(tri, dtype=cp.float32)
        _point_cache[coil] = cached
    return cached


# Each scalp triangle's area-weighted normal when its closest point lies within the radius of p and
# it faces along f, else zero; the sum is the disc's mean normal. The closest point, not the
# centroid, decides, so a mesh coarser than the disc still has the triangle under p in it.
_disc_terms = cp.ElementwiseKernel(
    "raw float64 verts, raw float64 normals, float64 px, float64 py, float64 pz, "
    "float64 fx, float64 fy, float64 fz, float64 r2",
    "float64 wx, float64 wy, float64 wz",
    """
    const double* v = &verts[9 * i];
    const double* n = &normals[3 * i];
    wx = 0.0;
    wy = 0.0;
    wz = 0.0;
    if (n[0] * fx + n[1] * fy + n[2] * fz <= 0.0) return;
    const double ab[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]};
    const double ac[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
    const double ap[3] = {px - v[0], py - v[1], pz - v[2]};
    const double d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    const double d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    const double bp[3] = {px - v[3], py - v[4], pz - v[5]};
    const double d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    const double d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    const double cq[3] = {px - v[6], py - v[7], pz - v[8]};
    const double d5 = ab[0] * cq[0] + ab[1] * cq[1] + ab[2] * cq[2];
    const double d6 = ac[0] * cq[0] + ac[1] * cq[1] + ac[2] * cq[2];
    const double va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
    double s = 0.0, t = 0.0;
    if (d1 <= 0.0 && d2 <= 0.0) {
    } else if (d3 >= 0.0 && d4 <= d3) {
        s = 1.0;
    } else if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        s = d1 / (d1 - d3);
    } else if (d6 >= 0.0 && d5 <= d6) {
        t = 1.0;
    } else if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        t = d2 / (d2 - d6);
    } else if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s = 1.0 - t;
    } else {
        const double den = 1.0 / (va + vb + vc);
        s = vb * den;
        t = vc * den;
    }
    const double qx = v[0] + s * ab[0] + t * ac[0] - px;
    const double qy = v[1] + s * ab[1] + t * ac[1] - py;
    const double qz = v[2] + s * ab[2] + t * ac[2] - pz;
    if (qx * qx + qy * qy + qz * qz > r2) return;
    const double cx = ab[1] * ac[2] - ab[2] * ac[1];
    const double cy = ab[2] * ac[0] - ab[0] * ac[2];
    const double cz = ab[0] * ac[1] - ab[1] * ac[0];
    const double area2 = sqrt(cx * cx + cy * cy + cz * cz);
    wx = n[0] * area2;
    wy = n[1] * area2;
    wz = n[2] * area2;
    """,
    "cunibs_disc_terms",
)


def site_frames(ctx: SolverContext, points_mm: npt.ArrayLike) -> list[PressFrame]:
    """The press frame at the scalp point nearest each point: its origin there, and its press axis
    the area-weighted outward normal of the scalp within :data:`NORMAL_RADIUS_MM` of it, over the
    triangles facing the same way as the triangle under it. ``t1`` is the world axis least aligned
    with that axis, made perpendicular, so a frame is a function of its point alone."""
    proj, inward = _project_to_scalp(
        ctx, np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    )
    terms = cp.empty((int(ctx.skin_verts.shape[0]), 3), dtype=cp.float64)
    sums = cp.empty((len(proj), 6), dtype=cp.float64)
    sums[:, 3:] = proj
    for k in range(len(proj)):
        p, f = proj[k], -inward[k]
        _disc_terms(
            ctx.skin_verts,
            ctx.skin_tri_normals,
            p[0],
            p[1],
            p[2],
            f[0],
            f[1],
            f[2],
            NORMAL_RADIUS_MM**2,
            terms[:, 0],
            terms[:, 1],
            terms[:, 2],
        )
        sums[k, :3] = terms.sum(axis=0)
    sums = cp.asnumpy(sums)
    frames = []
    for row in sums:
        n0, origin = row[:3], row[3:]
        length = float(np.linalg.norm(n0))
        if not (math.isfinite(length) and length > 0.0):
            raise ValueError(
                f"The scalp near {np.array2string(origin, precision=2)} mm has no normal."
            )
        n0 = n0 / length
        t1 = np.cross(n0, np.eye(3)[int(np.argmin(np.abs(n0)))])
        t1 /= np.linalg.norm(t1)
        frames.append(PressFrame(origin=origin, t1=t1, t2=np.cross(n0, t1), n0=n0))
    return frames


# A point (or, with origin zero, a direction) in a press frame: its offsets along t1, t2 and n0.
def axis_map(
    ctx: SolverContext, frame: PressFrame, clusters: ContactClusters, clearance_mm: float
) -> ContactMap:
    """The contact map along ``frame``'s press axis, wide enough for a coil whose origin stays on
    the axis, with the press axis itself as the scalp normal everywhere, so a pose's tilt is
    measured from that axis."""
    # The seat bounds read the map under each supercluster's box, up to its half-diagonal past the
    # coil's reach.
    half = clusters.reach_mm + clusters.super_radius_mm + 2.0 * MAP_STEP_MM
    return build_contact_map(
        ctx, frame, clearance_mm, half, None, 2.0 * clusters.super_radius_mm
    )


def _seats(cmap: ContactMap, clusters: ContactClusters, theta: float, ab: cp.ndarray):
    params = cp.zeros((int(ab.shape[0]), 5), dtype=cp.float64)
    params[:, 2] = theta
    params[:, 3:] = ab
    frames, seat, flags = contact_frames(cmap, clusters, params)
    return frames, seat, flags


def rest_tilt(
    cmap: ContactMap, clusters: ContactClusters, theta: float, max_tilt_deg: float
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """The tilt ``(a, b)`` in radians, within ``max_tilt_deg``, at which the coil with its origin
    on the press axis and handle angle ``theta`` sits lowest; with its frame and a fault flag,
    nonzero when any pose scored faulted, all on the device."""
    cap = math.radians(max_tilt_deg)
    if cap == 0.0:
        ab = cp.zeros((1, 2), dtype=cp.float64)
        frames, _, flags = _seats(cmap, clusters, theta, ab)
        return ab[0], frames[0], flags.max()
    g = math.radians(_GRID_DEG)
    m = math.ceil(cap / g)
    axis = cp.arange(-m, m + 1, dtype=cp.float64) * g
    ga, gb = cp.meshgrid(axis, axis, indexing="ij")
    grid = cp.stack([ga.ravel(), gb.ravel()], axis=1)
    inside = cp.flatnonzero(cp.hypot(grid[:, 0], grid[:, 1]) <= cap * (1.0 + 1e-12))
    _, s, f = _seats(cmap, clusters, theta, grid[inside])
    flags = f.max()
    seat = cp.full(grid.shape[0], cp.inf)
    seat[inside] = s
    seat = seat.reshape(2 * m + 1, 2 * m + 1)
    pad = cp.pad(seat, 1, constant_values=cp.inf)
    lowest = cp.ones_like(seat, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                lowest &= seat <= pad[1 + di : 2 * m + 2 + di, 1 + dj : 2 * m + 2 + dj]
    # Local minima first, lowest first; the remaining starts, if any, are the lowest other tilts.
    key = seat.ravel() + cp.where(lowest.ravel(), 0.0, 1e30)
    centre = grid[cp.argsort(key, kind="stable")[:_STARTS]]
    k = int(centre.shape[0])
    rows = cp.arange(k)
    span = cp.arange(-_PROFILE, _PROFILE + 1, dtype=cp.float64)
    a_c = centre[:, 0]
    # The valley's track, b against a, starts flat through each start.
    track_a0 = a_c - _PROFILE * g
    track_b = cp.repeat(centre[:, 1:2], span.size, axis=1)
    step, prev = g / _ZOOM, g
    while True:
        a = a_c[:, None] + step * span[None, :]
        t = cp.clip((a - track_a0[:, None]) / prev, 0.0, 2.0 * _PROFILE)
        i0 = cp.minimum(cp.floor(t).astype(cp.int64), 2 * _PROFILE - 1)
        w = t - i0
        b_c = (1.0 - w) * cp.take_along_axis(track_b, i0, 1) + w * cp.take_along_axis(
            track_b, i0 + 1, 1
        )
        b = b_c[:, :, None] + step * span[None, None, :]
        ab = cp.stack(cp.broadcast_arrays(a[:, :, None], b), axis=-1).reshape(-1, 2)
        frames, s, f = _seats(cmap, clusters, theta, ab)
        flags = flags | f.max()
        out = cp.hypot(ab[:, 0], ab[:, 1]) > cap * (1.0 + 1e-12)
        s = cp.where(out, cp.inf, s.astype(cp.float64)).reshape(k, span.size, span.size)
        jb = cp.argmin(s, axis=2)
        profile = cp.take_along_axis(s, jb[:, :, None], 2)[:, :, 0]
        track_b = cp.take_along_axis(b, jb[:, :, None], 2)[:, :, 0]
        ib = cp.argmin(profile, axis=1)
        track_a0 = a[:, 0]
        a_c = a[rows, ib]
        if step <= math.radians(_MIN_STEP_DEG):
            break
        step, prev = step / _ZOOM, step
    lowest = profile[rows, ib]
    best = cp.argmin(lowest)
    flat = (best * span.size + ib[best]) * span.size + jb[best, ib[best]]
    return ab[flat], frames[flat], flags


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
    direction points away from the midsagittal plane, the plane through the midpoint of the
    preauricular points normal to the axis between them.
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
        lateral = np.cross(n0, post)
        if (lateral @ left > 0.0) != (side > 0.0):
            lateral = -lateral
        h = math.cos(phi) * post + math.sin(phi) * lateral
    return h / np.linalg.norm(h)


@dataclass(frozen=True, eq=False)
class SiteRest:
    """A site's rest as the search found it: its press frame, the pose parameters
    ``(0, 0, theta, a, b)`` on the contact map along that frame (:func:`axis_map`), and the seated
    frame before certification."""

    press: PressFrame
    params: npt.NDArray[np.float64]
    frame: npt.NDArray[np.float64]


def place_sites(
    ctx: SolverContext,
    coil: Coil,
    sites: Sequence[Placement],
    electrodes: Mapping[str, npt.NDArray[np.float64]],
    fiducials: Mapping[str, npt.NDArray[np.float64]],
) -> tuple[list[CoilPose], list[SiteRest]]:
    """Each site's rest pose, certified to clear the scalp by its clearance.

    All sites are resolved, their handles included, before any is searched, so a bad site raises
    before the device does any work for the others."""
    centers = [_resolve_center(s, electrodes) for s in sites]
    frames = site_frames(ctx, np.stack(centers))
    axes = [handle_axis(f, s, fiducials) for f, s in zip(frames, sites, strict=True)]
    clusters = contact_clusters(coil.contact_m)
    rests = []
    # The certificate reads only a map's clearance, so one map per clearance is kept for it.
    by_clearance: dict[float, ContactMap] = {}
    for frame, site, h in zip(frames, sites, axes, strict=True):
        theta = math.atan2(float(h @ frame.t2), float(h @ frame.t1))
        cmap = axis_map(ctx, frame, clusters, site.clearance_mm)
        ab, seated, flags = rest_tilt(cmap, clusters, theta, site.max_tilt_deg)
        by_clearance.setdefault(site.clearance_mm, cmap)
        rests.append((theta, ab, seated, flags))
    host = cp.asnumpy(
        cp.stack(
            [
                cp.concatenate([ab, flags.reshape(1).astype(cp.float64)])
                for _, ab, _, flags in rests
            ]
        )
    )
    if (host[:, 2] != 0).any():
        bad = int(np.flatnonzero(host[:, 2])[0])
        raise RuntimeError(
            f"The coil's rest at {sites[bad]!r} reached past its contact map "
            f"(flags {int(host[bad, 2])})."
        )
    seated = cp.stack([r[2] for r in rests])
    casing = casing_triangles(coil)
    poses: list[CoilPose | None] = [None] * len(sites)
    out_rests: list[SiteRest | None] = [None] * len(sites)
    # Sites sharing a clearance are certified together.
    for clearance, cmap in sorted(by_clearance.items()):
        idx = [i for i, s in enumerate(sites) if s.clearance_mm == clearance]
        certified, clear = certify_frames(ctx, casing, cmap, seated[cp.asarray(idx)])
        certified = cp.asnumpy(certified)
        for j, i in enumerate(idx):
            a, b = host[i, :2]
            poses[i] = CoilPose._placed(
                certified[j],
                float(clear[j]),
                math.degrees(math.hypot(a, b)),
                sites[i],
                coil=coil,
            )
            out_rests[i] = SiteRest(
                press=frames[i],
                params=np.array([0.0, 0.0, rests[i][0], a, b]),
                frame=cp.asnumpy(seated[i]),
            )
    return poses, out_rests
