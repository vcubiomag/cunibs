"""The strongest coil pose touching the scalp for a cortical target.

Every pose the search can name rests on the scalp at the clearance (see
:mod:`cunibs.placement.contact`), so it is feasible by construction. A pose is scored by
reciprocity: one adjoint solve per target direction gives the field ``Q`` whose dot product with
the coil's dipole moments, summed at the dipoles, is the target functional. ``Q`` is read from
graded lattices (:mod:`cunibs.placement.field`) that are sampled, through the tree code, only
where some pose reads them.

The search scans the window at a fixed spacing and angle step with the coil aligned to the local
scalp normal, then refines the best separated poses over all five parameters on the device, and
scores the refined poses exactly, through the tree code at the dipoles themselves.
"""

from __future__ import annotations

import dataclasses
import math
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cupy as cp
import cupyx
import numpy as np

from cunibs.adm.qtree import adjoint_tree_field, source_tree
from cunibs.adm.target import resolve_target
from cunibs.fem.solve import context_of
from cunibs.placement.contact import (
    build_contact_map,
    certificate_casing,
    certify_frames,
    contact_clusters,
    contact_frames,
    press_frame,
)
from cunibs.placement.field import (
    UNSAMPLED,
    coil_arrays,
    evaluate_poses,
    graded_field,
    mark_poses,
    refine_poses,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.target import ResolvedTarget, Target
    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext
    from cunibs.simulation import Subject

# The refinement's first steps: lateral mm, handle angle and the two tilts in radians, its
# stopping step in units of them, and its iteration limit.
_STEP0 = (1.0, 1.0, math.radians(5.0), math.radians(2.0), math.radians(2.0))
_TOL = 0.01
_MAX_ITER = 40
# Relative gain below which a refinement move does not count.
_GAIN = 2e-7
# Refined starts closer than this in every parameter (mm and radians) are the same finalist.
_SAME_POSE = np.array([0.05, 0.05, 1e-3, 1e-3, 1e-3])
# A best pose this close to the window's edge may have stopped at it.
_RIM_MM = 2.0
# A coil's hotspot is taken this far below its lowest contact point: about the cortex's depth.
_HOTSPOT_DEPTH_MM = 20.0
_hotspot_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Finalists more than this fraction below the best surrogate are not certified: the surrogate
# stands within 0.2% of the exact functional.
_CERT_MARGIN = 0.005
# The scan's coil has its dipoles merged in cubes this size (see coil_arrays).
_SCAN_MERGE_MM = 12.0
# The field lattice is sampled through the tree at this opening angle; the exact functional keeps
# the tree's own.
_LATTICE_THETA = 0.7
# The first refinement stage takes this many times n_starts, and stops at this step or after this
# many iterations.
_WIDE_STARTS = 4
_WIDE_TOL = 0.05
_WIDE_MAX_ITER = 12
# The fraction of the untilted scan's poses that the scan also scores tilted.
_TILT_FRACTION = 0.25
# Refinement iterations between host checks.
_ROUND = 8
# Starts closer than this in position and in handle angle are the same basin.
_SEPARATION_MM = 6.0
_SEPARATION_RAD = math.radians(40.0)


@dataclass(eq=False)
class ContactSearch:
    """The best pose of a search and what led to it.

    ``params`` are ``(u, v, theta, a, b)`` of the coil's origin in the map frame, its window
    ``radius_mm`` about the press axis bounding its hotspot (see :func:`coil_hotspot_mm`); ``pose``
    is the coil-to-head affine in mm. ``objective`` and ``E`` are exact (the tree-code functional at the
    pose's own dipoles); ``surrogate`` is what the lattices gave for it.
    """

    pose: npt.NDArray[np.float64]
    params: npt.NDArray[np.float64]
    objective: float
    surrogate: float
    E: npt.NDArray[np.float64]
    start_params: npt.NDArray[np.float64]
    start_objective: npt.NDArray[np.float64]
    scan_best: float
    n_scanned: int
    n_sampled: int
    refine_iters: npt.NDArray[np.int32]
    # The pose's least casing-to-scalp distance, exact over the casing triangles, in mm.
    clearance_mm: float = math.nan
    # Wall time of each stage, in ms, each ending in a device synchronisation.
    timings: dict[str, float] = field(default_factory=dict)
    # The window the search settled on.
    radius_mm: float = math.nan


def _scan_params(
    radius_mm: float,
    step_mm: float,
    angle_deg: float,
    hotspot: np.ndarray,
    inner_mm: float = -1.0,
) -> cp.ndarray:
    """Untilted poses with their hotspot on a step_mm lattice through the press axis, in the
    annulus inner_mm < rho <= radius_mm, each at every angle_deg."""
    g = (
        np.arange(-math.floor(radius_mm / step_mm), math.floor(radius_mm / step_mm) + 1)
        * step_mm
    )
    gu, gv = np.meshgrid(g, g, indexing="ij")
    rr = gu**2 + gv**2
    keep = (rr <= radius_mm**2 + 1e-9) & (rr > inner_mm * abs(inner_mm))
    th = np.radians(np.arange(0.0, 360.0, angle_deg))
    hv = np.stack([gu[keep], gv[keep]], 1).repeat(len(th), 0)
    ang = np.tile(th, int(keep.sum()))
    origin = hv - _rotate(hotspot, ang)
    return cp.asarray(np.concatenate([origin, ang[:, None], np.zeros((len(ang), 2))], 1))


def _rotate(o: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The in-plane offset ``o`` turned by each handle angle ``theta``, ``(..., 2)``."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([c * o[0] - s * o[1], s * o[0] + c * o[1]], -1)


def _hotspot_rho(x: np.ndarray, hotspot: np.ndarray) -> np.ndarray:
    """How far from the press axis poses ``(..., 5)`` put the coil's hotspot."""
    h = x[..., :2] + _rotate(hotspot, x[..., 2])
    return np.hypot(h[..., 0], h[..., 1])


def _fetch(*arrays: cp.ndarray) -> list[np.ndarray]:
    """Several device arrays on the host for one wait: each copy queued into pinned memory, then
    the stream synchronised once."""
    stream = cp.cuda.get_current_stream()
    out = []
    for a in arrays:
        a = cp.ascontiguousarray(a).reshape(-1)
        buf = cupyx.empty_pinned(a.shape, dtype=a.dtype)
        a.get(stream=stream, out=buf, blocking=False)
        out.append(buf)
    shapes = [a.shape for a in arrays]
    stream.synchronize()
    return [b.reshape(shape) for b, shape in zip(out, shapes, strict=True)]


def _scan(
    fld, clusters, dipoles, base, tilt_deg, didt, objective
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Score the untilted poses ``base``, then the best fraction of them again tilted by each of
    tilt_deg in eight directions. A coil that wraps the head rests on one wing when untilted, which
    ranks its basins poorly, but not so poorly that they leave the untilted best. Returns the
    poses, their objectives and their fault flags."""
    params = [base]
    e, _, flags = evaluate_poses(fld, clusters, dipoles, base, didt)
    scores = [objective(e)]
    if tilt_deg:
        top = cp.argsort(-scores[0])[: max(1, math.ceil(_TILT_FRACTION * int(base.shape[0])))]
        tilts = cp.asarray(
            [
                (math.radians(m) * math.cos(a), math.radians(m) * math.sin(a))
                for m in tilt_deg
                for a in np.arange(8) * math.pi / 4
            ]
        )
        tilted = cp.repeat(base[top], len(tilts), axis=0)
        tilted[:, 3:] = cp.tile(tilts, (int(top.shape[0]), 1))
        e, _, f2 = evaluate_poses(fld, clusters, dipoles, tilted, didt)
        params.append(tilted)
        scores.append(objective(e))
        flags = cp.concatenate([flags, f2])
    return cp.concatenate(params), cp.concatenate(scores), flags


def _separated(
    params: np.ndarray, order: np.ndarray, n: int, same_only: bool = False
) -> list[int]:
    """Up to n of ``order``, best first, each apart from those already taken: in position or handle
    angle by the separations, or with ``same_only`` merely not the same pose. Greedy in order: each
    pick strikes the candidates too close to it."""
    cand = params[np.asarray(order, dtype=np.int64)]
    alive = np.ones(len(cand), dtype=bool)
    picked: list[int] = []
    while len(picked) < n and alive.any():
        k = int(np.argmax(alive))
        picked.append(int(order[k]))
        p = cand[k]
        if same_only:
            apart = np.any(np.abs(cand - p) > _SAME_POSE, axis=1)
        else:
            turn = np.abs((cand[:, 2] - p[2] + math.pi) % (2 * math.pi) - math.pi)
            apart = (np.hypot(*(cand[:, :2] - p[:2]).T) > _SEPARATION_MM) | (
                turn > _SEPARATION_RAD
            )
        alive &= apart
    return picked


# _separated on the device, for a long candidate list: one block walks the candidates in order,
# and each pick strikes those too close to it in parallel. The barrier after a pick's check keeps
# every thread's read of its flag ahead of the strikes, which clear it too.
_separate_kernel = cp.RawKernel(
    r"""
extern "C" __global__ void cunibs_separate(
    const double* cand, int n, int n_pick, double sep_mm, double sep_rad, int* picked,
    int* n_picked) {
    extern __shared__ unsigned char alive[];
    for (int i = threadIdx.x; i < n; i += blockDim.x) alive[i] = 1;
    for (int i = threadIdx.x; i < n_pick; i += blockDim.x) picked[i] = 0;
    __syncthreads();
    const double pi = 3.141592653589793, two_pi = 6.283185307179586;
    int count = 0;
    for (int k = 0; k < n && count < n_pick; ++k) {
        if (!alive[k]) continue;
        __syncthreads();
        if (threadIdx.x == 0) picked[count] = k;
        ++count;
        const double* p = cand + 5 * k;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const double* c = cand + 5 * j;
            const double x = c[2] - p[2] + pi;
            const double turn = fabs(x - two_pi * floor(x / two_pi) - pi);
            const bool apart = hypot(c[0] - p[0], c[1] - p[1]) > sep_mm || turn > sep_rad;
            if (!apart) alive[j] = 0;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *n_picked = count;
}
""",
    "cunibs_separate",
)


def _separated_device(cand: cp.ndarray, n: int) -> tuple[cp.ndarray, cp.ndarray]:
    """:func:`_separated` (not ``same_only``) of candidates ``(M, 5)`` already in order, on the
    device: ``n`` positions into them (the first ``count`` valid) and ``count``."""
    cand = cp.ascontiguousarray(cand, dtype=cp.float64)
    m = int(cand.shape[0])
    picked = cp.empty(n, dtype=cp.int32)
    count = cp.empty(1, dtype=cp.int32)
    _separate_kernel(
        (1,),
        (512,),
        (cand, np.int32(m), np.int32(n), _SEPARATION_MM, _SEPARATION_RAD, picked, count),
        shared_mem=max(m, 1),
    )
    return picked, count


# The refinement kernel's stencil in step units: the centre, +-1 along each axis, and the (+,+)
# and (-,-) diagonals of each pair of axes, 31 points that determine a quadratic in five variables
# with 10 to spare. _FIT is the least-squares map from their scores to its 21 coefficients:
# constant, gradient, then the upper triangle of the Hessian (diagonal terms halved).
_PAIRS = [(i, j) for i in range(5) for j in range(i, 5)]


def _stencil() -> np.ndarray:
    pts = [np.zeros(5)]
    for i in range(5):
        for sgn in (-1.0, 1.0):
            p = np.zeros(5)
            p[i] = sgn
            pts.append(p)
    for i in range(5):
        for j in range(i + 1, 5):
            for sgn in (-1.0, 1.0):
                p = np.zeros(5)
                p[i] = p[j] = sgn
                pts.append(p)
    return np.stack(pts)


def _quadratic_design(x: np.ndarray) -> np.ndarray:
    cols = [np.ones(len(x))] + [x[:, i] for i in range(5)]
    cols += [x[:, i] * x[:, j] * (0.5 if i == j else 1.0) for i, j in _PAIRS]
    return np.stack(cols, 1)


_STENCIL = _stencil()
_FIT = np.ascontiguousarray(np.linalg.pinv(_quadratic_design(_STENCIL)))


def _cloud(starts: np.ndarray, cap: float, window: float, hotspot: np.ndarray) -> cp.ndarray:
    """Poses round each start the refinement is likely to visit, marked before it runs so that it
    samples them in one pass rather than one small pass per step: +-2 mm, +-10 degrees of handle
    and tilts to +-6 degrees. A pose the cloud misses is sampled when the search reaches it."""
    axes = [
        np.linspace(-2.0, 2.0, 3),
        np.linspace(-2.0, 2.0, 3),
        np.radians(np.linspace(-10.0, 10.0, 3)),
        np.radians(np.linspace(-6.0, 6.0, 3)),
        np.radians(np.linspace(-6.0, 6.0, 3)),
    ]
    offs = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 5)
    cloud = starts[:, None, :] + offs[None]
    tilt = np.hypot(cloud[..., 3], cloud[..., 4])
    cloud[..., 3:5] *= np.minimum(1.0, cap / np.maximum(tilt, 1e-30))[..., None]
    spot = _rotate(hotspot, cloud[..., 2])
    h = cloud[..., 0:2] + spot
    rho = np.hypot(h[..., 0], h[..., 1])
    cloud[..., 0:2] = h * np.minimum(1.0, window / np.maximum(rho, 1e-30))[..., None] - spot
    return cp.asarray(cloud.reshape(-1, 5))


def coil_hotspot_mm(coil: Coil) -> npt.NDArray[np.float64]:
    """Where in its own plane a coil stimulates most, ``(x, y, 0)`` in mm: the peak of its vector
    potential's magnitude, which is the induced field's primary part, on a plane
    :data:`_HOTSPOT_DEPTH_MM` below its lowest contact point."""
    cached = _hotspot_cache.get(coil)
    if cached is not None:
        return cached
    pos = cp.asarray(coil.positions_m * 1e3)
    mom = cp.asarray(coil.moments)
    z = float(coil.contact_m[:, 2].min() * 1e3) - _HOTSPOT_DEPTH_MM
    lo, hi = cp.asnumpy(pos[:, :2].min(0)), cp.asnumpy(pos[:, :2].max(0))
    best = np.zeros(3)
    step = 2.0
    for _ in range(3):
        gx = np.arange(lo[0], hi[0] + step, step)
        gy = np.arange(lo[1], hi[1] + step, step)
        grid = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
        pts = cp.asarray(np.concatenate([grid, np.full((len(grid), 1), z)], 1))
        a = cp.zeros_like(pts)
        for s in range(0, int(pts.shape[0]), 1024):
            d = pts[s : s + 1024, None, :] - pos[None]
            a[s : s + 1024] = (
                cp.cross(mom[None], d) / cp.linalg.norm(d, axis=2, keepdims=True) ** 3
            ).sum(1)
        k = int(cp.argmax(cp.linalg.norm(a, axis=1)))
        best = np.array([grid[k, 0], grid[k, 1], 0.0])
        lo, hi = best[:2] - 2.0 * step, best[:2] + 2.0 * step
        step /= 4.0
    _hotspot_cache[coil] = best
    return best


def exact_functional(tf, coil: Coil, frames: cp.ndarray, didt: float) -> cp.ndarray:
    """``(P, D)`` the functional of world frames through the tree code at the placed dipoles."""
    pos = cp.asarray(coil.positions_m * 1e3)
    mom = cp.asarray(coil.moments)
    rot = frames[:, :3, :3]
    s = cp.einsum("nj,pij->pni", pos, rot) + frames[:, None, :3, 3]
    m = cp.einsum("nj,pij->pni", mom, rot)
    q = tf.at(s.reshape(-1, 3), group_mm=8.0).astype(cp.float64)
    q = q.reshape(frames.shape[0], pos.shape[0], tf.n_directions, 3)
    return didt * cp.einsum("pndk,pnk->pd", q, m)


def search_contact(
    subject: Subject | SolverContext,
    coil: Coil,
    target: Target | ResolvedTarget,
    *,
    clearance_mm: float = 4.0,
    radius_mm: float = 25.0,
    max_radius_mm: float = 80.0,
    max_tilt_deg: float = 20.0,
    didt: float = 1e6,
    scan_step_mm: float = 3.0,
    scan_angle_deg: float = 15.0,
    scan_tilt_deg: tuple[float, ...] = (5.0, 10.0),
    n_starts: int = 8,
) -> ContactSearch:
    """The pose touching the scalp that maximises the target functional within ``radius_mm`` of
    the scalp point nearest the target, with tilt at most ``max_tilt_deg`` from the scalp.

    When the best pose lies on the window's rim the optimum may lie past it, so the window grows
    by half again, up to ``max_radius_mm`` and to where the scalp under the press axis ends. The
    contact map, normals and field lattices are built once for the largest window, so a grown
    window scans only its new annulus and keeps every node already sampled."""
    timings: dict[str, float] = {}
    clock = [time.perf_counter()]

    def mark(stage: str) -> None:
        cp.cuda.get_current_stream().synchronize()
        now = time.perf_counter()
        timings[stage] = timings.get(stage, 0.0) + (now - clock[0]) * 1e3
        clock[0] = now

    ctx = context_of(subject)
    roi = resolve_target(ctx, target)
    frame = press_frame(ctx, cp.asnumpy(roi.barycenter_mm))
    hotspot = coil_hotspot_mm(coil)[:2]
    offset = float(np.hypot(*hotspot))
    clusters = contact_clusters(coil.contact_m)
    dipoles = coil_arrays(coil)
    scan_dipoles = coil_arrays(coil, _SCAN_MERGE_MM)
    cmap = build_contact_map(
        ctx,
        frame,
        clearance_mm,
        # The supercluster bounds look up to a supercluster's radius past the coil's reach.
        max_radius_mm + offset + clusters.reach_mm + clusters.super_radius_mm + 2.0,
        max_radius_mm + offset + 5.0,
        2.0 * clusters.super_radius_mm,
    )
    # A window's origins never reach past the scalp under the press axis, less the normals' margin.
    limit = min(max_radius_mm, cmap.covered_mm - 5.0 - offset)
    radius_mm = min(radius_mm, limit)
    if not radius_mm > 0.0:
        raise ValueError("the scalp under the press axis is narrower than any search window.")
    mark("contact map")
    source_tree(ctx)
    tf = adjoint_tree_field(ctx, roi)
    mark("adjoint")
    reach = float(np.linalg.norm(coil.positions_m, axis=1).max() * 1e3)
    fld = graded_field(
        dataclasses.replace(tf, theta=_LATTICE_THETA), cmap, reach, limit + offset
    )
    mark("field")
    magnitude = roi.magnitude
    cap = math.radians(max_tilt_deg)

    def objective(e: cp.ndarray) -> cp.ndarray:
        return cp.linalg.norm(e, axis=1) if magnitude else e[:, 0]

    # Stage one refines many separated scan poses loosely with the scan's merged coil, which finds
    # the basins at a third of the reads. A grown window scans only its new annulus and refines
    # only starts from it and the loose finalists that sat on the old rim; the others are local
    # maxima the larger window does not move. Stage two refines the best few with the full coil to
    # the end, and only the final window's are certified and scored exactly.
    n_wide = _WIDE_STARTS * n_starts
    pool_x = np.zeros((0, 5))
    pool_f = cp.zeros(0, dtype=cp.float64)
    n_scanned = 0
    scan_best = -math.inf
    inner = -1.0
    radius = radius_mm
    while True:
        params, obj, flags = _scan(
            fld,
            clusters,
            scan_dipoles,
            _scan_params(radius, scan_step_mm, scan_angle_deg, hotspot, inner),
            scan_tilt_deg,
            didt,
            objective,
        )
        n_scanned += int(params.shape[0])
        top = cp.argsort(-obj)[: 64 * n_wide]
        pos, count = _separated_device(params[top], n_wide)
        sel = top[pos]
        sel_x, cnt, best, bad = _fetch(params[sel], count, obj.max(), flags.max())
        if bad != 0:
            raise RuntimeError(f"the scan faulted: flags {cp.asnumpy(cp.unique(flags))}")
        scan_best = max(scan_best, float(best))
        sel = sel[: int(cnt[0])]
        sel_x = sel_x[: int(cnt[0])]
        rim = _hotspot_rho(pool_x, hotspot) > inner - _RIM_MM
        wide = _refine(
            fld,
            clusters,
            scan_dipoles,
            np.concatenate([sel_x, pool_x[rim]]),
            cp.concatenate([obj[sel], pool_f[cp.asarray(rim)]]),
            radius,
            hotspot,
            cap,
            didt,
            magnitude,
            _WIDE_TOL,
            _WIDE_MAX_ITER,
        )
        pool_f = cp.concatenate([pool_f[cp.asarray(~rim)], wide["fx"]])
        wide_x, host_f = _fetch(wide["x"], pool_f)
        pool_x = np.concatenate([pool_x[~rim], wide_x])
        mark("scan")
        grow = radius < limit
        if grow and _on_rim(pool_x[int(np.argmax(host_f))], radius, hotspot):
            inner, radius = radius, min(1.5 * radius, limit)
            continue
        keep = _separated(pool_x, np.argsort(-host_f), n_starts, same_only=True)
        x = pool_x[keep]
        e, _, flags = evaluate_poses(fld, clusters, dipoles, cp.asarray(x), didt)
        state = _refine(
            fld,
            clusters,
            dipoles,
            x,
            objective(e),
            radius,
            hotspot,
            cap,
            didt,
            magnitude,
            _TOL,
            _MAX_ITER,
            checked=flags,
        )
        mark("refine")
        sx, sf = _fetch(state["x"], state["fx"])
        if grow and _on_rim(sx[int(np.argmax(sf))], radius, hotspot):
            inner, radius = radius, min(1.5 * radius, limit)
            continue
        break
    result = _certify(ctx, coil, tf, cmap, fld, clusters, state, didt, objective, mark)
    result.scan_best = scan_best
    result.n_scanned = n_scanned
    result.timings = timings
    result.radius_mm = radius
    return result


def _on_rim(x: np.ndarray, radius_mm: float, hotspot: np.ndarray) -> bool:
    """Whether a pose lies on its window's rim, where the optimum may lie past it."""
    return float(_hotspot_rho(x, hotspot)) > radius_mm - _RIM_MM


def _refine(
    fld,
    clusters,
    dipoles,
    x,
    fx,
    radius_mm,
    hotspot,
    cap,
    didt,
    magnitude,
    tol,
    max_iter,
    checked: cp.ndarray | None = None,
) -> dict:
    """The trust-region search from starts ``x`` with objectives ``fx``, on the device, one block per
    start. A pose that reaches a cell the cloud did not cover marks it and stops its search, which
    resumes once it is sampled. ``checked`` are the fault flags of the evaluation that gave
    ``fx``, read with the first round's."""
    mark_poses(fld, clusters, dipoles, _cloud(x, cap, radius_mm, hotspot))
    fld.sample_needed(dilate=1)
    n_s = int(x.shape[0])
    state = {
        "x": cp.asarray(x, dtype=cp.float64),
        "fx": cp.asarray(fx, dtype=cp.float64),
        "step": cp.asarray(np.tile(np.array(_STEP0), (n_s, 1))),
        "model": cp.zeros((n_s, 5), dtype=cp.float64),
        "iters": cp.zeros(n_s, dtype=cp.int32),
        "done": cp.zeros(n_s, dtype=cp.int32),
        "flags": cp.zeros(n_s, dtype=cp.int32),
    }
    # Iterations run in rounds without a host round trip; between rounds the host checks whether
    # every start is done, and samples for the starts that stopped at an unsampled cell.
    for _ in range(4 * max_iter // _ROUND):
        flags = refine_poses(
            fld,
            clusters,
            dipoles,
            state,
            _STEP0,
            _FIT,
            didt,
            magnitude,
            cap,
            radius_mm,
            hotspot,
            tol,
            _GAIN,
            max_iter,
            _ROUND,
        )
        extra = () if checked is None else (checked.max(),)
        done, bad, *prior = _fetch(state["done"], flags, *extra)
        if prior and prior[0] != 0:
            raise RuntimeError(f"the rescoring faulted: flags {cp.asnumpy(cp.unique(checked))}")
        checked = None
        if (bad & ~UNSAMPLED).any():
            raise RuntimeError(f"the refinement faulted: flags {np.unique(bad)}")
        if (bad & UNSAMPLED).any():
            # Resume the starts that stopped at an unsampled cell; the others go on.
            fld.sample_needed(dilate=1)
            stopped = cp.asarray((bad & UNSAMPLED) != 0)
            state["done"][stopped] = 0
            state["flags"][stopped] = 0
        elif done.all():
            break
    return state


def _certify(ctx, coil, tf, cmap, fld, clusters, state, didt, objective, mark) -> ContactSearch:
    """Lift every distinct refined pose clear by the exact casing triangles, score it exactly,
    and return the best."""
    xs, fs = state["x"], state["fx"]
    n_s = int(xs.shape[0])
    frames, _, _ = contact_frames(cmap, clusters, xs)
    # Starts that climbed to the same pose are one finalist, and only finalists whose surrogate is
    # near the best can be the best once certified and scored exactly.
    iters, host_x, host_f = _fetch(state["iters"], xs, fs)
    floor = host_f.max() - _CERT_MARGIN * abs(host_f.max())
    order = np.argsort(-host_f)
    order = order[host_f[order] >= floor]
    keep = np.array(_separated(host_x, order, len(order), same_only=True))
    frames = frames[cp.asarray(keep)]
    if coil.casing_m is not None:
        frames, clear_k = certify_frames(ctx, certificate_casing(coil.casing_m), cmap, frames)
    else:
        clear_k = np.full(len(keep), np.nan)
    exact_k = exact_functional(tf, coil, frames, didt)
    obj_k, exact_h, frames_h = _fetch(objective(exact_k), exact_k, frames)
    ex_obj = np.full(n_s, -np.inf)
    ex_obj[keep] = obj_k
    clearances = np.full(n_s, np.nan)
    clearances[keep] = clear_k
    mark("certify")
    best = int(np.argmax(ex_obj))
    k = int(np.flatnonzero(keep == best)[0])
    mark("exact")
    return ContactSearch(
        pose=np.array(frames_h[k]),
        params=np.array(host_x[best]),
        objective=float(ex_obj[best]),
        surrogate=float(host_f[best]),
        E=np.array(exact_h[k]),
        start_params=np.array(host_x),
        start_objective=ex_obj,
        scan_best=math.nan,
        n_scanned=0,
        n_sampled=fld.n_sampled,
        refine_iters=np.array(iters),
        clearance_mm=float(clearances[best]),
    )
