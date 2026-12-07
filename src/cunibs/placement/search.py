"""The strongest coil pose touching the scalp for a cortical target.

Every pose the search can name rests on the scalp at the clearance (see
:mod:`cunibs.placement.contact`), so it is feasible by construction. A candidate whose origin has
no scalp under it, past the head's outline as the press axis sees it, cannot rest: it ranks last
in its generation. A pose is scored by
reciprocity: one adjoint solve per target direction gives the field ``Q`` whose dot product with
the coil's dipole moments, summed at the dipoles, is the target functional. While searching, the
coil is read as a few equivalent dipoles and ``Q`` from graded lattices sampled, through the tree
code, only where some pose reads them (:mod:`cunibs.placement.field`).

The functional falls as the coil is lifted, so a pose's score is the least of the scores it would
have were each of its contact points alone to hold it off the scalp. Its maxima are corners where
several of those meet, which a gradient or a fitted quadratic does not describe. The search is
therefore CMA-ES (Hansen and Ostermeier 2001), which ranks candidates and fits its covariance to
the ridges: several runs over the window, one per handle heading, each generation scored in one
launch on the device. A run that has merged with a better one, cannot reach it, or no longer gains
stops early, and a best pose only one run reached is tried for again from other headings. The runs'
best poses are then scored exactly, through the tree code at the coil's own dipoles.
"""

from __future__ import annotations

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
from cunibs.placement.equivalent import vector_potential
from cunibs.placement.field import (
    UNSAMPLED,
    coil_arrays,
    evolve_poses,
    evolve_state,
    graded_field,
)
from cunibs.solver import CONTACT_HINTS

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.target import ResolvedTarget, Target
    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext
    from cunibs.simulation import Subject

# Runs closer than this in every parameter (mm and radians) found the same pose.
_SAME_POSE = np.array([0.05, 0.05, 1e-3, 1e-3, 1e-3])
# A best pose this close to the window's edge may have stopped at it.
_RIM_MM = 2.0
# A coil's hotspot is taken this far below its lowest contact point: about the cortex's depth.
_HOTSPOT_DEPTH_MM = 20.0
# The exact functional's dipoles are grouped for the tree code in cubes this size, a warp's worth of
# them in each.
_EXACT_GROUP_MM = 12.0
_hotspot_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Poses more than this fraction below the best surrogate are not certified: between poses the
# surrogate's error varies by a fraction of this.
_CERT_MARGIN = 0.003
# A run starts with this fraction of the window's radius as its standard deviation, and is done
# when its largest coordinate's standard deviation falls below the stop, or after the generation
# limit. A tighter stop moved no result on 96 cases.
_SIGMA_FRACTION = 1.0 / 3.0
_SIGMA_STOP_MM = 0.05
_MAX_GENERATIONS = 300
# Generations between host checks.
_ROUND = 8
# Runs whose surrogate is within this fraction of the best agree with it.
_AGREE = 1e-3
# Narrower than _NARROW_MM a run is in the basin it will end in. It stops when its mean lies this
# near a better narrow run's, beside their widths, for it has merged with it; when it is still this
# fraction below the best, which it will not reach; or when a whole round gained it less than this.
_NARROW_MM = 1.0
_MERGED_MM = 0.5
_HOPELESS = 0.03
_STALLED = 3e-5
# A best pose that fewer runs than this reached is not yet trusted: the search runs again from other
# headings, up to this many times.
_CONFIRM = 2
_EXTRA_BATCHES = 2
# Runs that reached the rim within this many mm and radians of handle of each other reached it at
# the same place.
_SAME_RIM = (3.0, math.radians(10.0))
_SEED = 0x63756E69


@dataclass(eq=False)
class ContactSearch:
    """The best pose of a search and what led to it.

    ``params`` are ``(u, v, theta, a, b)`` of the coil's origin in the map frame, its window
    ``radius_mm`` about the press axis bounding its hotspot (see :func:`coil_hotspot_mm`); ``pose``
    is the coil-to-head affine in mm. ``objective`` and ``E`` are exact (the tree-code functional at the
    pose's own dipoles); ``surrogate`` is what the lattices gave for it.

    ``run_params`` and ``run_objective`` are each run's best pose and its exact objective
    (``-inf`` for a run too far below the best to be scored exactly), a run continued into a grown
    window counted again, and ``n_agree`` counts the runs whose best came within 0.1% of the best
    of all: runs start from different handle headings and draw independently, so their agreement
    is evidence that the pose is the window's best.
    """

    pose: npt.NDArray[np.float64]
    params: npt.NDArray[np.float64]
    objective: float
    surrogate: float
    E: npt.NDArray[np.float64]
    run_params: npt.NDArray[np.float64]
    run_objective: npt.NDArray[np.float64]
    generations: npt.NDArray[np.int32]
    n_agree: int
    n_scored: int
    n_sampled: int
    # The pose's least casing-to-scalp distance, exact over the casing triangles, in mm.
    clearance_mm: float = math.nan
    # Wall time of each stage, in ms, each ending in a device synchronisation.
    timings: dict[str, float] = field(default_factory=dict)
    # The window the search settled on.
    radius_mm: float = math.nan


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


def _distinct(params: np.ndarray, order: np.ndarray) -> list[int]:
    """``order``, best first, less every pose that is the same as one already taken."""
    cand = params[np.asarray(order, dtype=np.int64)]
    alive = np.ones(len(cand), dtype=bool)
    picked: list[int] = []
    while alive.any():
        k = int(np.argmax(alive))
        picked.append(int(order[k]))
        turn = np.abs((cand[:, 2] - cand[k, 2] + math.pi) % (2 * math.pi) - math.pi)
        delta = np.abs(cand - cand[k])
        delta[:, 2] = turn
        alive &= np.any(delta > _SAME_POSE, axis=1)
    return picked


def _agreeing(f: np.ndarray, into: np.ndarray, live: np.ndarray) -> int:
    """How many live runs ended within :data:`_AGREE` of the best of them, a merged run where it
    merged."""
    while (into != into[into]).any():
        into = into[into]
    top = f[live].max()
    return int((live & (np.maximum(f, f[into]) >= top - _AGREE * abs(top))).sum())


def _apart(q: np.ndarray, f: np.ndarray, on_rim: np.ndarray, lever_mm: float) -> np.ndarray:
    """The rim runs' best points, best first, less every one within a few mm and degrees of handle
    of one already taken: runs that reached the rim at the same place go on as one."""
    order = [k for k in np.argsort(-f, kind="stable") if on_rim[k]]
    picked: list[int] = []
    for k in order:
        d = q[picked] - q[k] if picked else np.zeros((0, 5))
        turn = np.abs((d[:, 2] / lever_mm + math.pi) % (2 * math.pi) - math.pi)
        near = (np.hypot(d[:, 0], d[:, 1]) <= _SAME_RIM[0]) & (turn <= _SAME_RIM[1])
        if not near.any():
            picked.append(int(k))
    return q[picked]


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
        a = vector_potential(pos, mom, pts)
        k = int(cp.argmax(cp.linalg.norm(a, axis=1)))
        best = np.array([grid[k, 0], grid[k, 1], 0.0])
        lo, hi = best[:2] - 2.0 * step, best[:2] + 2.0 * step
        step /= 4.0
    _hotspot_cache[coil] = best
    return best


def coil_lever_mm(coil: Coil) -> float:
    """The root mean square distance of a coil's dipoles from its axis, in mm: how far a radian of
    handle angle or tilt moves them, which puts the search's angles on its positions' scale."""
    pos = np.asarray(coil.positions_m, dtype=np.float64) * 1e3
    return float(np.sqrt((pos[:, :2] ** 2).sum(1).mean()))


def exact_functional(tf, coil: Coil, frames: cp.ndarray, didt: float) -> cp.ndarray:
    """``(P, D)`` the functional of world frames through the tree code at the placed dipoles."""
    pos = cp.asarray(coil.positions_m * 1e3)
    mom = cp.asarray(coil.moments)
    turn = frames[:, :3, :3].transpose(0, 2, 1)
    s = cp.matmul(pos[None], turn) + frames[:, None, :3, 3]
    m = cp.matmul(mom[None], turn)
    q = tf.at(s.reshape(-1, 3), group_mm=_EXACT_GROUP_MM).astype(cp.float64)
    q = q.reshape(frames.shape[0], pos.shape[0], tf.n_directions, 3)
    return didt * (q * m[:, :, None, :]).sum(axis=(1, 3))


def search_coordinates(
    params: npt.ArrayLike, hotspot: npt.ArrayLike, lever_mm: float
) -> npt.NDArray[np.float64]:
    """Poses ``(..., 5)`` in the search's coordinates, all in mm: the hotspot's position across
    the press axis, then the handle angle and the two tilts times the lever."""
    x = np.asarray(params, dtype=np.float64)
    q = x * np.array([1.0, 1.0, lever_mm, lever_mm, lever_mm])
    q[..., :2] = x[..., :2] + _rotate(np.asarray(hotspot), x[..., 2])
    return q


def pose_parameters(
    q: npt.ArrayLike, hotspot: npt.ArrayLike, lever_mm: float
) -> npt.NDArray[np.float64]:
    """The inverse of :func:`search_coordinates`, the handle angle in ``[0, 2 pi)``."""
    q = np.asarray(q, dtype=np.float64)
    x = q / np.array([1.0, 1.0, lever_mm, lever_mm, lever_mm])
    x[..., :2] = q[..., :2] - _rotate(np.asarray(hotspot), x[..., 2])
    x[..., 2] %= 2.0 * math.pi
    return x


def _finished(
    mean: np.ndarray,
    width: np.ndarray,
    best_f: np.ndarray,
    before: np.ndarray,
    done: np.ndarray,
    lever_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Which live runs to stop, and for each run the better one it has merged with, or itself.
    ``before`` are the runs' best objectives a round ago."""
    narrow = width < _NARROW_MM
    into = np.arange(len(mean))
    stop = np.zeros(len(mean), dtype=bool)
    top = best_f.max()
    kept: list[int] = []
    for r in np.argsort(-best_f, kind="stable"):
        if not narrow[r]:
            continue
        for q in kept:
            d = np.abs(mean[r] - mean[q])
            d[2] = min(d[2] % (2.0 * math.pi * lever_mm), -d[2] % (2.0 * math.pi * lever_mm))
            if d.max() <= _MERGED_MM + 2.0 * max(width[r], width[q]):
                into[r] = q
                break
        else:
            kept.append(int(r))
        stop[r] = (
            into[r] != r
            or best_f[r] < top - _HOPELESS * abs(top)
            or (np.isfinite(before[r]) and best_f[r] <= before[r] + _STALLED * abs(best_f[r]))
        )
    return stop & ~done.astype(bool), into


def evolve(
    fld,
    clusters,
    dipoles,
    means: npt.ArrayLike,
    sigma_mm: float,
    *,
    population: int,
    radius_mm: float,
    hotspot: npt.ArrayLike,
    lever_mm: float,
    cap_rad: float,
    didt: float,
    magnitude: bool,
    search: int = 0,
) -> dict[str, cp.ndarray]:
    """CMA-ES runs from ``means`` ``(R, 5)`` in search coordinates, each with ``population``
    candidates a generation and a first standard deviation ``sigma_mm``, to the end. ``search``
    numbers the call, so that two calls in one search draw differently. Returns the runs' state:
    ``best_x`` and ``best_f`` are each run's best point and its surrogate objective, and ``into``
    the run each merged with, or itself."""
    state = evolve_state(means, sigma_mm, population)

    def step(n_gen: int, mark: bool = False) -> None:
        evolve_poses(
            fld,
            clusters,
            dipoles,
            state,
            didt,
            magnitude,
            lever_mm,
            cap_rad,
            radius_mm,
            hotspot,
            _SIGMA_STOP_MM,
            _MAX_GENERATIONS,
            _SEED,
            search,
            n_gen,
            mark,
        )

    into = np.arange(len(state["mean"]))
    before = np.full(len(into), -np.inf)
    # Generations run in rounds without a host round trip. Between rounds the host samples for
    # the runs that wait at unsampled nodes, every run starting out waiting, and stops the runs
    # that have nothing left to find.
    for _ in range(4 * _MAX_GENERATIONS):
        done, flags, mean, width, best_f = _fetch(
            *(state[k] for k in ("done", "flags", "mean", "width", "best_f"))
        )
        if (flags & ~UNSAMPLED).any():
            raise RuntimeError(f"the search faulted: flags {np.unique(flags)}")
        stop, merged = _finished(mean.astype(np.float64), width, best_f, before, done, lever_mm)
        # A waiting run has not had its round.
        before = np.where(flags != 0, before, best_f)
        into = np.where(stop, merged, into)
        if stop.any():
            state["done"][cp.asarray(stop)] = 1
        if (done.astype(bool) | stop).all():
            state["into"] = into
            return state
        if flags.any():
            step(0, mark=True)
            fld.sample_needed()
            state["flags"][:] = 0
        step(_ROUND)
    raise RuntimeError("the search did not finish.")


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
    n_headings: int = 8,
    population: int = 128,
) -> ContactSearch:
    """The pose touching the scalp that maximises the target functional within ``radius_mm`` of
    the scalp point nearest the target, with tilt at most ``max_tilt_deg`` from the scalp.

    ``n_headings`` runs start over the press axis with the handle at evenly spaced angles, each
    with ``population`` candidates a generation. When the best pose lies on the window's rim the
    optimum may lie past it, so the window grows by half again, up to ``max_radius_mm``, and the
    runs that stopped on the rim go on from their best poses, those that stopped at the same
    place as one. A best pose that only one run reached is not trusted: further runs start from
    other headings until two agree, at most twice. The contact map, normals and field lattices
    are built once for the largest window, so a grown window keeps every node already sampled.

    The window bounds the coil's hotspot, not its origin, and the origin must have scalp under
    it. Raises ``ValueError`` when no pose in the window does."""
    if n_headings < 1:
        raise ValueError(f"n_headings must be at least 1, got {n_headings!r}.")
    if population < CONTACT_HINTS:
        raise ValueError(f"population must be at least {CONTACT_HINTS}, got {population!r}.")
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
    lever = coil_lever_mm(coil)
    offset = float(np.hypot(*hotspot))
    clusters = contact_clusters(coil.contact_m)
    dipoles = coil_arrays(coil)
    cmap = build_contact_map(
        ctx,
        frame,
        clearance_mm,
        max_radius_mm + offset + clusters.margin_mm,
        max_radius_mm + offset + 5.0,
        clusters,
    )
    radius = min(radius_mm, max_radius_mm)
    mark("contact map")
    source_tree(ctx)
    tf = adjoint_tree_field(ctx, roi)
    mark("adjoint")
    reach = dipoles.reach_mm
    fld = graded_field(tf, cmap, reach, max_radius_mm + offset)
    mark("field")
    cap = math.radians(max_tilt_deg)

    def headings(turn: float) -> np.ndarray:
        q = np.zeros((n_headings, 5))
        q[:, 2] = lever * 2.0 * math.pi * (np.arange(n_headings) + turn) / n_headings
        return q

    means, sigma = headings(0.0), _SIGMA_FRACTION * radius
    found_x: list[np.ndarray] = []
    found_q, found_f, found_gen = np.zeros((0, 5)), np.zeros(0), []
    into, live = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    search = extra = 0
    while True:
        state = evolve(
            fld,
            clusters,
            dipoles,
            means,
            sigma,
            population=population,
            radius_mm=radius,
            hotspot=hotspot,
            lever_mm=lever,
            cap_rad=cap,
            didt=didt,
            magnitude=roi.magnitude,
            search=search,
        )
        best_q, best_f, gens = _fetch(state["best_x"], state["best_f"], state["gen"])
        into = np.concatenate([into, state["into"] + len(found_f)])
        live = np.concatenate([live, np.ones(len(best_f), dtype=bool)])
        found_q = np.concatenate([found_q, best_q.astype(np.float64)])
        found_f = np.concatenate([found_f, best_f])
        found_x.append(pose_parameters(best_q, hotspot, lever))
        found_gen.append(np.array(gens))
        search += 1
        mark("search")
        if not np.isfinite(found_f.max()):
            raise ValueError(
                f"no pose with the coil's hotspot within {radius:g} mm of the target has scalp "
                "under the coil's origin."
            )
        on_rim = live & (_hotspot_rho(np.concatenate(found_x), hotspot) > radius - _RIM_MM)
        n_agree = _agreeing(found_f, into, live)
        if radius < max_radius_mm and on_rim[int(np.argmax(np.where(live, found_f, -np.inf)))]:
            # The runs that stopped on the rim go on from there into the wider window, spread by
            # the width added; the others found maxima the wider window does not move.
            grown = min(1.5 * radius, max_radius_mm)
            means = _apart(found_q, found_f, on_rim, lever)
            sigma = _SIGMA_FRACTION * (grown - radius)
            live &= ~on_rim
            radius = grown
        elif n_agree < _CONFIRM and extra < _EXTRA_BATCHES:
            extra += 1
            means, sigma = headings(extra / (_EXTRA_BATCHES + 1.0)), _SIGMA_FRACTION * radius
        else:
            break
    generations = np.concatenate(found_gen)
    result = _certify(
        ctx,
        coil,
        tf,
        cmap,
        clusters,
        np.concatenate(found_x),
        found_f,
        didt,
        roi.magnitude,
    )
    mark("certify")
    result.generations = generations.astype(np.int32)
    result.n_agree = n_agree
    result.n_scored = int(generations.sum()) * population
    result.n_sampled = fld.n_sampled
    result.timings = timings
    result.radius_mm = radius
    return result


def _certify(ctx, coil, tf, cmap, clusters, x, f, didt, magnitude) -> ContactSearch:
    """Lift every distinct pose near the best clear by the exact casing triangles, score it
    exactly, and return the best."""
    n = len(x)
    order = np.argsort(-f, kind="stable")
    order = order[f[order] >= f.max() - _CERT_MARGIN * abs(f.max())]
    keep = np.array(_distinct(x, order))
    frames, _, flags = contact_frames(cmap, clusters, cp.asarray(x[keep]))
    if coil.casing_m is not None:
        frames, clear_k = certify_frames(
            ctx, certificate_casing(coil.casing_m), cmap.clearance_mm, frames
        )
    else:
        clear_k = np.full(len(keep), np.nan)
    exact_k = exact_functional(tf, coil, frames, didt)
    obj_k = cp.linalg.norm(exact_k, axis=1) if magnitude else exact_k[:, 0]
    obj_k, exact_h, frames_h, bad = _fetch(obj_k, exact_k, frames, flags.max())
    if bad != 0:
        raise RuntimeError(
            f"a pose fell off the contact map: flags {cp.asnumpy(cp.unique(flags))}"
        )
    exact = np.full(n, -np.inf)
    exact[keep] = obj_k
    k = int(np.argmax(obj_k))
    best = int(keep[k])
    return ContactSearch(
        pose=np.array(frames_h[k]),
        params=np.array(x[best]),
        objective=float(obj_k[k]),
        surrogate=float(f[best]),
        E=np.array(exact_h[k]),
        run_params=np.array(x),
        run_objective=exact,
        generations=np.zeros(n, dtype=np.int32),
        n_agree=0,
        n_scored=0,
        n_sampled=0,
        clearance_mm=float(np.asarray(clear_k)[k]),
    )
