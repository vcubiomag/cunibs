"""The strongest coil pose touching the scalp for a cortical target.

Every pose the search can name rests on the scalp at the clearance (see
:mod:`cunibs.placement.contact`), so it is feasible by construction. A candidate whose origin has
no scalp under it, past the head's outline as the press axis sees it, cannot rest: it ranks last
in its generation. A pose is scored by reciprocity: one adjoint solve per target direction gives
the field ``Q`` whose dot product with the coil's dipole moments, summed at the dipoles, is the
target functional. While searching, the coil is read as a few equivalent dipoles and ``Q`` from
graded lattices sampled, through the tree code, only where some pose reads them
(:mod:`cunibs.placement.field`).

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
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import check_didt, weak_cache
from cunibs.adm.reciprocity import build_reciprocity, evaluate_frames
from cunibs.adm.target import resolve_target
from cunibs.fem.context import context_of
from cunibs.placement.contact import (
    build_contact_map,
    certify_frames,
    coil_reach_mm,
    contact_frames,
    contact_points,
    press_frames,
)
from cunibs.placement.equivalent import equivalent_dipoles, vector_potential
from cunibs.placement.field import R0_MM, coil_arrays, graded_field
from cunibs.placement.pose import check_rest
from cunibs.solver import EvolveSettings, contact_evolve

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.reciprocity import ReciprocityField
    from cunibs.adm.target import ResolvedTarget, Target
    from cunibs.coil import Coil
    from cunibs.fem.context import SolverContext
    from cunibs.placement.contact import ContactMap
    from cunibs.placement.field import GradedField
    from cunibs.simulation import Subject

# Runs closer than this in every parameter (mm and radians) found the same pose.
_SAME_POSE = np.array([0.05, 0.05, 1e-3, 1e-3, 1e-3])
# A best pose this close to the window's edge may have stopped at it.
_RIM_MM = 2.0
# A coil's hotspot is found this deep, about the cortex's depth, in a ball about the size of a head.
_HOTSPOT_DEPTH_MM = 20.0
_BALL_RADIUS_MM = 85.0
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

# A run as the native code holds it (EvolveRun).
RUN = np.dtype(
    [
        ("mean", np.float32, 5),
        ("cov", np.float32, (5, 5)),
        ("factor", np.float32, (5, 5)),
        ("path_c", np.float32, 5),
        ("path_s", np.float32, 5),
        ("best_x", np.float32, 5),
        ("best_f", np.float32),
        ("sigma", np.float32),
        ("width", np.float32),
        ("gen", np.int32),
        ("done", np.int32),
        ("waiting", np.int32),
    ]
)


@dataclass(eq=False)
class ContactSearch:
    """The best pose of a search and what led to it.

    ``params`` are ``(u, v, theta, a, b)`` of the coil's origin in the map frame, its window
    ``radius_mm`` about the press axis bounding its hotspot (see :func:`coil_hotspot_mm`); ``pose``
    is the coil-to-head affine in mm. ``objective`` and ``E`` are exact (the tree-code functional
    at the pose's own dipoles); ``surrogate`` is what the lattices gave for it.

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
    # The pose's least casing-to-scalp distance, exact over the casing triangles, in mm.
    clearance_mm: float = math.nan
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


@weak_cache
def coil_hotspot_mm(coil: Coil) -> npt.NDArray[np.float64]:
    """Where in its own plane a coil stimulates most, ``(x, y)`` in mm: the peak of its vector
    potential's magnitude, which is the induced field's primary part, at the cortex's depth in a
    ball the coil rests on."""
    x, y, z = coil.contact_m.T * 1e3
    centre = (z + np.sqrt(np.maximum(_BALL_RADIUS_MM**2 - x**2 - y**2, 0.0))).max()
    r = _BALL_RADIUS_MM - _HOTSPOT_DEPTH_MM
    lattice = np.arange(-r, r + 1.0)
    x, y = (g.ravel() for g in np.meshgrid(lattice, lattice))
    facing = x**2 + y**2 < r**2
    x, y = x[facing], y[facing]
    at = np.stack([x, y, centre - np.sqrt(r**2 - x**2 - y**2)], axis=1)
    pos, mom = equivalent_dipoles(coil)
    a = vector_potential(cp.asarray(pos), cp.asarray(mom), cp.asarray(at))
    return at[int(cp.argmax(cp.linalg.norm(a, axis=1))), :2]


def coil_lever_mm(coil: Coil) -> float:
    """The root mean square distance of a coil's dipoles from its axis, in mm: how far a radian of
    handle angle or tilt moves them, which puts the search's angles on its positions' scale."""
    pos = np.asarray(coil.positions_m, dtype=np.float64) * 1e3
    return float(np.sqrt((pos[:, :2] ** 2).sum(1).mean()))


def pose_parameters(
    q: npt.ArrayLike, hotspot: npt.ArrayLike, lever_mm: float
) -> npt.NDArray[np.float64]:
    """Poses ``(u, v, theta, a, b)`` from the search's coordinates ``(..., 5)``, all in mm: the
    hotspot's position across the press axis, then the handle angle and the two tilts times the
    lever. The handle angle comes back in ``[0, 2 pi)``."""
    q = np.asarray(q, dtype=np.float64)
    x = q / np.array([1.0, 1.0, lever_mm, lever_mm, lever_mm])
    x[..., :2] = q[..., :2] - _rotate(np.asarray(hotspot), x[..., 2])
    x[..., 2] %= 2.0 * math.pi
    return x


def _finished(
    runs: np.ndarray, before: np.ndarray, lever_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Which live runs to stop, and for each run the better one it has merged with, or itself.
    ``before`` are the runs' best objectives a round ago."""
    mean, width, best_f = runs["mean"].astype(np.float64), runs["width"], runs["best_f"]
    into = np.arange(len(runs))
    stop = np.zeros(len(runs), dtype=bool)
    top = best_f.max()
    kept: list[int] = []
    for r in np.argsort(-best_f, kind="stable"):
        if width[r] >= _NARROW_MM:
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
    return stop & (runs["done"] == 0), into


def evolve(
    fld: GradedField,
    coil: Coil,
    means: npt.ArrayLike,
    sigma_mm: float,
    *,
    population: int,
    radius_mm: float,
    hotspot: npt.ArrayLike,
    lever_mm: float,
    cap_rad: float,
    didt: float,
    search: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """CMA-ES runs from ``means`` ``(R, 5)`` in search coordinates, each with ``population``
    candidates a generation and a first standard deviation ``sigma_mm``, to the end. ``search``
    numbers the call, so that two calls in one search draw differently. Returns the runs'
    :data:`RUN` records, whose ``best_x`` and ``best_f`` are each run's best point and its
    surrogate objective, and for each run the one it merged with, or itself."""
    settings = EvolveSettings(
        population=population,
        lever=lever_mm,
        cap=cap_rad,
        window=radius_mm,
        hx=float(hotspot[0]),
        hy=float(hotspot[1]),
        stop_width=_SIGMA_STOP_MM,
        max_gen=_MAX_GENERATIONS,
        seed=_SEED,
        search=search,
    )
    points, dipoles = contact_points(coil), coil_arrays(coil)
    runs = np.zeros(len(means), dtype=RUN)
    runs["mean"] = runs["best_x"] = means
    runs["cov"] = runs["factor"] = np.eye(5)
    runs["best_f"] = -np.inf
    runs["sigma"] = runs["width"] = sigma_mm
    into = np.arange(len(runs))
    before = runs["best_f"].copy()
    # Generations run in rounds without a host round trip. Between rounds the host samples for the
    # runs that wait at unsampled nodes, as all do at first, and stops the runs that have nothing
    # left to find.
    n_gen = 1
    for _ in range(4 * _MAX_GENERATIONS):
        state = cp.asarray(runs.view(np.int32).reshape(len(runs), -1))
        contact_evolve(
            state,
            settings,
            fld.cmap.native,
            points,
            dipoles.pos,
            dipoles.mom,
            fld.levels,
            R0_MM,
            fld.fine,
            fld.need,
            fld.recip.n_directions,
            float(didt),
            n_gen,
            cp.cuda.get_current_stream().ptr,
        )
        runs = cp.asnumpy(state).view(RUN).reshape(-1)
        n_gen = _ROUND
        stop, merged = _finished(runs, before, lever_mm)
        # A waiting run has not had its round.
        before = np.where(runs["waiting"], before, runs["best_f"])
        into = np.where(stop, merged, into)
        runs["done"] |= stop
        waiting = runs["waiting"] > runs["done"]
        if runs["done"].all():
            return runs, into
        if waiting.any():
            fld.sample_needed()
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
    check_rest(clearance_mm, max_tilt_deg)
    check_didt(didt)
    # A window with no width would grow by half of nothing for ever.
    if not (math.isfinite(radius_mm) and radius_mm > 0.0 and max_radius_mm > 0.0):
        raise ValueError(
            f"radius_mm and max_radius_mm must be positive, got {radius_mm!r} and "
            f"{max_radius_mm!r}."
        )
    if n_headings < 1:
        raise ValueError(f"n_headings must be at least 1, got {n_headings!r}.")
    if population < 2:
        raise ValueError(f"population must be at least 2, got {population!r}.")
    ctx = context_of(subject)
    roi = resolve_target(ctx, target)
    frame = press_frames(ctx, roi.barycenter_mm)[0]
    hotspot = coil_hotspot_mm(coil)
    lever = coil_lever_mm(coil)
    if lever == 0.0:
        raise ValueError(
            "The coil's dipoles all lie on its axis, so turning or tilting it moves none of "
            "them and there is no pose to search for."
        )
    # The farthest from the press axis a pose in the largest window puts the coil's origin.
    origin_mm = max_radius_mm + float(np.hypot(*hotspot))
    cmap = build_contact_map(ctx, frame, clearance_mm, origin_mm + coil_reach_mm(coil))
    radius = min(radius_mm, max_radius_mm)
    recip = build_reciprocity(ctx, roi)
    fld = graded_field(recip, cmap, coil_arrays(coil).reach_mm, origin_mm)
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
        runs, merged = evolve(
            fld,
            coil,
            means,
            sigma,
            population=population,
            radius_mm=radius,
            hotspot=hotspot,
            lever_mm=lever,
            cap_rad=cap,
            didt=didt,
            search=search,
        )
        into = np.concatenate([into, merged + len(found_f)])
        live = np.concatenate([live, np.ones(len(runs), dtype=bool)])
        found_q = np.concatenate([found_q, runs["best_x"]])
        found_f = np.concatenate([found_f, runs["best_f"]])
        found_x.append(pose_parameters(runs["best_x"], hotspot, lever))
        found_gen.append(runs["gen"])
        search += 1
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
    result = _certify(recip, coil, cmap, np.concatenate(found_x), found_f, didt)
    result.generations = generations.astype(np.int32)
    result.n_agree = n_agree
    result.n_scored = int(generations.sum()) * population
    result.radius_mm = radius
    return result


def _certify(
    recip: ReciprocityField,
    coil: Coil,
    cmap: ContactMap,
    x: np.ndarray,
    f: np.ndarray,
    didt: float,
) -> ContactSearch:
    """Move every distinct pose near the best clear of the scalp by the exact casing triangles,
    score it exactly, and return the best."""
    order = np.argsort(-f, kind="stable")
    order = order[f[order] >= f.max() - _CERT_MARGIN * abs(f.max())]
    keep = np.array(_distinct(x, order))
    frames, clear = certify_frames(
        recip.ctx, coil, cmap.clearance_mm, contact_frames(cmap, coil, x[keep])
    )
    e = evaluate_frames(recip, coil, frames, didt)
    exact = np.full(len(x), -np.inf)
    exact[keep] = np.linalg.norm(e, axis=1) if recip.magnitude else e[:, 0]
    k = int(np.argmax(exact[keep]))
    best = int(keep[k])
    return ContactSearch(
        pose=frames[k],
        params=x[best],
        objective=float(exact[best]),
        surrogate=float(f[best]),
        E=e[k],
        run_params=x,
        run_objective=exact,
        generations=np.zeros(len(x), dtype=np.int32),
        n_agree=0,
        n_scored=0,
        clearance_mm=float(clear[k]),
    )
