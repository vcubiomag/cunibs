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
the ridges: several runs, one per handle heading, start over the target and spread over the
window, a generation of all of them scored in one launch on the device. The best poses they reach
are then scored exactly, through the tree code at the coil's own dipoles.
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
from cunibs.placement.contact import (
    build_contact_map,
    certify_frames,
    coil_reach_mm,
    contact_frames,
    press_frames,
)
from cunibs.placement.equivalent import equivalent_dipoles, vector_potential
from cunibs.placement.field import R0_MM, coil_arrays, graded_field
from cunibs.placement.pose import CoilPose, check_rest
from cunibs.solver import EvolveSettings, contact_evolve

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.adm.target import ResolvedTarget, Target
    from cunibs.coil import Coil
    from cunibs.fem.context import SolverContext
    from cunibs.placement.field import GradedField

# A coil's hotspot is found this deep, about the cortex's depth, in a ball about the size of a head.
_HOTSPOT_DEPTH_MM = 20.0
_BALL_RADIUS_MM = 85.0
# A run starts with this fraction of the window's radius as its standard deviation, and is done
# when its largest coordinate's standard deviation falls below the stop, or after the generation
# limit. A tighter stop follows the surrogate's error rather than the functional.
_SIGMA_FRACTION = 1.0 / 3.0
_SIGMA_STOP_MM = 0.5
_MAX_GENERATIONS = 300
# Generations between host round trips.
_ROUND = 8
# Runs whose surrogate comes within this fraction of the best agree with it and are scored exactly:
# from one pose to another the surrogate's error varies by less.
_AGREE = 3e-3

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
        ("gen", np.int32),
        ("done", np.int32),
        ("waiting", np.int32),
    ]
)


@dataclass(frozen=True, eq=False)
class TargetedPlacement:
    """The strongest pose a search found for a target.

    ``pose`` rests on the scalp at the search's clearance and carries its exact clearance and its
    tilt from the scalp normal. ``E`` is the target functional there in V/m at the search's
    ``didt``, at the coil's own dipoles: one component per adjoint direction, ``(1,)`` for a
    directional target and ``(3,)`` for a magnitude target. ``objective`` is what the search
    maximised, the component along the target direction or the magnitude, and ``surrogate`` the
    approximation of it that steered the search there.

    ``n_agree`` of the search's ``n_runs`` runs came within 0.3% of the best. They start from
    different handle headings and draw independently, so their agreement is evidence that the pose
    is the window's best.
    """

    pose: CoilPose
    objective: float
    E: npt.NDArray[np.float64]
    target: ResolvedTarget
    didt: float
    surrogate: float
    n_agree: int
    n_runs: int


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
    x = np.asarray(q, dtype=np.float64) / np.array([1.0, 1.0, lever_mm, lever_mm, lever_mm])
    c, s = np.cos(x[..., 2]), np.sin(x[..., 2])
    hx, hy = np.asarray(hotspot)
    x[..., :2] -= np.stack([c * hx - s * hy, s * hx + c * hy], axis=-1)
    x[..., 2] %= 2.0 * math.pi
    return x


def evolve(
    fld: GradedField,
    coil: Coil,
    means: npt.ArrayLike,
    sigma_mm: float,
    *,
    population: int,
    radius_mm: float,
    cap_rad: float,
    didt: float,
    seed: int = 0,
) -> np.ndarray:
    """CMA-ES runs from ``means`` ``(R, 5)`` in search coordinates (see :func:`pose_parameters`),
    each with ``population`` candidates a generation and a first standard deviation ``sigma_mm``,
    to the end. Returns their :data:`RUN` records, whose ``best_x`` and ``best_f`` are each run's
    best point and its surrogate objective."""
    hx, hy = coil_hotspot_mm(coil).tolist()
    settings = EvolveSettings(
        population=population,
        lever=coil_lever_mm(coil),
        cap=cap_rad,
        window=radius_mm,
        hx=hx,
        hy=hy,
        stop=_SIGMA_STOP_MM,
        max_gen=_MAX_GENERATIONS,
        seed=seed,
    )
    points, dipoles = fld.cmap.points(coil), coil_arrays(coil)
    runs = np.zeros(len(np.asarray(means)), dtype=RUN)
    runs["mean"] = means
    runs["cov"] = runs["factor"] = np.eye(5)
    runs["best_f"] = -np.inf
    runs["sigma"] = sigma_mm
    state = cp.asarray(np.frombuffer(runs, dtype=np.int32).reshape(len(runs), -1))
    # Generations run in rounds without a host round trip. Between rounds the host samples the
    # field for the runs that wait at unsampled nodes, as all do at first.
    n_gen = 1
    for _ in range(2 * _MAX_GENERATIONS):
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
        if runs["done"].all():
            return runs
        if runs["waiting"].any():
            fld.sample_needed()
        n_gen = _ROUND
    raise RuntimeError("the search did not finish.")


def search_contact(
    ctx: SolverContext,
    coil: Coil,
    target: Target | ResolvedTarget,
    *,
    clearance_mm: float,
    radius_mm: float,
    max_tilt_deg: float,
    didt: float,
    n_headings: int,
    population: int,
    seed: int,
) -> TargetedPlacement:
    """The pose touching the scalp that maximises the target functional, as
    :meth:`~cunibs.Subject.target` describes."""
    check_rest(clearance_mm, max_tilt_deg)
    check_didt(didt)
    if not (math.isfinite(radius_mm) and radius_mm > 0.0):
        raise ValueError(f"radius_mm must be positive and finite, got {radius_mm!r}.")
    if n_headings < 1:
        raise ValueError(f"n_headings must be at least 1, got {n_headings!r}.")
    if population < 2:
        raise ValueError(f"population must be at least 2, got {population!r}.")
    roi = resolve_target(ctx, target)
    hotspot, lever = coil_hotspot_mm(coil), coil_lever_mm(coil)
    if lever == 0.0:
        raise ValueError(
            "The coil's dipoles all lie on its axis, so turning or tilting it moves none of "
            "them and there is no pose to search for."
        )
    frame = press_frames(ctx, roi.barycenter_mm)[0]
    # The farthest from the press axis a pose in the window puts the coil's origin.
    origin_mm = radius_mm + float(np.hypot(*hotspot))
    cmap = build_contact_map(
        ctx, frame, clearance_mm, origin_mm + coil_reach_mm(coil), fine=True
    )
    recip = build_reciprocity(ctx, roi)
    starts = np.zeros((n_headings, 5))
    starts[:, 2] = lever * 2.0 * math.pi * np.arange(n_headings) / n_headings
    runs = evolve(
        graded_field(recip, cmap, coil_arrays(coil).reach_mm, origin_mm),
        coil,
        starts,
        _SIGMA_FRACTION * radius_mm,
        population=population,
        radius_mm=radius_mm,
        cap_rad=math.radians(max_tilt_deg),
        didt=didt,
        seed=seed,
    )
    top = float(runs["best_f"].max())
    if not math.isfinite(top):
        raise ValueError(
            f"no pose with the coil's hotspot within {radius_mm:g} mm of the target has scalp "
            "under the coil's origin."
        )
    near = runs[runs["best_f"] >= top - _AGREE * abs(top)]
    x = pose_parameters(near["best_x"], hotspot, lever)
    frames, clear = certify_frames(ctx, coil, clearance_mm, contact_frames(cmap, coil, x))
    e = evaluate_frames(recip, coil, frames, didt)
    objective = np.linalg.norm(e, axis=1) if recip.magnitude else e[:, 0]
    best = int(np.argmax(objective))
    return TargetedPlacement(
        pose=CoilPose._placed(
            frames[best],
            clear[best],
            math.degrees(math.hypot(*x[best, 3:])),
            certified=(coil, ctx),
        ),
        objective=float(objective[best]),
        E=e[best],
        target=roi,
        didt=float(didt),
        surrogate=float(near["best_f"][best]),
        n_agree=len(near),
        n_runs=len(runs),
    )
