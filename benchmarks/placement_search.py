"""The targeted search against forward solves, a heavier search, and the fixed-offset grid search.

Backs the targeted-search results of the cuNIBS paper. On 8 subjects at four targets and three
coils (a flat figure-8, the bent benchmark coil and a double cone), ``Subject.target`` searches
the resting poses within its window for the largest ROI objective. Each search is checked six
ways, every objective but the repeats' by a forward solve to ``REFERENCE_TOLERANCE``:

- the exact functional at the returned pose, and the lattice surrogate that steered the search;
- a search with four times the headings and twice the population, eight times the poses scored,
  that reads the coil's own dipoles throughout rather than the equivalent ones, as the best pose
  known: it shares neither the default search's budget nor its coil approximation;
- the default search repeated from other random seeds, scored by the exact functional, for how
  far any one search falls short of the best pose any of them found;
- the resting pose over the target electrode with the handle 45 degrees from posterior, the
  placement a study would use without a search, scored by a forward solve;
- a grid of resting poses with the coil aligned to the scalp normal, 49 hotspot positions on a
  5 mm raster in a 20 mm disc times 12 handle angles, scored by the exact functional;
- the same objective maximised over fixed-offset poses (``adm.optimize_placement``, frames 4 mm
  out along the scalp normal), whose pose is measured for clearance and whose claimed objective
  is set against the one the targeted search reached.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from benchmarks import _data, _fields, _objective, _run

N_SUBJECTS = 8
COILS = ("MagStim_D70", "MagVenture_C-B70", "MagStim_DCC")
GRID_RADIUS_MM = 20.0
GRID_SPACING_MM = 5.0
GRID_ANGLE_DEG = 30.0
# The best-known search: four times the headings and twice the population, eight times the poses.
ORACLE = {"n_headings": 32, "population": 256}
# Further default searches per case, each from its own seed.
N_REPEATS = 4


def subjects(ctx: _run.Context) -> list[str]:
    """The subjects of the search cohort, evenly spaced through the dataset."""
    ids = ctx.data.subjects
    return [ids[i * len(ids) // N_SUBJECTS] for i in range(N_SUBJECTS)]


def _own_dipoles(coil):
    """``coil`` as a search reads it when its own dipoles stand in for its equivalent ones."""
    full = dataclasses.replace(coil)
    # Not a public setting: the equivalent set a search reads, positions in metres then moments.
    object.__setattr__(full, "_equivalent", np.hstack([coil.positions_m, coil.moments]))
    return full


def _repeats(subject, coil, roi) -> list[float]:
    """The exact objective of the default search from each of ``N_REPEATS`` other seeds."""
    from cunibs.placement import search

    default = search._SEED
    out = []
    try:
        for k in range(N_REPEATS):
            # Not a public setting: the seed of the search's random draws.
            search._SEED = default + 1 + k
            found = subject.target(coil, roi, clearance_mm=_data.CLEARANCE_MM, didt=_data.DIDT)
            out.append(float(found.objective))
    finally:
        search._SEED = default
    return out


def _grid(subject, coil, roi, clearance_mm: float):
    """The untilted resting poses of the candidate grid, as world frames ``(C, 4, 4)``."""

    from cunibs.placement.contact import (
        build_contact_map,
        contact_clusters,
        contact_frames,
        press_frames,
    )
    from cunibs.placement.search import coil_hotspot_mm

    ctx = subject.context
    hotspot = coil_hotspot_mm(coil)[:2]
    offset = float(np.hypot(*hotspot))
    clusters = contact_clusters(coil)
    cmap = build_contact_map(
        ctx,
        press_frames(ctx, roi.barycenter_mm)[0],
        clearance_mm,
        GRID_RADIUS_MM + offset + clusters.margin_mm,
        GRID_RADIUS_MM + offset + 5.0,
        clusters,
    )
    params = _objective.resting_grid(GRID_RADIUS_MM, GRID_SPACING_MM, GRID_ANGLE_DEG, hotspot)
    frames, _, flags = contact_frames(cmap, clusters, params)
    if int(flags.max()) != 0:
        raise RuntimeError("a candidate pose fell off its contact map")
    return frames


def _rigid_best(subject, coil, roi, target):
    """The fixed-offset grid search over the 49-position disc: its pose and objective."""
    from cunibs.adm import build_reciprocity, optimize_placement

    centers, _, _ = _objective.candidate_frames(subject, target.position_mm)
    recip = build_reciprocity(subject, coil, roi, centers, distance_mm=_data.DISTANCE_MM)
    best = optimize_placement(recip, coil, n_samples=9, didt=_data.DIDT)
    return np.asarray(best.best_pose, dtype=np.float64), float(best.best_objective)


def _case(subject, path, coil, full, label) -> dict:
    import cupy as cp

    from cunibs.adm import resolve_target
    from cunibs.adm.qtree import adjoint_tree_field
    from cunibs.placement.clearance import pose_clearances
    from cunibs.placement.search import exact_functional

    target = _objective.cortical_target(subject, path, label)
    roi = resolve_target(subject, target)

    found = subject.target(coil, roi, clearance_mm=_data.CLEARANCE_MM, didt=_data.DIDT)
    oracle = subject.target(
        full, roi, clearance_mm=_data.CLEARANCE_MM, didt=_data.DIDT, **ORACLE
    )
    repeats = _repeats(subject, coil, roi)

    grid = _grid(subject, coil, roi, _data.CLEARANCE_MM)
    tf = adjoint_tree_field(subject.context, roi)
    grid_exact = cp.asnumpy(
        cp.linalg.norm(exact_functional(tf, coil, grid, _data.DIDT), axis=1)
    )
    rigid_pose, rigid_claimed = _rigid_best(subject, coil, roi, target)
    rigid_clear = float(pose_clearances(subject.context, coil, rigid_pose)[0])

    (standard,) = _data.placements(subject, path, labels=(label,), coil=coil)
    poses = np.stack([found.pose.matrix, oracle.pose.matrix, standard.matrix])
    forward = _objective.forward_objective(
        subject, coil, np.concatenate([poses, cp.asnumpy(grid)]), roi
    )
    at_found, at_oracle, at_standard = forward[:3]
    grid_forward = forward[3:]
    s = found.search
    arrays = {"exact": grid_exact, "forward": grid_forward, "found": float(at_found)}
    return arrays, {
        "target": label,
        "objective": found.objective,
        "forward": float(at_found),
        "choice_error": abs(found.objective - at_found) / at_found,
        "surrogate_error": abs(s.surrogate - found.objective) / found.objective,
        "clearance_mm": float(found.pose.clearance_mm),
        "tilt_deg": float(found.pose.tilt_deg),
        "n_agree": int(s.n_agree),
        "oracle_forward": float(at_oracle),
        # Negative when the search beat the heavier one.
        "gap_to_oracle": float((at_oracle - at_found) / at_oracle),
        # Each search's shortfall from the best exact objective any search of this case reached.
        "repeat_shortfall": [
            float(1.0 - f / max(found.objective, oracle.objective, *repeats))
            for f in (found.objective, *repeats)
        ],
        "grid": _objective.score(grid_exact, grid_forward),
        "gain_over_grid": float((at_found - grid_forward.max()) / grid_forward.max()),
        "gain_over_standard": float((at_found - at_standard) / at_standard),
        "rigid_clearance_mm": rigid_clear,
        "rigid_claimed_over_found": float(rigid_claimed / at_found),
    }


def _map_case(case: dict, a: dict) -> dict:
    """The angle sweep at the best grid position, and every candidate's shortfall from the best
    beside the exact functional's error on it, for fig_adm_decision."""
    n_angles = round(360.0 / GRID_ANGLE_DEG)
    forward, exact = a["forward"], a["exact"]
    top = forward.max()
    position = int(np.argmax(forward)) // n_angles
    err = np.abs(exact - forward) / top
    order = np.argsort(-forward)
    return {
        "subject": case["subject"],
        "coil": case["coil"],
        "target": case["target"],
        "angle_sweep": {
            "deg": (np.arange(n_angles) * GRID_ANGLE_DEG).tolist(),
            "forward": forward.reshape(-1, n_angles)[position].tolist(),
            "exact": exact.reshape(-1, n_angles)[position].tolist(),
            "search_forward": a["found"],
        },
        "by_rank": {
            "shortfall": ((top - forward[order]) / top).tolist(),
            "error": err[order].tolist(),
        },
    }


def _summary(cases: list[dict]) -> dict:
    def q(key):
        return _fields.quantiles([c[key] for c in cases])

    gap = np.array([c["gap_to_oracle"] for c in cases])
    short = np.array([c["repeat_shortfall"] for c in cases]).ravel()
    rigid = np.array([c["rigid_clearance_mm"] for c in cases])
    return {
        "n_cases": len(cases),
        "choice_error": q("choice_error"),
        "surrogate_error": q("surrogate_error"),
        "clearance_mm": q("clearance_mm"),
        "tilt_deg": q("tilt_deg"),
        "gap_to_oracle": q("gap_to_oracle"),
        "n_oracle_better_1e-3": int((gap > 1e-3).sum()),
        "n_agree": _fields.quantiles([c["n_agree"] for c in cases]),
        "repeat_shortfall": {
            "n_searches": int(short.size),
            "median": float(np.median(short)),
            "max": float(short.max()),
            "n_over_1e-3": int((short > 1e-3).sum()),
        },
        "grid_spearman": _fields.quantiles([c["grid"]["spearman"] for c in cases]),
        "grid_median_error": float(np.median([c["grid"]["median_error"] for c in cases])),
        "grid_max_error": float(np.max([c["grid"]["max_error"] for c in cases])),
        "grid_same_pick": sum(c["grid"]["same_pick"] for c in cases),
        "gain_over_standard": q("gain_over_standard"),
        "gain_over_grid": q("gain_over_grid"),
        "n_rigid_inside": int((rigid < 0.0).sum()),
        "rigid_claimed_over_found": q("rigid_claimed_over_found"),
    }


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, Subject

    ids, labels, coils = subjects(ctx), _data.TARGETS, COILS
    if ctx.quick:
        ids, labels, coils = ctx.data.subjects[:1], labels[:1], (_data.COIL,)
    loaded = {name: Coil.load(name) for name in coils}
    full = {name: _own_dipoles(coil) for name, coil in loaded.items()}

    cases, arrays = [], []
    for sid in ids:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        for name, coil in loaded.items():
            for label in labels:
                a, row = _case(subject, path, coil, full[name], label)
                case = {"subject": sid, "coil": name, **row}
                cases.append(case)
                arrays.append(a)
                print(
                    f"{sid} {name} {label}: gap {case['gap_to_oracle']:+.2e}, "
                    f"choice error {case['choice_error']:.1e}, "
                    f"rigid clearance {case['rigid_clearance_mm']:+.2f} mm",
                    flush=True,
                )
        subject.free()

    # The figure shows the benchmark coil's pair where the exact functional errs most.
    own = [i for i, c in enumerate(cases) if c["coil"] == _data.COIL] or list(range(len(cases)))
    worst = max(own, key=lambda i: cases[i]["grid"]["median_error"])
    return {
        "map_case": _map_case(cases[worst], arrays[worst]),
        "coils": list(coils),
        "n_subjects": len(ids),
        "targets": list(labels),
        "forward_tolerance": _objective.REFERENCE_TOLERANCE,
        "grid": {
            "radius_mm": GRID_RADIUS_MM,
            "spacing_mm": GRID_SPACING_MM,
            "n_angles": round(360.0 / GRID_ANGLE_DEG),
        },
        "oracle": dict(ORACLE) | {"coil": "own dipoles"},
        "n_repeats": N_REPEATS,
        "n_solves": sum(c["grid"]["n_candidates"] + 3 for c in cases),
        "all": _summary(cases),
        "by_coil": {name: _summary([c for c in cases if c["coil"] == name]) for name in coils},
        "cases": cases,
    }
