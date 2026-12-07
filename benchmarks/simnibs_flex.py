"""cuNIBS's targeted placement search against SimNIBS 4.6's TmsFlexOptimization.

Backs the comparison with SimNIBS's flexible optimisation in the cuNIBS paper. On
placement_search's 8 subjects at the four targets, for a bent and a flat figure-8 coil, both codes
search for the pose that stimulates the same gray-matter ROI most, with the coil 4 mm from the
scalp. ``Subject.target`` searches the poses whose casing rests on the scalp at that clearance,
within its window, at every handle angle and tilts up to its limit, for the largest magnitude of
the volume-weighted ROI mean E. SimNIBS runs the search ``TmsFlexOptimization`` runs in its E-field
mode, at its default budget: an FEM solve per evaluation, a penalty on a voxelised casing's
overlap with the scalp, and DIRECT then L-BFGS-B over six degrees of freedom about its starting
frame. It runs twice: once for cuNIBS's goal, which is the matched comparison, and once for its
own, the unweighted ROI mean of |E|.

All returned poses are scored by cuNIBS alike: one forward solve to ``REFERENCE_TOLERANCE`` gives
both goals' values, and the exact casing triangles give each pose's clearance. SimNIBS's penalty
is soft, so its poses end closer to the scalp than the clearance asked for; the targeted search is
therefore run again at the clearance each SimNIBS pose reached, which compares the two searches at
equal clearance.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _objective, _run, placement_search
from benchmarks._simnibs import mesh_arrays

COILS = ("MagVenture_C-B70", "MagStim_D70")
RADIUS_MM = 25.0
MAX_TILT_DEG = 20.0
# SimNIBS moves and turns the coil in its starting frame, which is not cuNIBS's window. The
# tangential translations bound the coil's origin by cuNIBS's window radius, as a square, and each
# tilt axis by cuNIBS's tilt limit. The normal translation, which contact fixes for cuNIBS, is left
# free enough for the coil to follow the scalp's fall-off over the window and lift for a tilt.
TRANSLATION_MM = [[-RADIUS_MM, RADIUS_MM], [-RADIUS_MM, RADIUS_MM], [-15.0, 15.0]]
ROTATION_DEG = [[-MAX_TILT_DEG, MAX_TILT_DEG], [-MAX_TILT_DEG, MAX_TILT_DEG], [-180.0, 180.0]]
# TmsFlexOptimization's own defaults, which optimize_e_mag does not share.
DITHER_SKIP = 6
FEM_EVALUATION_CUTOFF = 1000.0
QUICK_BUDGET = {"direct_maxfun": 30, "lbfgs_maxfun": 15}
# What each SimNIBS run maximises: cuNIBS's objective, then SimNIBS's own.
GOALS = ("mean_vector", "mean_magnitude")


def _scores(subject, coil, frames: np.ndarray, roi) -> dict[str, np.ndarray]:
    """Both goals' values at each frame: the magnitude of the volume-weighted ROI mean E and the
    unweighted ROI mean of |E|."""
    import cupy as cp

    out: dict[str, list[float]] = {g: [] for g in GOALS}
    for field in _objective.forward_fields(subject, coil, frames):
        e = field[roi.elem_idx].astype(cp.float64)
        out["mean_vector"].append(float(cp.linalg.norm(roi.weights @ e)))
        out["mean_magnitude"].append(float(cp.linalg.norm(e, axis=1).mean()))
    return {k: np.array(v) for k, v in out.items()}


def _search(subject, coil, roi, clearance_mm: float):
    return subject.target(
        coil,
        roi,
        clearance_mm=clearance_mm,
        radius_mm=RADIUS_MM,
        max_tilt_deg=MAX_TILT_DEG,
        didt=_data.DIDT,
    )


def _case(subject, coil, roi, responses: dict) -> dict:
    from cunibs.placement.clearance import pose_clearances

    found = _search(subject, coil, roi, _data.CLEARANCE_MM)
    theirs = np.stack([responses[g][1]["matrix"] for g in GOALS])
    reached = pose_clearances(subject.context, coil, theirs)
    # The targeted search again at the clearance each SimNIBS pose reached. A pose inside the
    # scalp has no such search.
    matched = {
        g: _search(subject, coil, roi, float(c)).pose.matrix
        for g, c in zip(GOALS, reached, strict=True)
        if c > 0.0
    }
    frames = np.stack([found.pose.matrix, *theirs, *matched.values()])
    scores = _scores(subject, coil, frames, roi)
    at_matched = dict(zip(matched, range(1 + len(GOALS), len(frames)), strict=True))

    def gain(ours: int, sn: int) -> dict:
        """Positive where cuNIBS's pose scores higher."""
        return {k: float(scores[k][ours] / scores[k][sn] - 1.0) for k in GOALS}

    out = {
        "cunibs": {
            "clearance_mm": float(found.pose.clearance_mm),
            "tilt_deg": float(found.pose.tilt_deg),
            **{k: float(scores[k][0]) for k in GOALS},
        }
    }
    for i, g in enumerate(GOALS):
        meta = responses[g][0]
        ranges = [p["range"] for p in meta["parameters"]]
        values = [p["value"] for p in meta["parameters"]]
        out[g] = {
            "clearance_mm": float(reached[i]),
            **{k: float(scores[k][1 + i]) for k in GOALS},
            "center_distance_mm": float(
                np.linalg.norm(theirs[i][:3, 3] - found.pose.matrix[:3, 3])
            ),
            "axis_angle_deg": float(
                np.degrees(
                    np.arccos(np.clip(theirs[i][:3, 2] @ found.pose.matrix[:3, 2], -1.0, 1.0))
                )
            ),
            # A parameter within 0.1% of its range's width of a bound stopped at it.
            "n_at_bound": sum(
                min(v - lo, hi - v) < 1e-3 * (hi - lo)
                for v, (lo, hi) in zip(values, ranges, strict=True)
            ),
            "n_fem_evaluations": meta["n_fem_evaluations"],
            "search_s": meta["timings_s"]["search_s"],
            "total_s": meta["timings_s"]["total_s"],
            "threads": meta["threads"],
            "host": meta["host"],
            "gain": gain(0, 1 + i),
            "gain_at_equal_clearance": gain(at_matched[g], 1 + i) if g in at_matched else None,
        }
    return out


def _summary(cases: list[dict]) -> dict:
    def arm(g: str) -> dict:
        rows = [c[g] for c in cases]
        equal = [r["gain_at_equal_clearance"] for r in rows if r["gain_at_equal_clearance"]]
        return {
            "clearance_mm": _fields.quantiles([r["clearance_mm"] for r in rows]),
            "n_inside": sum(r["clearance_mm"] <= 0.0 for r in rows),
            "n_at_bound": sum(r["n_at_bound"] > 0 for r in rows),
            "center_distance_mm": _fields.quantiles([r["center_distance_mm"] for r in rows]),
            "axis_angle_deg": _fields.quantiles([r["axis_angle_deg"] for r in rows]),
            "gain": {k: _fields.quantiles([r["gain"][k] for r in rows]) for k in GOALS},
            "gain_at_equal_clearance": {
                k: _fields.quantiles([e[k] for e in equal]) for k in GOALS
            },
            "n_cunibs_higher_at_equal_clearance": {
                k: sum(e[k] > 0.0 for e in equal) for k in GOALS
            },
            "search_s": _fields.quantiles([r["search_s"] for r in rows]),
            "total_s": _fields.quantiles([r["total_s"] for r in rows]),
            "n_fem_evaluations": _fields.quantiles([r["n_fem_evaluations"] for r in rows]),
        }

    return {"n_cases": len(cases), **{g: arm(g) for g in GOALS}}


def run(ctx: _run.Context) -> dict | None:
    from cunibs import Coil, Subject
    from cunibs.adm import resolve_target

    subjects, labels, coils = placement_search.subjects(ctx), _data.TARGETS, COILS
    if ctx.quick:
        subjects, labels, coils = ctx.data.subjects[:1], labels[:1], coils[:1]
    budget = QUICK_BUDGET if ctx.quick else {"direct_maxfun": None, "lbfgs_maxfun": None}
    settings = {
        "distance_mm": _data.CLEARANCE_MM,
        "translation_mm": TRANSLATION_MM,
        "rotation_deg": ROTATION_DEG,
        "dither_skip": DITHER_SKIP,
        "fem_evaluation_cutoff": FEM_EVALUATION_CUTOFF,
        **budget,
    }
    loaded = {name: Coil.load(name) for name in coils}

    cases = []
    for sid in subjects:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        mesh = mesh_arrays(subject.mesh)
        for label in labels:
            roi = resolve_target(subject, _objective.cortical_target(subject, path, label))
            roi_tets = roi.elem_idx.get().astype(np.int64)
            for name, coil in loaded.items():
                responses = {
                    g: ctx.simnibs.call(
                        "flex",
                        {"coil": name, "goal": g, "threads": 0, **settings},
                        roi_tets=roi_tets,
                        **mesh,
                    )
                    for g in GOALS
                }
                if any(r is None for r in responses.values()):
                    continue
                case = _case(subject, coil, roi, responses)
                cases.append({"subject": sid, "target": label, "coil": name, **case})
                sn = case["mean_vector"]
                equal = sn["gain_at_equal_clearance"]
                print(
                    f"{sid} {label} {name}: SimNIBS at {sn['clearance_mm']:.2f} mm, cuNIBS "
                    f"{sn['gain']['mean_vector']:+.4f} as searched, "
                    + (f"{equal['mean_vector']:+.4f}" if equal else "none")
                    + f" at equal clearance, {sn['search_s']:.0f} s",
                    flush=True,
                )
        subject.free()
    if not cases:
        return None
    return {
        "subjects": subjects,
        "targets": list(labels),
        "coils": list(coils),
        "forward_tolerance": _objective.REFERENCE_TOLERANCE,
        "cunibs_search": {
            "clearance_mm": _data.CLEARANCE_MM,
            "radius_mm": RADIUS_MM,
            "max_tilt_deg": MAX_TILT_DEG,
        },
        "simnibs_search": settings,
        "all": _summary(cases),
        "by_coil": {
            name: _summary([c for c in cases if c["coil"] == name])
            for name in coils
            if any(c["coil"] == name for c in cases)
        },
        "cases": cases,
    }
