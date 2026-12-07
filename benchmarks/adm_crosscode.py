"""cuNIBS's reciprocity score against SimNIBS's ADM, both scored against forward solves.

Backs tab:adm-crosscode and the ADM paragraphs of the cuNIBS paper. On placement_search's 8
subjects at the four targets, for a bent and a flat figure-8 coil, SimNIBS builds its ADM candidate
grid and its ROI on cuNIBS's own mesh arrays and returns every candidate as a 4x4 frame, so cuNIBS
evaluates exactly those poses with the functional its targeted search scores poses by: the
reciprocity field from the tree code, summed at the coil's own dipoles. Both codes resolve the ROI
independently, and the two element sets are compared. Each candidate is also solved directly,
which scores both surrogates against the same reference rather than against each other.

ADMlib replaces the coil with a 17x17x2 grid of auxiliary dipoles. A third surrogate runs
cuNIBS's pipeline on that auxiliary coil: if it reproduces SimNIBS's error, the difference between
the codes is the coil approximation and not either finite-element solve.

The fixed-offset candidates of a bent coil put its casing inside the scalp, so every score is
also taken over the candidates whose casing clears the scalp alone.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _measure, _objective, _run, placement_search
from benchmarks._simnibs import mesh_arrays

COILS = ("MagVenture_C-B70", "MagStim_D70")
SURROGATES = ("cunibs", "simnibs", "cunibs_auxiliary_coil")
SEARCH = {"search_radius_mm": 20.0, "resolution_pos_mm": 5.0, "resolution_angle_deg": 30.0}
QUICK_SEARCH = {
    "search_radius_mm": 10.0,
    "resolution_pos_mm": 10.0,
    "resolution_angle_deg": 90.0,
}


def _exact(tf, coil, frames) -> np.ndarray:
    import cupy as cp

    from cunibs.placement.search import exact_functional

    e = exact_functional(tf, coil, cp.asarray(frames, dtype=cp.float64), _data.DIDT)
    return np.linalg.norm(cp.asnumpy(e), axis=1)


def _auxiliary(tf, frames, positions_m, moments) -> np.ndarray:
    """cuNIBS's objective with ADMlib's auxiliary coil, one moment set per rotation.

    ADMlib places the auxiliary grid with the unrotated position frame and takes the rotation from
    the moment set, so each rotation is a coil of its own evaluated at every position.
    """
    from cunibs import Coil

    coils = [Coil(positions_m, np.ascontiguousarray(m)) for m in moments]
    by_rotation = [_exact(tf, c, frames) for c in coils]
    return np.stack(by_rotation, axis=1).reshape(-1)


def _compare(subject, coil, roi, response) -> dict:
    import cupy as cp

    from cunibs.adm.qtree import adjoint_tree_field
    from cunibs.placement.clearance import pose_clearances

    meta, a = response
    frames, position_frames = a["frames"], a["position_frames"]
    simnibs = a["objective"]
    tf = adjoint_tree_field(subject.context, roi)
    cunibs = _exact(tf, coil, frames)
    auxiliary = _auxiliary(tf, position_frames, a["aux_positions_m"], a["aux_moments"])
    forward = _objective.forward_objective(subject, coil, frames, roi)
    clearance = pose_clearances(subject.context, coil, frames)
    _measure.free_pools()

    surrogates = {"cunibs": cunibs, "simnibs": simnibs, "cunibs_auxiliary_coil": auxiliary}
    clear = clearance >= 0.0
    ours = set(cp.asnumpy(roi.elem_idx).tolist())
    theirs = set(a["roi_tets"].tolist())
    same_dipoles = a["dipoles_m"].shape == coil.positions_m.shape
    timings = meta["timings_s"]
    return {
        "pairing": {
            "dipole_position_diff_m": float(np.abs(a["dipoles_m"] - coil.positions_m).max())
            if same_dipoles
            else None,
            "dipole_moment_diff": float(np.abs(a["moments"] - coil.moments).max())
            if same_dipoles
            else None,
            "barycenter_diff_mm": float(
                np.abs(a["barycenters"] - cp.asnumpy(subject.context.tet_barycenters_mm)).max()
            ),
            "roi_elements": {
                "cunibs": len(ours),
                "simnibs": len(theirs),
                "only_cunibs": len(ours - theirs),
                "only_simnibs": len(theirs - ours),
            },
        },
        "n_candidates": len(frames),
        "clearance_mm": {
            "n_inside": int((clearance < 0.0).sum()),
            "min": float(clearance.min()),
            "simnibs_pick": float(clearance[int(np.argmax(simnibs))]),
            "forward_best": float(clearance[int(np.argmax(forward))]),
        },
        "n_simnibs_above_forward": int((simnibs > forward).sum()),
        "vs_forward": {k: _objective.score(v, forward) for k, v in surrogates.items()},
        # Over the candidates whose casing clears the scalp, relative to the best of them.
        "vs_forward_clear": {
            k: _objective.score(v[clear], forward[clear]) for k, v in surrogates.items()
        }
        if clear.sum() > 1
        else None,
        "auxiliary_vs_simnibs_median": float(
            np.median(np.abs(auxiliary - simnibs)) / simnibs.max()
        ),
        "simnibs": {
            "timings_s": timings,
            "total_s": sum(timings.values()),
            "host": meta["host"],
        },
    }


def _summary(rows: list[dict]) -> dict:
    def over(block: str, name: str, key: str) -> list[float]:
        return [r[block][name][key] for r in rows if r[block] is not None]

    out: dict = {"n_cases": len(rows)}
    for block in ("vs_forward", "vs_forward_clear"):
        out[block] = {
            name: {
                "n_cases": len(over(block, name, "median_error")),
                "median_error": _fields.quantiles(over(block, name, "median_error")),
                "max_error": _fields.quantiles(over(block, name, "max_error")),
                "spearman": _fields.quantiles(over(block, name, "spearman")),
                "loss": _fields.quantiles(over(block, name, "loss")),
                "same_pick": int(sum(over(block, name, "same_pick"))),
            }
            for name in SURROGATES
        }
    out["n_candidates"] = sum(r["n_candidates"] for r in rows)
    out["n_simnibs_above_forward"] = sum(r["n_simnibs_above_forward"] for r in rows)
    out["cases_with_inside"] = sum(r["clearance_mm"]["n_inside"] > 0 for r in rows)
    out["simnibs_pick_inside"] = sum(r["clearance_mm"]["simnibs_pick"] < 0.0 for r in rows)
    out["forward_best_inside"] = sum(r["clearance_mm"]["forward_best"] < 0.0 for r in rows)
    out["auxiliary_vs_simnibs_median"] = _fields.quantiles(
        [r["auxiliary_vs_simnibs_median"] for r in rows]
    )
    out["simnibs_total_s"] = _fields.quantiles([r["simnibs"]["total_s"] for r in rows])
    return out


def request(ctx: _run.Context, coil: str, target) -> dict:
    """The parameters of SimNIBS's ADM search for ``coil`` at ``target``."""
    return {
        "coil": coil,
        "didt": _data.DIDT,
        "target_mm": target.position_mm.tolist(),
        "roi_radius_mm": _data.ROI_RADIUS_MM,
        "distance_mm": _data.DISTANCE_MM,
        "solver": "pardiso",
        "threads": 0,
        **(QUICK_SEARCH if ctx.quick else SEARCH),
    }


def run(ctx: _run.Context) -> dict | None:
    from cunibs import Coil, Subject
    from cunibs.adm import resolve_target

    subjects, labels, coils = ctx.data.subjects, _data.TARGETS, COILS
    if ctx.quick:
        subjects, labels, coils = subjects[:1], labels[:1], coils[:1]
    else:
        subjects = placement_search.subjects(ctx)
    loaded = {name: Coil.load(name) for name in coils}

    cases = []
    for sid in subjects:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        mesh = mesh_arrays(subject.mesh)
        for label in labels:
            target = _objective.cortical_target(subject, path, label)
            roi = resolve_target(subject, target)
            for name, coil in loaded.items():
                response = ctx.simnibs.call("adm", request(ctx, name, target), **mesh)
                if response is None:
                    continue
                row = _compare(subject, coil, roi, response)
                cases.append({"subject": sid, "target": label, "coil": name, **row})
                vf = row["vs_forward"]["simnibs"]
                print(
                    f"{sid} {label} {name}: ADM median {vf['median_error']:.2%}, "
                    f"loss {vf['loss']:.2%}, inside {row['clearance_mm']['n_inside']}",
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
        "by_coil": {
            name: _summary([c for c in cases if c["coil"] == name])
            for name in coils
            if any(c["coil"] == name for c in cases)
        },
        "cases": cases,
    }
