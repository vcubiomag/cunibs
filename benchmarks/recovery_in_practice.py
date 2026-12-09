"""How the recovery rule moves the quantities a TMS study reports, over the cohort and 25 coils.

Backs the recovery paper's payoff table, fig_budget, fig_displacement(a) and the results around
them. Every subject-target pair is solved under each of the four rules, and each rule is compared
with ``harmonic``: the median change in peak |E|, the 99.9th percentile, the ROI mean and
focality, and in how many pairs the rule's peak is the lower one; the median peak displacement
with 95% bootstrap intervals; the share of pairs whose peak stays in the same element, the number
whose peak moves more than ``FAR_MM`` and the largest displacement. The displacements are reported
for every pair of rules, not only pairs with ``harmonic``.

All quantities are over gray matter, volume weighted. The center of gravity is the volume- and
|E|-weighted centroid of elements above half the 99.9th percentile, and focality the volume above
that threshold. The ROI is a 10 mm ball centred 20 mm inward from the scalp point nearest
the target electrode. Intervals resample subjects, not pairs, because a subject's four targets
share a mesh.

``near_ties`` asks whether a peak that moved more than ``FAR_MM`` jumped between two nearly equal
maxima. Over those pairs it gives how far ``harmonic``'s field at the rule's peak falls below
``harmonic``'s own peak, and how far the rule's field at ``harmonic``'s peak falls below the rule's
own peak, in percent.

``roi_by_mode`` is the relative change of each rule's median ROI mean from ``harmonic``'s, which
the error-in-context table places beside the cross-code, mesh and conductivity terms.

``coils`` repeats the displacement from ``harmonic`` with each of the 25 bundled coils, each at
its own resting placement (skipped in quick mode). A coil's footprint is the larger in-plane
extent of its dipole set. A coil dependence is only shown when the interquartile range of the
per-coil medians exceeds the width of one coil's own bootstrap interval, which
``iqr_over_ci_width`` measures.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from benchmarks import _data, _fields, _measure, _run
from cunibs import RECOVERY_MODES as MODES

PAIRS = tuple(combinations(MODES, 2))
QUANTITIES = ("peak", "p99.9", "roi_mean", "focality")
RESAMPLES = 10_000
FAR_MM = 10.0


def _metrics(result, roi: str) -> dict:
    s = result.summary
    gm = np.flatnonzero(result.tet_tags == _data.GRAY_MATTER)
    m = result.magnE[gm].astype(np.float64)
    above = m >= 0.5 * s["distribution"]["p99.9"]
    w = (m * result.vols[gm])[above]
    return {
        "peak": s["peak_magnE"],
        "p99.9": s["distribution"]["p99.9"],
        "roi_mean": result.roi_means[roi],
        "focality": s["focality_m3"]["0.5"],
        "peak_mm": s["peak_location_mm"].tolist(),
        "peak_element": int(gm[np.argmax(m)]),
        "cog_mm": (w @ result.barycenters_mm[gm][above] / w.sum()).tolist(),
    }


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


def _subject(sid, path, coils):
    from cunibs import Subject

    subject = Subject.from_mesh(path)
    placements = _data.placements(subject, path)
    rois = dict(zip(_data.TARGETS, _data.rois(subject, path), strict=True))
    primary = coils[_data.COIL]
    cases = [{"subject": sid, "target": t, "modes": {}} for t in _data.TARGETS]
    magn = [{} for _ in cases]
    for mode in MODES:
        results = subject.iter_simulate(
            primary, placements, _data.DIDT, magnitude=True, recovery=mode, record_rois=rois
        )
        for case, m, r in zip(cases, magn, results, strict=True):
            case["modes"][mode] = _metrics(r, case["target"])
            m[mode] = r.magnE
    for case, m in zip(cases, magn, strict=True):
        h = case["modes"]["harmonic"]["peak_element"]
        for mode in MODES[:3]:
            own = case["modes"][mode]["peak_element"]
            case["modes"][mode]["harmonic_at_peak"] = float(
                m["harmonic"][own] / m["harmonic"][h]
            )
            case["modes"][mode]["at_harmonic_peak"] = float(m[mode][h] / m[mode][own])

    sweep = {_data.COIL: [{m: c["modes"][m]["peak_mm"] for m in MODES} for c in cases]}
    for name, coil in coils.items():
        if name == _data.COIL:
            continue
        rests = _data.placements(subject, path, coil=coil)
        peaks = [{} for _ in rests]
        for mode in MODES:
            results = subject.iter_simulate(coil, rests, recovery=mode)
            for p, r in zip(peaks, results, strict=True):
                p[mode] = r.summary["peak_location_mm"]
        sweep[name] = peaks

    subject.free()
    return cases, sweep


def median_ci(values, groups) -> dict:
    """Median, with a 95% interval from resampling whole groups."""
    by = {}
    for g, v in zip(groups, values, strict=True):
        by.setdefault(g, []).append(v)
    blocks = np.array(list(by.values()))
    picks = np.random.default_rng(0).integers(0, len(blocks), (RESAMPLES, len(blocks)))
    lo, hi = np.percentile(np.median(blocks[picks].reshape(RESAMPLES, -1), axis=1), [2.5, 97.5])
    return {"median": float(np.median(values)), "ci95": [float(lo), float(hi)]}


def _displacements(cases, groups) -> dict:
    out = {}
    for a, b in PAIRS:
        peak = np.array(
            [_dist(c["modes"][a]["peak_mm"], c["modes"][b]["peak_mm"]) for c in cases]
        )
        cog = np.array([_dist(c["modes"][a]["cog_mm"], c["modes"][b]["cog_mm"]) for c in cases])
        out[f"{a}__vs__{b}"] = {
            "peak_shift_mm": _fields.quantiles(peak) | median_ci(peak, groups),
            "frac_same_element": float(np.mean(peak == 0)),
            "n_peak_far": int(np.sum(peak > FAR_MM)),
            "cog_shift_mm": _fields.quantiles(cog) | median_ci(cog, groups),
        }
    return out


def _near_ties(cases) -> dict:
    out = {}
    for mode in MODES[:3]:
        far = [
            c["modes"][mode]
            for c in cases
            if _dist(c["modes"][mode]["peak_mm"], c["modes"]["harmonic"]["peak_mm"]) > FAR_MM
        ]
        out[mode] = {"n": len(far)}
        if far:
            out[mode]["harmonic_below_own_peak_pct"] = _fields.quantiles(
                [100 * (1 - f["harmonic_at_peak"]) for f in far]
            )
            out[mode]["rule_below_own_peak_pct"] = _fields.quantiles(
                [100 * (1 - f["at_harmonic_peak"]) for f in far]
            )
    return out


def _coil_invariance(sweep, groups, footprints) -> dict:
    pairs = {}
    for mode in MODES[:3]:
        stats = {
            coil: median_ci([_dist(p[mode], p["harmonic"]) for p in peaks], groups)
            for coil, peaks in sweep.items()
        }
        medians = np.array([s["median"] for s in stats.values()])
        width = float(np.median([s["ci95"][1] - s["ci95"][0] for s in stats.values()]))
        iqr = float(np.subtract(*np.percentile(medians, [75, 25])))
        pairs[f"{mode}__vs__harmonic"] = {
            "per_coil": stats,
            "min": float(medians.min()),
            "max": float(medians.max()),
            "median_over_coils": float(np.median(medians)),
            "iqr_over_ci_width": iqr / width,
        }
    raw = [pairs["raw__vs__harmonic"]["per_coil"][c]["median"] for c in footprints]
    return {
        "footprint_mm": footprints,
        "footprint_range_mm": [min(footprints.values()), max(footprints.values())],
        "pairs": pairs,
        "raw_vs_harmonic_spearman_with_footprint": _fields.spearman(
            list(footprints.values()), raw
        ),
    }


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, bundled_coils

    subjects = ctx.data.subjects[:2] if ctx.quick else ctx.data.subjects
    coils = {n: Coil.load(n) for n in ([_data.COIL] if ctx.quick else bundled_coils())}
    cases, sweep = [], {name: [] for name in coils}
    for sid in subjects:
        c, s = _subject(sid, ctx.data.mesh(sid), coils)
        cases += c
        for name, peaks in s.items():
            sweep[name] += peaks
        _measure.free_pools()
    groups = [c["subject"] for c in cases]

    sensitivity = {
        mode: {
            q: 100
            * float(np.median([c["modes"][mode][q] / c["modes"]["harmonic"][q] for c in cases]))
            - 100
            for q in QUANTITIES
        }
        for mode in MODES[:3]
    }
    displacement = _displacements(cases, groups)
    recovered = [k for k in displacement if "raw" not in k]

    def span(key, among=tuple(displacement)):
        values = [key(displacement[k]) for k in among]
        return [min(values), max(values)]

    roi_change = {m: abs(sensitivity[m]["roi_mean"]) / 100 for m in MODES[:3]}
    values = {
        "coil": _data.COIL,
        "subjects": subjects,
        "n_pairs": len(cases),
        "far_mm": FAR_MM,
        "cases": cases,
        "sensitivity_pct": sensitivity,
        "n_peak_below_harmonic": {
            mode: sum(c["modes"][mode]["peak"] < c["modes"]["harmonic"]["peak"] for c in cases)
            for mode in MODES[:3]
        },
        "displacement": displacement,
        "near_ties": _near_ties(cases),
        "headline": {
            "peak_shift_median_mm_recovered": span(
                lambda d: d["peak_shift_mm"]["median"], recovered
            ),
            "peak_change_pct_recovered": max(abs(sensitivity[m]["peak"]) for m in MODES[1:3]),
            "p999_roi_mean_max_abs_change_pct": max(
                abs(sensitivity[m][q]) for m in MODES[:3] for q in ("p99.9", "roi_mean")
            ),
            "frac_same_element": span(lambda d: d["frac_same_element"]),
            "max_peak_shift_mm": span(lambda d: d["peak_shift_mm"]["max"]),
            "cog_shift_median_mm": span(lambda d: d["cog_shift_mm"]["median"]),
            "no_peak_shift_ci_contains_zero": all(
                d["peak_shift_mm"]["ci95"][0] > 0 for d in displacement.values()
            ),
        },
        "roi_by_mode": {
            "relative_change": roi_change,
            "largest_relative_change": max(roi_change.values()),
        },
    }
    if len(coils) > 1:
        footprints = {
            n: float((np.ptp(c.positions_m[:, :2], axis=0) * 1e3).max())
            for n, c in coils.items()
        }
        values["coils"] = _coil_invariance(sweep, groups, footprints)
    return values
