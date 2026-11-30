"""What the conductivity prior does to peak, ROI mean, focality and centre of gravity in a cohort.

Backs fig_uq(b) and the cohort paragraph of the cuNIBS paper's conductivity results, and the
conductivity rows the recovery paper compares against: the ROI-mean coefficient of variation in
tab:context and the peak coefficient of variation in its text. Each of 10 subjects at four targets
gets a 500-draw ensemble from the default prior (Saturnino et al. 2019) with harmonic recovery.

Per pair: the coefficient of variation of each quantity over the draws, each tissue's first-order
Sobol index for the peak and the ROI mean, and the spread of the draws' centres of gravity about
their mean, which the recovery paper sets against the centre-of-gravity shift between rules.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _objective, _run

N_SUBJECTS = 10
N_DRAWS = 500


def _spread(x) -> dict:
    return _fields.quantiles(x) | {"p95": float(np.percentile(x, 95))}


def _by_tissue(pairs, key: str) -> dict[str, list[float]]:
    """Each tissue's indices over the pairs whose mesh holds it; not every head has every tissue."""
    out: dict[str, list[float]] = {}
    for p in pairs:
        for name, index in p[key].items():
            out.setdefault(name, []).append(index)
    return out


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, Subject
    from cunibs.adm import resolve_target
    from cunibs.mesh import VOLUME_KEY_TO_LABEL
    from cunibs.uq import ConductivityUQConfig

    coil = Coil.load(_data.COIL)
    subjects = ctx.data.subjects
    if ctx.quick:
        subjects, labels, n = subjects[:1], _data.TARGETS[:1], 20
    else:
        subjects = [subjects[i * len(subjects) // N_SUBJECTS] for i in range(N_SUBJECTS)]
        labels, n = _data.TARGETS, N_DRAWS
    config = ConductivityUQConfig(n_samples=n)

    def first_order(r, output):
        return {VOLUME_KEY_TO_LABEL[t]: s.first for t, s in r.sobol(output).items()}

    pairs = []
    for sid in subjects:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        for placement, label in zip(
            _data.placements(subject, path, labels), labels, strict=True
        ):
            roi = resolve_target(subject, _objective.cortical_target(subject, placement))
            r = subject.simulate_conductivity_uq(
                coil, placement, config, _data.DIDT, record_rois={"roi": roi}
            )
            cog = r.describe("center_of_gravity")
            distance = np.linalg.norm(
                r.center_of_gravity_samples - r.center_of_gravity_samples.mean(axis=0), axis=1
            )
            pairs.append(
                {
                    "subject": sid,
                    "target": label,
                    "peak_cov": r.describe("p99.9").cov,
                    "roi_mean_cov": r.describe("roi").cov,
                    "focality_cov": r.describe("focality").cov,
                    "cog_rms_mm": float(np.sqrt(np.mean(distance**2))),
                    "cog_median_mm": cog.quantiles[1],
                    "cog_max_mm": float(distance.max()),
                    "sobol_peak": first_order(r, "p99.9"),
                    "sobol_roi": first_order(r, "roi"),
                }
            )
            print(f"{sid} {label}: peak CoV {pairs[-1]['peak_cov']:.4f}", flush=True)
        subject.free()

    return {
        "coil": _data.COIL,
        "n_draws": n,
        "prior": str(config.prior),
        "pairs": pairs,
        "cohort": {
            "n_pairs": len(pairs),
            **{
                key: _spread([p[key] for p in pairs])
                for key in (
                    "peak_cov",
                    "roi_mean_cov",
                    "focality_cov",
                    "cog_rms_mm",
                    "cog_median_mm",
                    "cog_max_mm",
                )
            },
            "sobol_peak_median": {
                name: float(np.median(v)) for name, v in _by_tissue(pairs, "sobol_peak").items()
            },
            "sobol_roi_median": {
                name: float(np.median(v)) for name, v in _by_tissue(pairs, "sobol_roi").items()
            },
        },
    }
