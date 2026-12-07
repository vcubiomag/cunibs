"""Whether 500 draws resolve the Sobol indices uq_cohort reports.

Backs the estimator checks in the cuNIBS paper's appendix on conductivity sampling. Two subjects
at the four targets get 10 000 independent draws from the default prior, a seed apart from
uq_cohort's. The library's expansion fitted to all of them, which that many draws let reach a
higher degree, is the reference for the share of each output's variance that interactions
between tissues carry. The draws are then cut into 20 ensembles of 500, the size uq_cohort
solves, and each is fitted as uq_cohort fits its own, with a bootstrap interval. Reported per
output are how far any ensemble's interaction share lies from the reference, how much it
scatters between ensembles, and how often its interval covers the reference.

The same ensembles also go through the binned given-data estimator of the first-order indices
(Plischke, Borgonovo and Smith 2013), which needs no surrogate, to show what the expansion buys:
the scatter of the binned indices' sum between ensembles bounds the interaction share that
estimator can resolve.
"""

from __future__ import annotations

import math

import numpy as np

from benchmarks import _data, _fields, _objective, _run

N_DRAWS = 10_000
ENSEMBLE = 500
SEED = 1
N_BOOTSTRAP = 1000
OUTPUTS = ("p99.9", "roi", "focality")
# Below this reference share an interval's coverage says nothing: the share is at the expansion's
# own truncation error.
RESOLVED = 2e-3


def _binned_sum(sigma: np.ndarray, y: np.ndarray) -> float:
    """The sum over tissues of the binned first-order indices of ``y``."""
    n = y.size
    bins = round(math.sqrt(n))
    total = 0.0
    for j in range(sigma.shape[1]):
        groups = np.array_split(y[np.argsort(sigma[:, j], kind="stable")], bins)
        between = sum(g.size * (g.mean() - y.mean()) ** 2 for g in groups) / n
        # The part of the bin means' variance that the scatter within a bin explains.
        noise = sum(g.var(ddof=1) for g in groups) / n
        total += max(between - noise, 0.0) / y.var()
    return total


def _check(prior, tags, sigma: np.ndarray, y: np.ndarray, n_bootstrap: int) -> dict:
    """The ensembles' interaction shares against the reference, for ``y``'s ``(n, K)`` columns."""
    from cunibs.uq import fit_sobol

    whole = fit_sobol(prior, tags, sigma, y, n_bootstrap=0)
    reference = whole.interactions
    shares, covered, binned, degrees = [], [], [], []
    for start in range(0, len(sigma) - ENSEMBLE + 1, ENSEMBLE):
        part = slice(start, start + ENSEMBLE)
        fit = fit_sobol(prior, tags, sigma[part], y[part], n_bootstrap=n_bootstrap)
        shares.append(fit.interactions)
        degrees.append(fit.degree)
        lo, hi = np.percentile(fit.interactions_replicates, [2.5, 97.5], axis=0)
        covered.append((lo <= reference) & (reference <= hi))
        binned.append([_binned_sum(sigma[part], column) for column in y[part].T])
    shares = np.array(shares)
    return {
        "reference": reference,
        "reference_degree": whole.degree,
        "reference_r2": whole.r2,
        "degree": np.min(degrees, axis=0),
        "max_error": np.abs(shares - reference).max(axis=0),
        "sd": shares.std(axis=0, ddof=1),
        "coverage": np.mean(covered, axis=0),
        "binned_sum_sd": np.std(binned, axis=0, ddof=1),
    }


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, Subject
    from cunibs.adm import resolve_target
    from cunibs.uq import ConductivityUQConfig

    coil = Coil.load(_data.COIL)
    subjects = [ctx.data.reference_subject, ctx.data.subjects[0]]
    labels, n, n_bootstrap = _data.TARGETS, N_DRAWS, N_BOOTSTRAP
    if ctx.quick:
        subjects, labels, n, n_bootstrap = subjects[:1], labels[:1], 4 * ENSEMBLE, 50
    config = ConductivityUQConfig(n_samples=n, seed=SEED)

    pairs = []
    for sid in subjects:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        columns, sigma, tags = [], None, None
        for placement, label in zip(
            _data.placements(subject, path, labels), labels, strict=True
        ):
            roi = resolve_target(subject, _objective.cortical_target(subject, path, label))
            r = subject.simulate_conductivity_uq(
                coil, placement, config, _data.DIDT, record_rois={"roi": roi}
            )
            sigma, tags = r.sigma_samples, r.perturbed_tags
            columns += [r.percentile_samples["p99.9"], r.roi_samples["roi"], r.focality_samples]
            print(f"{sid} {label}: {n} draws", flush=True)
        subject.free()
        y = np.stack([np.asarray(c, np.float64) for c in columns], axis=1)
        check = _check(config.prior, tags, np.asarray(sigma, np.float64), y, n_bootstrap)
        for i, label in enumerate(labels):
            pairs.append(
                {
                    "subject": sid,
                    "target": label,
                    **{
                        o: {k: float(v[len(OUTPUTS) * i + j]) for k, v in check.items()}
                        for j, o in enumerate(OUTPUTS)
                    },
                }
            )

    def over(o: str, key: str, resolved: bool = False) -> list[float]:
        return [p[o][key] for p in pairs if not resolved or p[o]["reference"] > RESOLVED]

    return {
        "coil": _data.COIL,
        "subjects": subjects,
        "n_draws": n,
        "n_ensembles": n // ENSEMBLE,
        "ensemble": ENSEMBLE,
        "seed": SEED,
        "prior": str(config.prior),
        "n_bootstrap": n_bootstrap,
        "pairs": pairs,
        "by_output": {
            o: {
                "reference": _fields.quantiles(over(o, "reference")),
                "reference_degree": {
                    "min": int(min(over(o, "reference_degree"))),
                    "max": int(max(over(o, "reference_degree"))),
                },
                "reference_r2_min": min(over(o, "reference_r2")),
                "degree_min": int(min(over(o, "degree"))),
                "max_error": max(over(o, "max_error")),
                "sd": _fields.quantiles(over(o, "sd")),
                "binned_sum_sd": _fields.quantiles(over(o, "binned_sum_sd")),
                "n_resolved": len(over(o, "coverage", resolved=True)),
                "coverage_resolved": _fields.quantiles(over(o, "coverage", resolved=True))
                if over(o, "coverage", resolved=True)
                else None,
            }
            for o in OUTPUTS
        },
    }
