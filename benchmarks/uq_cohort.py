"""What the conductivity prior does to the field's summaries in every subject at four targets.

Backs fig_uq_maps(d), the cohort paragraphs of the cuNIBS paper's conductivity results and its
comparison with Saturnino et al. (2019), and the conductivity rows the recovery paper compares
against: the ROI-mean coefficient of variation in tab:context, and the coefficients of variation
of the 99.9th percentile and of the maximum that it sets against the change each recovery rule
makes to them. Every subject at four targets gets a 500-draw ensemble from the default prior
(Saturnino et al. 2019) with harmonic recovery. Every pair solves the same 500 conductivity sets.

Per pair: the coefficient of variation of each quantity over the draws, the spread of the draws'
centres of gravity about their mean, and each tissue's first-order and total Sobol indices from
the library's polynomial chaos expansion of the draws (``uq.fit_sobol``). Over the cohort: the median indices
with 95% intervals from resampling the shared draws, how the coefficients of variation differ
between targets and between the targets of one subject, and the share of the cohort's variance
at a target that the conductivity prior accounts for. The draws that needed a hierarchy of their
own are counted.
"""

from __future__ import annotations

import itertools

import numpy as np

from benchmarks import _data, _fields, _objective, _run

N_DRAWS = 500
# The 98th percentile is the one Saturnino et al. report; the maximum is the recovery paper's.
PERCENTILES = (98.0, 99.9, 100.0)
COV = {
    "peak_cov": "p99.9",
    "max_cov": "p100",
    "p98_cov": "p98",
    "roi_mean_cov": "roi",
    "focality_cov": "focality",
}
SOBOL = ("p99.9", "roi", "focality", "p98")
# The quantities whose spread over draws is set against their spread over subjects.
SHARE = ("p99.9", "roi", "focality")


def _spread(x) -> dict:
    lo, hi = np.percentile(x, [5, 95])
    return _fields.quantiles(x) | {"p5": float(lo), "p95": float(hi)}


def _interval(point: np.ndarray, boot: np.ndarray) -> dict:
    """The median over pairs of ``point`` ``(K,)``, with the 95% interval of that median over
    the bootstrap replicates ``boot`` ``(B, K)``."""
    lo, hi = np.percentile(np.median(boot, axis=1), [2.5, 97.5])
    return {"median": float(np.median(point)), "lo": float(lo), "hi": float(hi)}


def _sobol(config, groups: dict, names: dict[int, str], n_pairs: int) -> tuple[list, dict]:
    """Each pair's indices and the cohort's, from one fit per set of tissues.

    Heads that hold the same tissues solved the same draws, so they are fitted together and
    their bootstrap replicates resample those draws jointly; ``groups`` maps each set of tissue
    tags to ``(sigma, pair numbers, per-draw outputs)``.
    """
    from cunibs.uq import fit_sobol

    per_pair: list[dict] = [{} for _ in range(n_pairs)]
    point: dict = {o: {"first": {}, "total": {}, "interactions": []} for o in SOBOL}
    boot: dict = {o: {"first": {}, "total": {}, "interactions": []} for o in SOBOL}
    for tags, (sigma, members, outputs) in groups.items():
        y = np.stack([outputs[o][m] for o in SOBOL for m in members], axis=1)
        fit = fit_sobol(config.prior, tags, sigma, y, seed=config.seed)
        for i, o in enumerate(SOBOL):
            at = slice(i * len(members), (i + 1) * len(members))
            inter = fit.interactions_replicates[:, at]
            point[o]["interactions"].append(fit.interactions[at])
            boot[o]["interactions"].append(inter)
            for j, tag in enumerate(tags):
                for kind, p, b in (
                    ("first", fit.first, fit.first_replicates),
                    ("total", fit.total, fit.total_replicates),
                ):
                    point[o][kind].setdefault(names[tag], []).append(p[j, at])
                    boot[o][kind].setdefault(names[tag], []).append(b[:, j, at])
            for k, m in enumerate(members):
                c = at.start + k
                per_pair[m][o] = {
                    "first": {names[t]: float(fit.first[j, c]) for j, t in enumerate(tags)},
                    "total": {names[t]: float(fit.total[j, c]) for j, t in enumerate(tags)},
                    "interactions": float(fit.interactions[c]),
                    "interactions_hi": float(np.percentile(inter[:, k], 97.5)),
                    "loo_r2": float(fit.r2[c]),
                    "degree": int(fit.degree[c]),
                }
    cohort = {}
    for o in SOBOL:
        hi = [p[o]["interactions_hi"] for p in per_pair]
        r2 = [p[o]["loo_r2"] for p in per_pair]
        degree = [p[o]["degree"] for p in per_pair]
        cohort[o] = {
            **{
                kind: {
                    name: _interval(np.concatenate(point[o][kind][name]), np.hstack(b))
                    for name, b in boot[o][kind].items()
                }
                for kind in ("first", "total")
            },
            "interactions": _interval(
                np.concatenate(point[o]["interactions"]), np.hstack(boot[o]["interactions"])
            ),
            "pair_interactions_hi": {"p95": float(np.percentile(hi, 95)), "max": max(hi)},
            "loo_r2": {"min": min(r2), "median": float(np.median(r2))},
            "degree": {"min": min(degree), "max": max(degree)},
        }
    return per_pair, cohort


def _by_target(pairs: list[dict], moments: dict, labels) -> dict:
    """Each target's median coefficients of variation, and the conductivity prior's share of the
    variance of each quantity over that target's subjects and draws."""
    out = {}
    for label in labels:
        at = [i for i, p in enumerate(pairs) if p["target"] == label]
        row: dict = {key: float(np.median([pairs[i][key] for i in at])) for key in COV}
        if len(at) > 1:
            row["conductivity_share"] = {}
            row["between_subject_cov"] = {}
            for o in SHARE:
                mean, var = moments[o][at].T
                between = mean.var(ddof=1)
                row["conductivity_share"][o] = float(var.mean() / (var.mean() + between))
                row["between_subject_cov"][o] = float(np.sqrt(between) / mean.mean())
        out[label] = row
    return out


def _between_targets(pairs: list[dict], subjects, labels) -> dict | None:
    """The rank correlation over subjects of each spread at one target with that at another,
    averaged over the pairs of targets."""
    if len(subjects) < 3 or len(labels) < 2:
        return None
    out = {}
    for key in ("peak_cov", "roi_mean_cov", "focality_cov", "cog_rms_mm"):
        table = np.array([p[key] for p in pairs]).reshape(len(subjects), len(labels))
        out[key] = float(
            np.mean(
                [
                    _fields.spearman(table[:, a], table[:, b])
                    for a, b in itertools.combinations(range(len(labels)), 2)
                ]
            )
        )
    return out


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil, Subject
    from cunibs.adm import resolve_target
    from cunibs.fem import ensure_recovery
    from cunibs.mesh import VOLUME_KEY_TO_LABEL
    from cunibs.uq import (
        ConductivityUQConfig,
        build_conductivity_uq_precompute,
        run_conductivity_uq,
    )

    coil = Coil.load(_data.COIL)
    subjects, labels, n = ctx.data.subjects, _data.TARGETS, N_DRAWS
    if ctx.quick:
        subjects, labels, n = subjects[:1], labels[:2], 120
    config = ConductivityUQConfig(n_samples=n)

    pairs: list[dict] = []
    groups: dict = {}
    moments: dict = {o: [] for o in SHARE}
    rebuilds = 0
    for sid in subjects:
        path = ctx.data.mesh(sid)
        subject = Subject.from_mesh(path)
        draws = config.draw(np.unique(subject.mesh.tet_tags).tolist())
        pre = build_conductivity_uq_precompute(subject.context, draws.tags)
        operator = ensure_recovery(subject.context, "harmonic")
        built = set()
        # The library does not report fallbacks; this hook on our own precompute is where a draw
        # that missed tolerance gets a hierarchy of its own. The one other call builds the
        # hierarchy every draw shares, at the prior's mean.
        pre.preconditioner_for = lambda data, f=pre.preconditioner_for, seen=built: (
            seen.add(np.asarray(data, np.float64).tobytes()) or f(data)
        )
        _, members, outputs = groups.setdefault(
            draws.tags, (draws.sigma, [], {o: {} for o in SOBOL})
        )
        for placement, label in zip(
            _data.placements(subject, path, labels), labels, strict=True
        ):
            roi = resolve_target(subject, _objective.cortical_target(subject, path, label))
            r = run_conductivity_uq(
                subject.context, pre, coil, placement, draws,
                didt=_data.DIDT, record_rois={"roi": roi}, percentiles=PERCENTILES,
                recovery=operator,
            )  # fmt: skip
            per_draw = {
                **r.percentile_samples,
                "roi": r.roi_samples["roi"],
                "focality": r.focality_samples,
            }
            per_draw = {k: np.asarray(v, np.float64) for k, v in per_draw.items()}
            cog = np.asarray(r.center_of_gravity_samples, np.float64)
            distance = np.linalg.norm(cog - cog.mean(axis=0), axis=1)
            for o in SOBOL:
                outputs[o][len(pairs)] = per_draw[o]
            for o in SHARE:
                moments[o].append((per_draw[o].mean(), per_draw[o].var(ddof=1)))
            members.append(len(pairs))
            pairs.append(
                {
                    "subject": sid,
                    "target": label,
                    **{
                        key: float(per_draw[o].std(ddof=1) / per_draw[o].mean())
                        for key, o in COV.items()
                    },
                    "cog_rms_mm": float(np.sqrt(np.mean(distance**2))),
                    "cog_max_mm": float(distance.max()),
                }
            )
            print(f"{sid} {label}: peak CoV {pairs[-1]['peak_cov']:.4f}", flush=True)
        rebuilds += len(built - {np.asarray(draws.center, np.float64).tobytes()})
        subject.free()

    per_pair, sobol = _sobol(config, groups, VOLUME_KEY_TO_LABEL, len(pairs))
    for p, s in zip(pairs, per_pair, strict=True):
        p["sobol"] = s
    return {
        "coil": _data.COIL,
        "n_subjects": len(subjects),
        "n_draws": n,
        "n_solves": n * len(pairs),
        "prior": str(config.prior),
        "hierarchy_rebuilds": rebuilds,
        "pairs": pairs,
        "cohort": {
            "n_pairs": len(pairs),
            **{
                key: _spread([p[key] for p in pairs])
                for key in (*COV, "cog_rms_mm", "cog_max_mm")
            },
            "focality_over_peak_cov": _fields.quantiles(
                [p["focality_cov"] / p["peak_cov"] for p in pairs]
            ),
            "sobol": sobol,
            "between_target_rank_correlation": _between_targets(pairs, subjects, labels),
        },
        "by_target": _by_target(pairs, {o: np.array(v) for o, v in moments.items()}, labels),
    }
