"""Whether the production stopping tolerance moves a conductivity ensemble.

Backs the tolerance check of the cuNIBS paper's conductivity-uncertainty results and appendix.
The same 500 draws are solved at the production tolerance and again at 1e-9, and paired draw by
draw: the largest change in the gray-matter 99.9th percentile and in the ROI mean, relative to
the largest value over the draws, the largest change in the ensemble-mean field relative to its
peak, and how far the centre of gravity moved.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _objective, _run

N_DRAWS = 500
REFERENCE_TOLERANCE = 1e-9


def _paired(fast: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(fast - ref).max() / np.abs(ref).max())


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil
    from cunibs.adm import resolve_target
    from cunibs.fem import ensure_recovery
    from cunibs.uq import (
        ConductivityUQConfig,
        build_conductivity_uq_precompute,
        run_conductivity_uq,
    )

    sid, path, subject = _data.reference(ctx)
    coil = Coil.load(_data.COIL)
    (placement,) = _data.placements(subject, path, labels=("C3",))
    roi = resolve_target(subject, _objective.cortical_target(subject, path, "C3"))
    operator = ensure_recovery(subject.context, "harmonic")
    n = 20 if ctx.quick else N_DRAWS
    draws = ConductivityUQConfig(n_samples=n).draw(np.unique(subject.mesh.tet_tags).tolist())
    pre = build_conductivity_uq_precompute(subject.context, draws.tags)

    def ensemble():
        return run_conductivity_uq(
            subject.context, pre, coil, placement, draws, didt=_data.DIDT,
            record_rois={"roi": roi}, recovery=operator, moments=True,
        )  # fmt: skip

    solver = subject.context.solver
    production = solver.tolerance
    fast = ensemble()
    # Draws stop by the rule of the solver they run on, so the reference is set there.
    solver.tolerance = REFERENCE_TOLERANCE
    ref = ensemble()
    cog_shift = fast.samples["center_of_gravity"] - ref.samples["center_of_gravity"]

    return {
        "subject": sid,
        "target": "C3",
        "n_draws": n,
        "tolerance": {"production": production, "reference": REFERENCE_TOLERANCE},
        "peak": {"max": _paired(fast.samples["p99.9"], ref.samples["p99.9"])},
        "roi_mean": {"max": _paired(fast.samples["roi"], ref.samples["roi"])},
        "mean_field_max": _paired(fast.mean_magnE, ref.mean_magnE),
        "cog_max_shift_mm": float(np.linalg.norm(cog_shift, axis=1).max()),
    }
