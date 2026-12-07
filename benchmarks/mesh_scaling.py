"""How the cost of a placement and peak device memory grow with mesh size.

Backs the scaling figure and paragraph of the cuNIBS paper: the cost per placement and peak
device memory on each mesh, and the power-law exponent of the cost per placement in the element
count.

The ladder is one subject remeshed at eight resolutions, so only the size changes. On every rung
an eight-placement rotation of the handle at C3 is solved as one block of width eight with
``fem.solve_placements_block``, fields left on the device. The pose is derived on each rung from
the same scalp target; this is a cost study and does not compare fields across rungs.

Peak memory covers the whole rung, from building the solver context to the last solve, measured
above what the device held before. A rung that runs out of memory is recorded and left out of the
fits.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _measure, _run

PLACEMENTS = 8


def _rung(ctx: _run.Context, rung: _data.Rung) -> dict:
    from cunibs import Coil, Subject
    from cunibs.fem import ensure_recovery, solve_placements_block

    subject = Subject.from_mesh(rung.path)
    coil = Coil.load(_data.COIL)
    try:
        with _measure.PeakMemory() as peak:
            context = subject.context
            operator = ensure_recovery(context, "harmonic")
            angles = _data.HANDLE_ANGLE_DEG + 360.0 * np.arange(PLACEMENTS) / PLACEMENTS
            # Ladder files carry no EEG cap; the rungs share the subject's coordinates.
            placements = _data.placements(
                subject, ctx.data.mesh(rung.subject), labels=("C3",), angles_deg=angles
            )
            transforms = _data.frames(subject, placements)
            sites = _data.sites(placements)

            def sweep():
                return solve_placements_block(
                    context,
                    coil.positions_m,
                    coil.moments,
                    sites,
                    _data.DIDT,
                    recovery=operator,
                    transforms=transforms,
                )

            samples = _measure.timed(sweep, 3 if ctx.quick else 10)
        return {
            "scale": rung.scale,
            "n_tets": subject.mesh.n_tets,
            "ms_per_placement": float(np.median(samples)) / PLACEMENTS,
            "peak_mib": peak.peak_mib,
        }
    finally:
        context = operator = None
        subject.free()
        _measure.free_pools()


def run(ctx: _run.Context) -> dict:
    from cunibs import load_mesh

    rungs = ctx.data.ladder[:3] if ctx.quick else ctx.data.ladder
    # The first solve in a process also loads the library's CUDA modules into device memory,
    # which would land in the first rung's peak.
    _rung(ctx, rungs[0])
    solved, skipped = [], []
    for rung in rungs:
        try:
            solved.append(_rung(ctx, rung))
        except MemoryError as exc:
            skipped.append(
                {"scale": rung.scale, "n_tets": load_mesh(rung.path).n_tets, "error": str(exc)}
            )
        # Outside the handler, whose traceback keeps the failed rung's arrays alive.
        _measure.free_pools()

    values = {
        "subject": rungs[0].subject,
        "coil": _data.COIL,
        "placements": PLACEMENTS,
        "block_width": PLACEMENTS,
        "rungs": solved,
        "skipped": skipped,
    }
    if len(solved) < 2:
        return values

    n_tets = np.array([r["n_tets"] for r in solved])
    ms = np.array([r["ms_per_placement"] for r in solved])
    values["cost_fit"] = _fields.fit_power(n_tets, ms)
    return values
