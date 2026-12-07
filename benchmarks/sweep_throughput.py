"""What one more placement costs in a sweep.

Backs the sweep rows of the cuNIBS cost and workflow tables and the stage-cost paragraph of its
appendix: the cost of an additional placement in a 64-placement sweep with the field returned to
the host, the cost of solving the same placements one at a time, and the speedups over SimNIBS's
cheapest placement and its pre-factorised solver.

The sweep is a rotation of the coil handle at C3, so the mesh-sized state is shared and only the
pose changes. It is timed as a user runs it: ``Subject.iter_simulate`` with |E| returned to the
host, against a loop of ``Subject.simulate`` calls over the same placements.

SimNIBS's cost is its cheapest steady placement over every backend and thread count, from
simnibs_timing. It builds one solver and loops the placements too, so both sides amortise setup.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _measure, _run

PLACEMENTS = 64


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil

    sid, path, subject = _data.reference(ctx)
    coil = Coil.load(_data.COIL)
    n = 16 if ctx.quick else PLACEMENTS
    repeats = 2 if ctx.quick else 5
    angles = _data.HANDLE_ANGLE_DEG + 360.0 * np.arange(n) / n
    placements = _data.placements(subject, path, labels=("C3",), angles_deg=angles)

    def sweep() -> None:
        for _ in subject.iter_simulate(coil, placements, _data.DIDT, magnitude=True):
            pass

    def one_at_a_time() -> None:
        for p in placements:
            subject.simulate(coil, p, _data.DIDT, magnitude=True)

    ms = float(np.median(_measure.timed(sweep, repeats))) / n
    single = float(np.median(_measure.timed(one_at_a_time, repeats, warmup=1))) / n
    values = {
        "subject": sid,
        "n_tets": subject.mesh.n_tets,
        "coil": _data.COIL,
        "n_placements": n,
        "ms_per_placement": ms,
        "one_at_a_time_ms_per_placement": single,
        "batching_gain": single / ms,
    }
    subject.free()

    timing = ctx.latest("simnibs_timing")
    if timing and timing.get("configs"):
        config = min(timing["configs"], key=lambda c: c["steady_placement_s"])
        values["simnibs"] = {
            "machine": timing["machine"],
            "solver": config["solver"],
            "threads": config["threads"],
            "steady_placement_s": config["steady_placement_s"],
        }
        values["speedup"] = config["steady_placement_s"] * 1e3 / ms

    # OnlineFEM's full-volume output is the like-for-like counterpart.
    onlinefem = ctx.latest("simnibs_onlinefem")
    if onlinefem:
        volume = onlinefem["best"]["sweep"]["volume"]
        values["onlinefem"] = {"machine": onlinefem["machine"], "volume": volume}
        values["speedup_vs_onlinefem"] = {"volume": volume["s"] * 1e3 / ms}
    return values
