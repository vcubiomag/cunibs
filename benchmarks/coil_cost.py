"""What a placement costs for every bundled coil.

Backs the coil sentence of the stage-cost paragraph in the cuNIBS cost appendix: the range of
dipole counts and the range of placement times.

Each coil is placed at C3 on one mesh and a whole placement is timed through
``Subject.simulate`` with |E| returned, as single_placement times it.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from benchmarks import _data, _measure, _run
from cunibs import bundled_coils


def run(ctx: _run.Context) -> dict:
    sid, subject = _data.reference(ctx)
    n_tets = subject.mesh.n_tets
    names = sorted(bundled_coils())
    n = 10 if ctx.quick else 50

    rows: list[dict[str, Any]] = []
    for name in names[:4] if ctx.quick else names:
        coil = _data.load_coil(name)
        # Each coil rests on the scalp its own way.
        (placement,) = _data.placements(subject, labels=("C3",), coil=coil)
        whole = _measure.timed(
            partial(subject.simulate, coil, placement, _data.DIDT, magnitude=True), n
        )
        rows.append(
            {
                "coil": name,
                "n_dipoles": coil.n_dipoles,
                "placement_ms": _measure.stats(whole),
            }
        )

    dipoles = [r["n_dipoles"] for r in rows]
    placement_ms = [r["placement_ms"]["median"] for r in rows]
    return {
        "subject": sid,
        "n_tets": n_tets,
        "n_coils": len(rows),
        "coils": rows,
        "n_dipoles": {"min": min(dipoles), "max": max(dipoles)},
        "placement_ms": {"min": min(placement_ms), "max": max(placement_ms)},
    }
