"""What harmonic recovery adds to a placement, against the default configuration's cost.

Backs the cost of field recovery quoted in both papers: the time recovery adds to a placement and
its share of the placement without it, beside the default configuration's iterations and cost per
placement and the number of placements each median is taken over.

A placement on the reference subject at C3 is timed through ``Subject.simulate`` with |E| and the
field vectors returned, once with harmonic recovery and once with ``recovery="raw"``, after the
operator was built. Recovery is priced by its apply cost alone, the difference of the two medians.
Building the operator is a per-subject cost that single_placement times.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from benchmarks import _data, _measure, _run

if TYPE_CHECKING:
    from cunibs import FieldResult, Recovery


def run(ctx: _run.Context) -> dict:
    sid, subject = _data.reference(ctx)
    coil = _data.load_coil()
    (placement,) = _data.placements(subject, labels=("C3",))
    n = 5 if ctx.quick else 30

    def call(recovery: Recovery) -> FieldResult:
        return subject.simulate(
            coil, placement, _data.DIDT, magnitude=True, vectors=True, recovery=recovery
        )

    shipped = _measure.stats(_measure.timed(lambda: call("harmonic"), n))
    iterations = call("harmonic").iterations
    raw = _measure.stats(_measure.timed(lambda: call("raw"), n))

    apply_ms = shipped["median"] - raw["median"]
    return {
        "subject": sid,
        "target": "C3",
        "shipped": {"ms": shipped, "iterations": iterations},
        "recovery_apply": {"apply_ms": apply_ms, "share_of_raw": apply_ms / raw["median"]},
    }
