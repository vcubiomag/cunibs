"""What placing a coil costs: a resting placement, a clearance check, and a targeted search.

Backs the placement and targeted-search rows of the cuNIBS cost tables, the resting-placement and
clearance-check times of its Results, and the placement and search timings of its placement
appendix. On the reference head, for five coils from flat to double cone, each at the four
targets:

- ``Subject.place``: one site's resting placement, certified, and the four sites in one call;
- ``Subject.clearance``: the exact check of a pose given as a matrix, which ``simulate`` runs on
  every pose not placed for the coil;
- ``Subject.target``: the whole search, and in calls of their own its stages (:data:`STAGES`).
  ``search_stages_ms`` is each stage's range over coils and targets.

Every call is warm: the subject's contact geometry and source tree are built by a call before
the timed ones.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np

from benchmarks import _data, _measure, _objective, _run

if TYPE_CHECKING:
    from collections.abc import Callable

COILS = (
    "MagStim_D70",
    "MagVenture_C-B70",
    "MagVenture_Cool-D-B80",
    "MagStim_DCC",
    "MagVenture_MST_Twin",
)


# A search's stages, by the functions cunibs.placement.search calls for them.
STAGES = {
    "build_contact_map": "contact map",
    "build_reciprocity": "adjoint",
    "graded_field": "field",
    "evolve": "search",
    "certify_frames": "certify",
    "evaluate_frames": "certify",
}


def _stage_times(run: Callable[[], object]) -> dict[str, float]:
    """Milliseconds each stage takes in one call of ``run``, between device synchronisations."""
    from cunibs.placement import search

    took = dict.fromkeys(STAGES.values(), 0.0)

    def timed(stage: str, fn: Callable) -> Callable:
        def call(*args: object, **kwargs: object) -> object:
            ms, value = _measure.once(lambda: fn(*args, **kwargs))
            took[stage] += ms
            return value

        return call

    with contextlib.ExitStack() as patched:
        for name, stage in STAGES.items():
            fn = timed(stage, getattr(search, name))
            patched.enter_context(mock.patch.object(search, name, fn))
        run()
    return took


def run(ctx: _run.Context) -> dict:
    import cunibs
    from cunibs import Coil, CoilPose
    from cunibs.adm import resolve_target

    sid, path, subject = _data.reference(ctx)
    labels, coils = (_data.TARGETS[:2], COILS[1:2]) if ctx.quick else (_data.TARGETS, COILS)
    n_place = 20 if ctx.quick else 100
    n_search = 3 if ctx.quick else 10

    rows = []
    for name in coils:
        coil = Coil.load(name)
        sites = [cunibs.Placement(label, _data.HANDLE_ANGLE_DEG) for label in labels]
        rests = _data.placements(subject, path, labels=labels, coil=coil)
        place = _measure.timed(lambda c=coil, s=sites[0]: subject.place(c, s), n_place)
        place_all = _measure.timed(lambda c=coil, s=sites: subject.place(c, s), n_place // 4)
        bare = CoilPose(rests[0].matrix)
        check = _measure.timed(lambda c=coil, p=bare: subject.clearance(c, p), n_place)
        for label in labels:
            roi = resolve_target(subject, _objective.cortical_target(subject, path, label))

            def search(c=coil, r=roi):
                return subject.target(c, r, didt=_data.DIDT)

            total = _measure.timed(search, n_search, warmup=2)
            stages = [_stage_times(search) for _ in range(n_search)]
            rows.append(
                {
                    "coil": name,
                    "target": label,
                    "search_ms": _measure.stats(total),
                    "stages_ms": {
                        k: float(np.median([s[k] for s in stages])) for k in stages[0]
                    },
                }
            )
            print(f"{name} {label}: {rows[-1]['search_ms']['median']:.1f} ms", flush=True)
        rows[-len(labels)]["place_ms"] = _measure.stats(place)
        rows[-len(labels)]["place_sites_ms"] = _measure.stats(place_all)
        rows[-len(labels)]["clearance_ms"] = _measure.stats(check)
    subject.free()

    def by_coil(key):
        return {r["coil"]: r[key]["median"] for r in rows if key in r}

    search = [r["search_ms"]["median"] for r in rows]
    per_stage = {k: [r["stages_ms"][k] for r in rows] for k in rows[0]["stages_ms"]}
    return {
        "subject": sid,
        "targets": list(labels),
        "n_sites_batched": len(labels),
        "place_ms": by_coil("place_ms"),
        "place_sites_ms": by_coil("place_sites_ms"),
        "clearance_ms": by_coil("clearance_ms"),
        "search_ms": {
            "min": float(np.min(search)),
            "median": float(np.median(search)),
            "max": float(np.max(search)),
            "by_coil": {
                name: float(
                    np.median([r["search_ms"]["median"] for r in rows if r["coil"] == name])
                )
                for name in coils
            },
        },
        "search_stages_ms": {k: {"min": min(v), "max": max(v)} for k, v in per_stage.items()},
        "rows": rows,
    }
