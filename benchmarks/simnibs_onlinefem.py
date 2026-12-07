"""SimNIBS's pre-factorised path for repeated placements (Cao et al. 2025), per stage and thread count.

Backs the pre-factorised column of the cuNIBS workflow and cost tables, the pre-factorised
paragraph of its cost appendix, and every speedup against that solver. SimNIBS 4.6 ships it as
``simnibs.simulation.onlinefem.OnlineFEM``: the stiffness matrix is factorised once with PARDISO
and the right-hand-side force integrals are kept, so a placement costs a source evaluation, a
right-hand side, one back-substitution and the field at the points asked for. Two outputs are
priced from the same factorisation: every tetrahedron's own |E|, which is what a cuNIBS sweep
returns, and the ROI's tetrahedra alone, the use Cao et al. designed for.

As in Cao et al., the coil's dA/dt is sampled once on the coil file's own grid and interpolated
for each placement. The source is interpolated at the nodes and averaged onto elements, as the
standard SimNIBS solve and cuNIBS both do, and at the element centroids, OnlineFEM's own default.
Evaluating every dipole directly is timed too, as the variant with no sampling error. The sampled
coil's field of the first placement is compared in gray matter with cuNIBS's unrecovered field on
the same mesh, frame and conductivities, which evaluates every dipole directly, so the error of
the sampling is stated beside its speed.

Conductivities enter the factorisation, so a conductivity draw costs a new setup plus one
placement, timed under the fastest configuration. The result is filed under the CPU that ran
SimNIBS.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _fields, _run
from benchmarks._simnibs import conductivity_draws, host_tag, medians, mesh_arrays

# 0 is every CPU the SimNIBS process may use, which only that host knows.
THREADS = (1, 4, 8, 16, 0)
# The first placement also compiles numba's kernels, so the steady cost is the median of the rest.
PLACEMENTS = 6
UQ_DRAWS = 3


tag = host_tag


def _summary(meta: dict) -> dict:
    first, *rest = meta["placements_s"]
    steady = medians(rest)

    def per_output(phases: dict, name: str) -> float:
        return phases["rhs_s"] + phases["solve_s"] + phases[f"fields_{name}_s"]

    setup = meta["setup_s"]
    common = setup["conductivity_s"] + setup["coil_s"] + setup["factorise_s"]
    return {
        "steady_placement_phases_s": steady,
        "steady_placement_s": {n: per_output(steady, n) for n in ("volume", "roi")},
        "cold_s": {
            n: common + setup[f"cloud_{n}_s"] + per_output(first, n) for n in ("volume", "roi")
        },
    }


def run(ctx: _run.Context) -> dict | None:
    import cupy as cp

    from cunibs import Coil

    sid, path, subject = _data.reference(ctx)
    mesh = mesh_arrays(subject.mesh)
    placements = _data.placements(
        subject,
        path,
        labels=("C3",),
        angles_deg=_data.HANDLE_ANGLE_DEG + np.arange(PLACEMENTS) * 30,
    )
    frames = _data.frames(subject, placements)
    (roi,) = _data.rois(subject, path, ("C3",))
    roi_tets = cp.asnumpy(roi.elem_idx).astype(np.int64)

    # (threads, source at element centroids, sampled coil). The thread sweep runs on Cao et al.'s
    # configuration; the other two vary one choice each at every CPU.
    threads = (0,) if ctx.quick else THREADS
    variants = [(n, False, True) for n in threads] + [(0, True, True), (0, False, False)]
    configs = []
    host = None
    sampled_field = None
    for n, use_elements, sampled in variants:
        compared = n == 0 and not use_elements and sampled
        response = ctx.simnibs.call(
            "onlinefem",
            {
                "coil": _data.COIL,
                "didt": _data.DIDT,
                "threads": n,
                "use_elements": use_elements,
                "sampled_coil": sampled,
                "field": compared,
            },
            frames=frames,
            roi_tets=roi_tets,
            **mesh,
        )
        if response is None:
            continue
        meta, arrays = response
        host = meta["host"]
        configs.append(
            {
                "threads": n,
                "use_elements": use_elements,
                "sampled_coil": sampled,
                **_summary(meta),
            }
        )
        if compared:
            sampled_field = arrays["magnE"].reshape(-1).astype(np.float64)
    if not configs:
        return None

    sampling_error = None
    if sampled_field is not None:
        result = subject.simulate(
            Coil.load(_data.COIL), placements[0], _data.DIDT, magnitude=True, recovery="raw"
        )
        # The sampled coil's interpolation error sits next to the windings, in the scalp, so it is
        # measured in gray matter, where a study reads the field.
        gm = subject.mesh.tet_tags == _data.GRAY_MATTER
        sampling_error = _fields.compare(
            sampled_field[gm],
            result.magnE.astype(np.float64)[gm],
            cp.asnumpy(subject.context.vols)[gm],
        )["rel_l2"]

    def best(key: str, output: str) -> dict:
        return min(configs, key=lambda c: c[key][output])

    sweep = {o: best("steady_placement_s", o) for o in ("volume", "roi")}
    cold = {o: best("cold_s", o) for o in ("volume", "roi")}

    tags, sigmas = conductivity_draws(subject.mesh, 1 if ctx.quick else UQ_DRAWS)
    winner = sweep["roi"]
    uq = None
    response = ctx.simnibs.call(
        "onlinefem_uq",
        {
            "coil": _data.COIL,
            "didt": _data.DIDT,
            "threads": winner["threads"],
            "use_elements": winner["use_elements"],
            "sampled_coil": winner["sampled_coil"],
            "tags": tags,
        },
        frame=frames[0],
        sigmas=sigmas,
        roi_tets=roi_tets,
        **mesh,
    )
    if response is not None:
        uq = {
            "threads": winner["threads"],
            "use_elements": winner["use_elements"],
            "sampled_coil": winner["sampled_coil"],
            "draw_s": sum(medians(response[0]["draws"]).values()),
        }

    def pick(c: dict, key: str, output: str) -> dict:
        return {
            "threads": c["threads"],
            "use_elements": c["use_elements"],
            "sampled_coil": c["sampled_coil"],
            "s": c[key][output],
        }

    return {
        "subject": sid,
        "coil": _data.COIL,
        "n_tets": subject.mesh.n_tets,
        "host": host,
        "configs": configs,
        "best": {
            "sweep": {o: pick(c, "steady_placement_s", o) for o, c in sweep.items()},
            "cold": {o: pick(c, "cold_s", o) for o, c in cold.items()},
        },
        "uq": uq,
        "sampled_coil_gray_matter_rel_l2": sampling_error,
    }
