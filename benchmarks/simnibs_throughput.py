"""Subject-target pairs per hour per CPU core for SimNIBS, against one GPU.

Backs the cohort-throughput paragraph of the cuNIBS cost appendix and the pairs per hour quoted in
its results. A study over many subjects runs SimNIBS as independent processes, so for it the fair
comparison is throughput, not one placement's latency. Each SimNIBS process does one subject's
work from scratch: read the mesh, set up, and solve the four targets. The allocation runs 1 to 16
of them at once, its cores split evenly, under each solver. The best rate divided by the cores
used is SimNIBS's throughput per core, reported with the peak memory of one process, so the cores
and memory that match one GPU follow from it on any machine.

The GPU does the same work on the same mesh (load, set up, recover and solve the four targets)
several times in sequence, which is how a cohort runs on it. Solve cost follows the mesh size, so
a different set of meshes would shift the ratio by their size difference.
"""

from __future__ import annotations

import time

from benchmarks import _data, _measure, _run
from benchmarks._simnibs import mesh_arrays

PROCESSES = (1, 2, 4, 8, 16)
SOLVERS = ("hypre", "pardiso")
GPU_RUNS = 10


def _gpu_pairs_per_hour(ctx: _run.Context, coil, path) -> dict:
    from cunibs import Subject

    runs = 2 if ctx.quick else GPU_RUNS
    # Read once untimed, so the pace measures the work rather than whether the file is cached.
    path.read_bytes()
    _measure.sync()
    t0 = time.perf_counter()
    for _ in range(runs):
        subject = Subject.from_mesh(path)
        list(subject.iter_simulate(coil, _data.placements(subject, path)))
        subject.free()
    _measure.sync()
    wall = time.perf_counter() - t0
    pairs = runs * len(_data.TARGETS)
    return {
        "subjects": runs,
        "wall_s": wall,
        "s_per_subject": wall / runs,
        "pairs_per_hour": pairs * 3600 / wall,
    }


def run(ctx: _run.Context) -> dict | None:
    from cunibs import Coil

    sid, path, subject = _data.reference(ctx)
    mesh = mesh_arrays(subject.mesh)
    frames = _data.frames(subject, _data.placements(subject, path))
    subject.free()

    node, host = [], None
    for solver in SOLVERS:
        for n in PROCESSES[:2] if ctx.quick else PROCESSES:
            response = ctx.simnibs.call(
                "throughput",
                {"coil": _data.COIL, "didt": _data.DIDT, "solver": solver, "processes": n},
                frames=frames,
                **mesh,
            )
            if response is None:
                continue
            meta, host = response[0], response[0]["host"]
            pairs_per_hour = n * len(frames) * 3600 / meta["wall_s"]
            node.append(
                {
                    "solver": solver,
                    "processes": n,
                    "cores": meta["cores"],
                    "threads_per_process": meta["threads_per_process"],
                    "wall_s": meta["wall_s"],
                    "peak_process_gib": meta["peak_process_gib"],
                    "pairs_per_hour": pairs_per_hour,
                    "pairs_per_hour_per_core": pairs_per_hour / meta["cores"],
                }
            )
    if not node:
        return None

    best = max(node, key=lambda r: r["pairs_per_hour_per_core"])
    gpu = _gpu_pairs_per_hour(ctx, Coil.load(_data.COIL), path)
    cores_per_gpu = gpu["pairs_per_hour"] / best["pairs_per_hour_per_core"]
    return {
        "subject": sid,
        "simnibs_host": host,
        "runs": node,
        "simnibs_best": {
            k: best[k]
            for k in (
                "solver",
                "processes",
                "cores",
                "pairs_per_hour_per_core",
                "peak_process_gib",
            )
        },
        "gpu": gpu,
        "cores_per_gpu": cores_per_gpu,
        "memory_per_gpu_gib": cores_per_gpu
        * best["processes"]
        / best["cores"]
        * best["peak_process_gib"],
    }
