"""What one coil placement costs, split by what each piece of work is reused across.

Backs the forward-solve rows of the cuNIBS cost and workflow tables, the setup time quoted
throughout that paper, and the recovery operator's build time and size and the reference head's
gray-matter edge length quoted in the recovery paper. Work is split by
what it depends on: the mesh (import, solver setup, recovery operator), the coil, and the
placement. That split is the only one where a ratio against SimNIBS compares like with like.
Dividing one code's "evaluate" by the other's measures which side happened to do the work earlier.

"Cold" is the first subject in this process, so it includes the library's one-time CUDA module
loads, and it happens once. The same path is then repeated on further subjects, and its median is
what every subject after the first costs. A warm placement is timed through ``Subject.simulate``
with |E| for every element returned to the host, the output the SimNIBS solves it is compared with
also produce.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

from benchmarks import _data, _measure, _run

NEXT_SUBJECTS = 5


def _cold(path) -> tuple[dict[str, float], object, object, object]:
    """Each step from a mesh file to the first field, in the order a user takes them."""
    from cunibs import Coil, HeadMesh, Subject
    from cunibs.fem import ensure_recovery

    ms = {}
    ms["mesh_import"], mesh = _measure.once(lambda: HeadMesh.load(path))
    subject = Subject(mesh)
    ms["setup"], _ = _measure.once(lambda: subject.context)
    ms["recovery_operator"], _ = _measure.once(
        lambda: ensure_recovery(subject.context, "harmonic")
    )
    ms["coil_load"], coil = _measure.once(lambda: Coil.load(_data.COIL))
    # Choosing the pose is the user's input, not work the library does, so it is not timed.
    (placement,) = _data.placements(subject, path, labels=("C3",))
    ms["first_placement"], _ = _measure.once(
        lambda: subject.simulate(coil, placement, _data.DIDT, magnitude=True)
    )
    ms["total"] = sum(ms.values())
    return ms, subject, coil, placement


def _operator_gib(operator) -> float:
    import cupy as cp

    arrays = (getattr(operator, f.name) for f in dataclasses.fields(operator))
    return sum(a.nbytes for a in arrays if isinstance(a, cp.ndarray)) / 2**30


def _gray_matter_edge_mm(mesh) -> float:
    """The median length of the edges of the gray-matter tetrahedra, each edge counted once."""
    nodes = np.asarray(mesh.nodes_mm, np.float64)
    tets = np.asarray(mesh.tet_nodes, np.int64)[np.asarray(mesh.tet_tags) == _data.GRAY_MATTER]
    ends = np.concatenate([tets[:, [i, j]] for i, j in itertools.combinations(range(4), 2)])
    ends.sort(axis=1)
    edges = np.unique(ends[:, 0] * len(nodes) + ends[:, 1])
    a, b = np.divmod(edges, len(nodes))
    return float(np.median(np.linalg.norm(nodes[a] - nodes[b], axis=1)))


def run(ctx: _run.Context) -> dict:
    from cunibs.fem import ensure_recovery

    path = ctx.data.mesh(ctx.data.reference_subject)
    # Read once untimed, so the import measures parsing rather than whether the operating system
    # still has the file cached.
    path.read_bytes()
    first, subject, _, _ = _cold(path)
    later = []
    for _ in range(2 if ctx.quick else NEXT_SUBJECTS):
        subject.free()
        with _measure.PeakMemory() as peak:
            ms, subject, coil, placement = _cold(path)
        later.append(ms)

    n = 20 if ctx.quick else 200
    user = _measure.timed(
        lambda: subject.simulate(coil, placement, _data.DIDT, magnitude=True), n
    )
    next_total = float(np.median([r["total"] for r in later]))
    values = {
        "subject": ctx.data.reference_subject,
        "n_tets": subject.mesh.n_tets,
        "gm_median_edge_mm": _gray_matter_edge_mm(subject.mesh),
        "recovery_operator_gib": _operator_gib(ensure_recovery(subject.context, "harmonic")),
        "coil": _data.COIL,
        "cold_ms": first,
        "head_setup_ms": first["mesh_import"] + first["setup"] + first["recovery_operator"],
        "next_subject_ms": {"total": next_total},
        "one_time_share": 1 - next_total / first["total"],
        "placement_ms": {"simulate": _measure.stats(user)},
        "peak_device_mib": peak.peak_mib,
    }

    simnibs = ctx.latest("simnibs_timing")
    if simnibs and simnibs.get("configs"):
        cold = min(simnibs["configs"], key=lambda c: c["cold_s"])
        sweep = min(simnibs["configs"], key=lambda c: c["steady_placement_s"])
        s = {k: v * 1e3 for k, v in cold["setup_s"].items()}
        warm_ms = values["placement_ms"]["simulate"]["median"]
        values["simnibs"] = {
            "machine": simnibs["machine"],
            "cold": simnibs["best"]["cold"],
            "sweep": simnibs["best"]["sweep"],
        }
        values["speedup"] = {
            "one_placement_from_cold": cold["cold_s"] * 1e3 / first["total"],
            "mesh_import": s["mesh_read_s"] / first["mesh_import"],
            "setup": (s["conductivity_s"] + s["assemble_s"] + s["prepare_solver_s"])
            / first["setup"],
            "coil_load": s["coil_load_s"] / first["coil_load"],
            "warm_placement": sweep["steady_placement_s"] * 1e3 / warm_ms,
        }

    # OnlineFEM's full-volume output is the like-for-like counterpart.
    onlinefem = ctx.latest("simnibs_onlinefem")
    if onlinefem:
        cold, sweep = onlinefem["best"]["cold"]["volume"], onlinefem["best"]["sweep"]["volume"]
        values["onlinefem"] = {"machine": onlinefem["machine"], "cold": cold, "sweep": sweep}
        values["speedup_vs_onlinefem"] = {
            "one_placement_from_cold": cold["s"] * 1e3 / first["total"],
            "warm_placement": sweep["s"] * 1e3 / values["placement_ms"]["simulate"]["median"],
        }
    return values
