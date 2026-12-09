"""The normal field on the outer gray-matter surface under three recovery rules, in one pair.

Backs fig_surface of the recovery paper and the numbers quoted with it: the median and 5th to 95th
percentile of nodal SPR's normal field over harmonic recovery's near the peak, tissue SPR's
median, and harmonic recovery's largest normal field near the peak. The pair is interface_case's,
so the paper's interface examples stay on one subject. The surface is the gray matter's outer
boundary, where the jump lies (see ``_surfaces.pial``); ``middle_surface`` covers the middle
gray-matter surface. At each of
its nodes the normal is the area-weighted mean of the incident faces' normals, out of the gray
matter, and each rule's recovered field is read on the gray-matter side of the node: tissue SPR
and harmonic recovery have a separate gray-matter value there, nodal SPR has one value per node.

The surface triangles and nodes, E.n per rule at the surface nodes, the coil frame and the
harmonic peak go to ``surface_case.npz`` beside this machine's results.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _run
from benchmarks._surfaces import pial

RULES = ("spr_global", "spr_tissue", "harmonic")
# "Near the peak": surface nodes within this distance of harmonic's peak, in the plane across
# the coil axis, as the figure's window is.
WINDOW_HALF_MM = 25.0
# Ratios are taken only where harmonic's |E.n| is at least this fraction of its largest value in
# the window, so they are not dominated by nodes where the normal field crosses zero.
RATIO_FLOOR = 0.1


def run(ctx: _run.Context) -> dict:
    import cupy as cp

    from cunibs import Coil, Subject
    from cunibs.fem import outer_boundary_nodes

    pair = ctx.latest("interface_case")
    if pair is None:
        raise RuntimeError("run interface_case first")
    path = ctx.data.mesh(pair["subject"])
    subject = Subject.from_mesh(path)
    (placement,) = _data.placements(subject, path, labels=(pair["target"],))
    mesh = subject.mesh
    nodes = np.asarray(mesh.nodes_mm, dtype=np.float64)
    tets = np.asarray(mesh.tet_nodes, dtype=np.int64)
    tags = np.asarray(mesh.tet_tags)
    tri, _, doubled, _ = pial(nodes, tets, tags)

    on_outer = cp.asnumpy(outer_boundary_nodes(subject.context.tet_nodes, mesh.n_nodes)) > 0
    surface_nodes = np.unique(tri)
    total = np.zeros_like(nodes)
    np.add.at(total, tri.ravel(), np.repeat(doubled, 3, axis=0))
    normal = total[surface_nodes] / np.linalg.norm(total[surface_nodes], axis=1, keepdims=True)

    coil = Coil.load(_data.COIL)
    En = {}
    for mode in RULES:
        r = subject.simulate(coil, placement, _data.DIDT, nodal=True, recovery=mode)
        field = r.nodal_field("gray_matter")[surface_nodes].astype(np.float64)
        En[mode] = np.einsum("ij,ij->i", field, normal)
        if mode == "harmonic":
            peak = np.asarray(r.summary["peak_location_mm"], dtype=np.float64)
            frame = np.asarray(r.transform, dtype=np.float64)
    subject.free()

    rel = nodes[surface_nodes] - peak
    inplane = rel @ frame[:3, :2]
    near = np.all(np.abs(inplane) <= WINDOW_HALF_MM, axis=1) & ~on_outer[surface_nodes]
    harm = En["harmonic"]
    ok = near & np.isfinite(harm)
    largest = float(np.max(np.abs(harm[ok])))
    use = ok & (np.abs(harm) >= RATIO_FLOOR * largest)
    ratios = {}
    for mode in ("spr_global", "spr_tissue"):
        sel = use & np.isfinite(En[mode])
        q = En[mode][sel] / harm[sel]
        p5, med, p95 = np.percentile(q, [5, 50, 95])
        ratios[mode] = {"median": med, "p5": p5, "p95": p95, "n": int(sel.sum())}

    index = np.full(len(nodes), -1)
    index[surface_nodes] = np.arange(len(surface_nodes))
    np.savez_compressed(
        ctx.artifact("surface_case.npz"),
        nodes_mm=nodes[surface_nodes],
        tris=index[tri].astype(np.int32),
        coil_frame=frame,
        peak_mm=peak,
        **{f"En_{m}": En[m].astype(np.float32) for m in RULES},
    )
    return {
        "subject": pair["subject"],
        "target": pair["target"],
        "coil": _data.COIL,
        "window_half_mm": WINDOW_HALF_MM,
        "harmonic_window_max": largest,
        "ratio_to_harmonic": ratios,
    }
