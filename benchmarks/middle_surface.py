"""How the recovery rule changes the field on the middle gray-matter surface, over the cohort.

Backs the recovery paper's middle-surface results: the median change from ``harmonic`` in the
surface peak |E| and its 99.9th percentile, the median distance between the surface peaks and the
number of pairs where it exceeds ``FAR_MM``, and the median ratio of the normal component to
``harmonic``'s near the peak. The surface is CHARM's ``central`` surface of each subject, the one
SimNIBS maps fields onto by default.

Each vertex takes its value as SimNIBS's ``middle_gm_interpolation`` does: from the gray-matter
tetrahedron that contains it, by barycentric interpolation of the rule's gray-matter nodal values.
For tissue SPR that is exactly SimNIBS's default (``continuous=False``), and for nodal SPR its
``continuous=True``. The element field takes the containing tetrahedron's value. SimNIBS fills a
vertex outside the gray matter with the element field of the nearest gray-matter tetrahedron
whatever the rule, so those vertices are left out here, and their share is reported.

The normal component uses the area-weighted vertex normal of the surface. Its ratio to
``harmonic`` is taken over the vertices within ``WINDOW_HALF_MM`` of ``harmonic``'s surface peak
in the plane across the coil axis, where ``harmonic``'s normal component is at least
``RATIO_FLOOR`` of its largest value there, as in ``surface_case``.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _measure, _run
from benchmarks.recovery_in_practice import median_ci
from cunibs import RECOVERY_MODES as MODES

FAR_MM = 10.0
WINDOW_HALF_MM = 25.0
RATIO_FLOOR = 0.1
CELL_MM = 2.0
# A vertex on a shared face lies in either tetrahedron; the tolerance keeps it in one of them.
INSIDE_TOL = 1e-9


def _locate(points: np.ndarray, nodes: np.ndarray, tets: np.ndarray):
    """The row of ``tets`` containing each point (-1 for none) and the point's barycentric
    coordinates in it, via a uniform grid over the tetrahedra's bounding boxes."""
    v = nodes[tets]
    origin = v.min(axis=(0, 1))
    lo = np.floor((v.min(axis=1) - origin) / CELL_MM).astype(np.int64)
    hi = np.floor((v.max(axis=1) - origin) / CELL_MM).astype(np.int64)
    dims = hi.max(axis=0) + 1
    span = hi - lo + 1

    keys, owners = [], []
    for dx in range(span[:, 0].max()):
        for dy in range(span[:, 1].max()):
            for dz in range(span[:, 2].max()):
                d = np.array([dx, dy, dz])
                sel = np.flatnonzero(np.all(d < span, axis=1))
                c = lo[sel] + d
                keys.append(np.ravel_multi_index(c.T, dims))
                owners.append(sel)
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    order = np.argsort(keys, kind="stable")
    keys, owners = keys[order], owners[order]

    edges = v[:, 1:] - v[:, :1]
    inv = np.linalg.inv(np.transpose(edges, (0, 2, 1)))

    found = np.full(len(points), -1, dtype=np.int64)
    bary = np.zeros((len(points), 4))
    cell = np.floor((points - origin) / CELL_MM).astype(np.int64)
    valid = np.all((cell >= 0) & (cell < dims), axis=1)
    pk = np.full(len(points), -1, dtype=np.int64)
    pk[valid] = np.ravel_multi_index(cell[valid].T, dims)
    start = np.searchsorted(keys, pk, side="left")
    count = np.searchsorted(keys, pk, side="right") - start
    count[~valid] = 0
    for chunk in np.array_split(np.arange(len(points)), max(1, int(count.sum()) // 4_000_000)):
        n = count[chunk]
        pt = np.repeat(chunk, n)
        offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        cand = owners[np.repeat(start[chunk], n) + offset]
        lam = np.einsum("kij,kj->ki", inv[cand], points[pt] - v[cand, 0])
        l0 = 1.0 - lam.sum(axis=1)
        inside = np.all(lam >= -INSIDE_TOL, axis=1) & (l0 >= -INSIDE_TOL)
        # The first containing candidate of each point wins.
        hit = np.flatnonzero(inside)
        p_hit, first = np.unique(pt[hit], return_index=True)
        k = hit[first]
        found[p_hit] = cand[k]
        bary[p_hit] = np.column_stack([l0[k], lam[k]])
    return found, bary


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p = vertices[faces]
    doubled = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    total = np.zeros_like(vertices)
    np.add.at(total, faces.ravel(), np.repeat(doubled, 3, axis=0))
    return total / np.linalg.norm(total, axis=1, keepdims=True)


def _pair(fields: dict, vertices, normal, frame) -> dict:
    magn = {m: np.linalg.norm(f, axis=1) for m, f in fields.items()}
    peak_at = {m: int(np.argmax(magn[m])) for m in MODES}
    En = {m: np.einsum("ij,ij->i", f, normal) for m, f in fields.items()}

    inplane = (vertices - vertices[peak_at["harmonic"]]) @ frame[:3, :2]
    near = np.all(np.abs(inplane) <= WINDOW_HALF_MM, axis=1)
    harm = En["harmonic"]
    use = near & (np.abs(harm) >= RATIO_FLOOR * np.max(np.abs(harm[near])))
    out = {}
    for m in MODES:
        out[m] = {
            "peak": float(magn[m][peak_at[m]]),
            "p99.9": float(np.percentile(magn[m], 99.9)),
            "peak_mm": vertices[peak_at[m]].tolist(),
            "normal_ratio_near_peak": float(np.median(En[m][use] / harm[use])),
        }
    return out


def _subject(sid: str, ctx: _run.Context) -> list[dict]:
    from cunibs import Coil, Subject

    path = ctx.data.mesh(sid)
    subject = Subject.from_mesh(path)
    mesh = subject.mesh
    nodes = np.asarray(mesh.nodes_mm, dtype=np.float64)
    tets = np.asarray(mesh.tet_nodes, dtype=np.int64)
    tags = np.asarray(mesh.tet_tags)
    gm = np.flatnonzero(tags == _data.GRAY_MATTER)

    vertices, faces = ctx.data.middle_surface(sid)
    normal = _vertex_normals(vertices, faces)
    row, bary = _locate(vertices, nodes, tets[gm])
    inside = row >= 0
    tet = gm[row[inside]]
    corners = tets[tet]
    w = bary[inside]

    # A node is on an interface when its tetrahedra carry more than one tissue.
    lo_tag = np.full(len(nodes), np.iinfo(tags.dtype).max, dtype=tags.dtype)
    hi_tag = np.zeros(len(nodes), dtype=tags.dtype)
    np.minimum.at(lo_tag, tets.ravel(), np.repeat(tags, 4))
    np.maximum.at(hi_tag, tets.ravel(), np.repeat(tags, 4))
    interface = lo_tag != hi_tag

    placements = _data.placements(subject, path)
    coil = Coil.load(_data.COIL)
    fields = [{} for _ in placements]
    frames = [None] * len(placements)
    for mode in MODES:
        nodal = mode != "raw"
        results = subject.iter_simulate(
            coil, placements, _data.DIDT, vectors=not nodal, nodal=nodal, recovery=mode
        )
        for i, r in enumerate(results):
            if nodal:
                nf = r.nodal_field("gray_matter").astype(np.float64)
                fields[i][mode] = np.einsum("kc,kcj->kj", w, nf[corners])
            else:
                fields[i][mode] = np.asarray(r.E, dtype=np.float64)[tet]
            frames[i] = np.asarray(r.transform, dtype=np.float64)
    subject.free()

    shared = {
        "subject": sid,
        "frac_outside": float(1 - inside.mean()),
        "frac_in_interface_tet": float(interface[corners].any(axis=1).mean()),
    }
    return [
        shared | {"target": t} | {"modes": _pair(f, vertices[inside], normal[inside], fr)}
        for t, f, fr in zip(_data.TARGETS, fields, frames, strict=True)
    ]


def run(ctx: _run.Context) -> dict:
    subjects = ctx.data.subjects[:2] if ctx.quick else ctx.data.subjects
    cases = []
    for sid in subjects:
        cases += _subject(sid, ctx)
        _measure.free_pools()
    groups = [c["subject"] for c in cases]

    def change(mode, q):
        return (
            100
            * float(np.median([c["modes"][mode][q] / c["modes"]["harmonic"][q] for c in cases]))
            - 100
        )

    rules = {}
    for mode in MODES[:3]:
        shift = np.array(
            [
                np.linalg.norm(
                    np.subtract(c["modes"][mode]["peak_mm"], c["modes"]["harmonic"]["peak_mm"])
                )
                for c in cases
            ]
        )
        rules[mode] = {
            "peak_change_pct": change(mode, "peak"),
            "p999_change_pct": change(mode, "p99.9"),
            "peak_shift_mm": median_ci(shift, groups),
            "n_peak_far": int(np.sum(shift > FAR_MM)),
            "n_peak_below_harmonic": int(
                sum(c["modes"][mode]["peak"] < c["modes"]["harmonic"]["peak"] for c in cases)
            ),
            "normal_ratio_near_peak": float(
                np.median([c["modes"][mode]["normal_ratio_near_peak"] for c in cases])
            ),
        }
    per_subject = {c["subject"]: c for c in cases}.values()
    return {
        "coil": _data.COIL,
        "subjects": subjects,
        "n_pairs": len(cases),
        "far_mm": FAR_MM,
        "window_half_mm": WINDOW_HALF_MM,
        "cases": cases,
        "frac_outside": float(np.median([c["frac_outside"] for c in per_subject])),
        "frac_in_interface_tet": float(
            np.median([c["frac_in_interface_tet"] for c in per_subject])
        ),
        "rules": rules,
    }
