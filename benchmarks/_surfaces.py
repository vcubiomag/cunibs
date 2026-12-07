"""Surfaces of a head mesh as the figure benchmarks draw them.

A figure colors a cortex triangle by the gray-matter element it bounds, and draws a head and a
coil casing in section as the segments where a plane cuts their triangles, in the plane's own 2D
coordinates.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data

GM_SURFACE = 1002
SKIN_SURFACE = 1005


def bounding_tet(tris: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """For each triangle, the index into ``tets`` of the tetrahedron that has it as a face."""
    n = max(int(tris.max()), int(tets.max())) + 1
    faces = np.sort(
        np.concatenate(
            [tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]
        ),
        axis=1,
    )
    owner = np.tile(np.arange(len(tets)), 4)

    def key(f):
        return np.ravel_multi_index(f.T, (n, n, n))

    k = key(faces)
    order = np.argsort(k, kind="stable")
    k, owner = k[order], owner[order]
    q = key(np.sort(tris, axis=1))
    at = np.searchsorted(k, q)
    found = (at < len(k)) & (k[np.minimum(at, len(k) - 1)] == q)
    if not found.all():
        raise ValueError(
            f"{int((~found).sum())} surface triangles bound no gray-matter element"
        )
    return owner[at]


def pial(nodes: np.ndarray, tets: np.ndarray, tags: np.ndarray):
    """The outer surface of the gray matter, the faces between gray matter and any tissue but white
    matter: sorted nodes, the gray-matter element each bounds, and each face's normal out of the
    gray matter, with twice its area as length. Almost all of it borders CSF; the rest, where the
    CSF layer is thinner than an element, borders bone, scalp or the eyes, and without it the
    surface has holes."""
    from benchmarks.jump_residual import interface_faces

    tri, lo, hi, normal = interface_faces(nodes, tets, tags)
    # Tags are ordered, so a face with gray matter on its lower side borders a tissue other than
    # white matter.
    keep = tags[lo] == _data.GRAY_MATTER
    return tri[keep], lo[keep], normal[keep], tags[hi[keep]]


def section(
    tri_xyz: np.ndarray, origin: np.ndarray, e1: np.ndarray, e2: np.ndarray
) -> np.ndarray:
    """Segments ``(S, 2, 2)`` where the plane through ``origin`` spanned by the orthonormal
    ``e1, e2`` cuts the triangles ``tri_xyz`` ``(T, 3, 3)``, in ``(e1, e2)`` coordinates."""
    normal = np.cross(e1, e2)
    d = (tri_xyz - origin) @ normal
    pos = d > 0.0
    cut = pos.any(axis=1) & ~pos.all(axis=1)
    tri, d = tri_xyz[cut], d[cut]
    segs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        crosses = (d[:, a] > 0.0) != (d[:, b] > 0.0)
        t = d[:, a] / np.where(crosses, d[:, a] - d[:, b], 1.0)
        p = tri[:, a] + t[:, None] * (tri[:, b] - tri[:, a])
        segs.append(np.where(crosses[:, None], p, np.nan))
    pts = np.stack(segs, axis=1)
    out = []
    for row in pts:
        hit = row[~np.isnan(row[:, 0])]
        if len(hit) >= 2:
            out.append(hit[:2])
    if not out:
        return np.zeros((0, 2, 2))
    seg = np.asarray(out) - origin
    return np.stack([seg @ e1, seg @ e2], axis=-1)


def surface_section(mesh, tag: int, origin, e1, e2, radius_mm: float) -> np.ndarray:
    """The section of one tagged surface of ``mesh`` within ``radius_mm`` of ``origin``."""
    tris = mesh.surf_tris[mesh.surf_tags == tag]
    xyz = mesh.nodes_mm[tris]
    near = np.linalg.norm(xyz.mean(axis=1) - origin, axis=1) <= radius_mm
    return section(xyz[near], np.asarray(origin, float), e1, e2)


def casing_world(coil, matrix: np.ndarray) -> np.ndarray:
    """The coil's casing triangles at a pose, in world mm."""
    c = coil.casing_m * 1000.0
    return c @ matrix[:3, :3].T + matrix[:3, 3]
