"""Surfaces of a head mesh as the benchmarks read and draw them.

A figure colors a cortex triangle by the gray-matter element it bounds, and draws a head and a
coil casing in section as the segments where a plane cuts their triangles, in the plane's own 2D
coordinates.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from benchmarks import _data

if TYPE_CHECKING:
    from cunibs import Coil, HeadMesh

GM_SURFACE_TAG = 1002
_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def _face_keys(tris: np.ndarray, n_nodes: int) -> np.ndarray:
    """One integer per triangle, the same whatever order its nodes are listed in."""
    return np.ravel_multi_index(tuple(np.sort(tris, axis=1).T), (n_nodes,) * 3)


def area_normals(nodes: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Each triangle's normal, with twice its area as length."""
    p = nodes[tris]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def node_normals(tris: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """The area-weighted unit normal at every node of ``tris``, whose nodes are numbered without
    gaps, from the triangles' :func:`area_normals`."""
    corners = tris.ravel()
    total = np.stack([np.bincount(corners, np.repeat(n, 3)) for n in normals.T], axis=1)
    return total / np.linalg.norm(total, axis=1, keepdims=True)


def compact(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nodes ``tris`` uses, ascending, and ``tris`` as int32 indices into them."""
    nodes, local = np.unique(tris, return_inverse=True)
    return nodes, local.astype(np.int32)


def interface_faces(
    nodes: np.ndarray, tets: np.ndarray, tags: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Faces between tissues: their nodes, the elements on the lower and the higher tag, and each
    face's normal, from the lower tag to the higher, with twice its area as length."""
    faces = np.sort(tets[:, _FACES].reshape(-1, 3), axis=1)
    key = _face_keys(faces, len(nodes))
    order = np.argsort(key, kind="stable")
    shared = np.flatnonzero(np.diff(key[order]) == 0)
    a, b = order[shared] // 4, order[shared + 1] // 4
    mixed = tags[a] != tags[b]
    a, b, tri = a[mixed], b[mixed], faces[order[shared[mixed]]]
    lo, hi = np.where(tags[a] < tags[b], (a, b), (b, a))
    normal = area_normals(nodes, tri)
    step = nodes[tets[hi]].mean(1) - nodes[tets[lo]].mean(1)
    normal *= np.sign(np.einsum("ij,ij->i", normal, step))[:, None]
    return tri, lo, hi, normal


def pial(mesh: HeadMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outer surface of the gray matter, the faces between gray matter and any tissue but white
    matter: their nodes, the gray-matter element each bounds, and each face's normal out of the
    gray matter, with twice its area as length. Almost all of it borders CSF; the rest, where the
    CSF layer is thinner than an element, borders bone, scalp or the eyes, and without it the
    surface has holes."""
    tri, lo, _, normal = interface_faces(mesh.nodes_mm, mesh.tet_nodes, mesh.tet_tags)
    # Tags are ordered, so a face with gray matter on its lower side borders a tissue other than
    # white matter.
    outer = mesh.tet_tags[lo] == _data.GRAY_MATTER
    return tri[outer], lo[outer], normal[outer]


def cortex(
    mesh: HeadMesh, center_mm: np.ndarray | None = None, radius_mm: float = math.inf
) -> tuple[np.ndarray, np.ndarray]:
    """The mesh's gray-matter surface triangles, those centred within ``radius_mm`` of
    ``center_mm`` when it is given, and the gray-matter element each bounds."""
    tris = mesh.surface(GM_SURFACE_TAG)
    if center_mm is not None:
        centroids = mesh.nodes_mm[tris].mean(axis=1)
        tris = tris[np.linalg.norm(centroids - center_mm, axis=1) <= radius_mm]
    gm = np.flatnonzero(mesh.tet_tags == _data.GRAY_MATTER)
    faces = _face_keys(mesh.tet_nodes[gm][:, _FACES].reshape(-1, 3), mesh.n_nodes)
    order = np.argsort(faces, kind="stable")
    wanted = _face_keys(tris, mesh.n_nodes)
    at = np.searchsorted(faces, wanted, sorter=order)
    face = order[np.minimum(at, len(order) - 1)]
    if missing := np.count_nonzero(faces[face] != wanted):
        raise ValueError(f"{missing} surface triangles bound no gray-matter element")
    return tris, gm[face // 4]


def section(
    tri_xyz: np.ndarray, origin: np.ndarray, e1: np.ndarray, e2: np.ndarray
) -> np.ndarray:
    """Segments ``(S, 2, 2)`` where the plane through ``origin`` spanned by the orthonormal
    ``e1, e2`` cuts the triangles ``tri_xyz`` ``(T, 3, 3)``, in ``(e1, e2)`` coordinates."""
    height = (tri_xyz - origin) @ np.cross(e1, e2)
    above = height > 0.0
    cut = above.any(axis=1) & ~above.all(axis=1)
    p, height, above = tri_xyz[cut] - origin, height[cut], above[cut]
    q, q_height = np.roll(p, -1, axis=1), np.roll(height, -1, axis=1)
    # One corner of a cut triangle lies alone on its side, so exactly two edges cross the plane.
    crosses = above != np.roll(above, -1, axis=1)
    p, height, q, q_height = p[crosses], height[crosses], q[crosses], q_height[crosses]
    points = p + (height / (height - q_height))[:, None] * (q - p)
    return (points @ np.stack([e1, e2], axis=1)).reshape(-1, 2, 2)


def surface_section(
    mesh: HeadMesh,
    tag: int,
    origin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    radius_mm: float,
) -> np.ndarray:
    """The section of one tagged surface of ``mesh`` within ``radius_mm`` of ``origin``."""
    xyz = mesh.nodes_mm[mesh.surface(tag)]
    return section(
        xyz[np.linalg.norm(xyz.mean(axis=1) - origin, axis=1) <= radius_mm], origin, e1, e2
    )


def casing_world(coil: Coil, frame: np.ndarray) -> np.ndarray:
    """The coil's casing triangles at a pose, in world mm. Every bundled coil has a casing."""
    assert coil.casing_m is not None
    return 1e3 * coil.casing_m @ frame[:3, :3].T + frame[:3, 3]


def deepest_direction(mesh: HeadMesh, coil: Coil, frame: np.ndarray) -> tuple[np.ndarray, dict]:
    """The in-plane direction, in world coordinates, from the coil axis toward the casing point
    that lies deepest below the scalp along the axis, and that point in the coil frame.

    The scalp is read as a height field along the coil axis: on a 1 mm grid across the axis, the
    outermost skin node in each cell. That is enough to say where the casing enters; the depth the
    figures report is the exact clearance."""
    rot = frame[:3, :3]
    casing = casing_world(coil, np.eye(4)).reshape(-1, 3)
    skin = (mesh.nodes_mm[np.unique(mesh.skin_tris)] - frame[:3, 3]) @ rot
    corner = np.floor(casing[:, :2].min(axis=0))
    at, skin_at = ((np.floor(p[:, :2]) - corner).astype(int) for p in (casing, skin))
    shape = at.max(axis=0) + 1
    over = np.all((skin_at >= 0) & (skin_at < shape), axis=1)
    scalp = np.full(shape, np.inf)
    np.minimum.at(scalp, tuple(skin_at[over].T), skin[over, 2])
    depth = casing[:, 2] - scalp[tuple(at.T)]
    i = int(np.argmax(depth))
    xy = casing[i, :2]
    if np.hypot(*xy) < 5.0:
        xy = np.array([1.0, 0.0])
    d = rot[:, :2] @ (xy / np.hypot(*xy))
    return d, {"deepest_local_mm": casing[i].tolist(), "deepest_grid_depth_mm": float(depth[i])}
