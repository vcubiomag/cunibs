"""Shared test fixtures: synthetic cubes, coils, and the cropped real head-mesh patch.

The ``Subject`` fixtures are session-scoped so the GPU context and UQ precompute are built
once for the whole run. Never call ``.free()`` on one, and never mutate its ``HeadMesh``
(``tet_barycenters_mm`` is a ``cached_property``). Take the ``fresh_subject`` factory instead.
"""

from __future__ import annotations

import gc
import gzip
import json
import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from cunibs.mesh import SKIN_SURFACE_TAG, HeadMesh

DATA_DIR = Path(__file__).parent / "data"
PATCH_GZ = DATA_DIR / "head_patch_r25.msh.gz"
PATCH_MANIFEST = DATA_DIR / "head_patch_r25.json"
# The published head the patch is cropped from, read from the dataset ``CUNIBS_HEADS`` names.
REFERENCE_SUBJECT = "599671"

_CUBE_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
)
_CUBE_TETS = np.array(
    [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ],
    dtype=np.int32,
)
_CUBE_TRIS = np.array(
    [
        [0, 2, 3],
        [0, 3, 1],  # z=0
        [4, 5, 7],
        [4, 7, 6],  # z=1
        [0, 1, 5],
        [0, 5, 4],  # y=0
        [2, 6, 7],
        [2, 7, 3],  # y=1
        [0, 4, 6],
        [0, 6, 2],  # x=0
        [1, 3, 7],
        [1, 7, 5],  # x=1
    ],
    dtype=np.int32,
)


@cache
def has_gpu() -> bool:
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    # cupy raises its own driver/runtime errors when no device or driver is present.
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(items):
    no_gpu = pytest.mark.skip(reason="no CUDA GPU available")
    no_patch = pytest.mark.skip(reason=f"missing {PATCH_GZ}")
    no_reference = pytest.mark.skip(reason="CUNIBS_HEADS is not set")
    gpu_ok = has_gpu()
    patch_ok = PATCH_GZ.exists()
    reference_ok = bool(os.environ.get("CUNIBS_HEADS"))
    for item in items:
        if "gpu" in item.keywords and not gpu_ok:
            item.add_marker(no_gpu)
        if "realmesh" in item.keywords and not patch_ok:
            item.add_marker(no_patch)
        if "reference" in item.keywords and not reference_ok:
            item.add_marker(no_reference)


@pytest.fixture(scope="session")
def cp():
    import cupy

    return cupy


def _icosphere(radius: float, levels: int) -> np.ndarray:
    """Triangles ``(T, 3, 3)`` of an icosphere, outward wound."""
    t = (1.0 + 5.0**0.5) / 2.0
    v = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ]
    )
    tri = v[f]
    for _ in range(levels):
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = np.concatenate(
            [np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        )
    tri = tri / np.linalg.norm(tri, axis=2, keepdims=True) * radius
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (n * tri.mean(1)).sum(1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


class _Scalp:
    """The scalp attributes of a solver context, for geometry that reads nothing else."""

    def __init__(self, tri: np.ndarray, cp) -> None:
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        self.skin_verts = cp.asarray(tri, dtype=cp.float32)
        self.skin_tri_normals = cp.asarray(n, dtype=cp.float32)


SPHERE_R_MM = 90.0


@pytest.fixture(scope="module")
def sphere(cp):
    """A sphere scalp of radius 90 mm about the origin."""
    return _Scalp(_icosphere(SPHERE_R_MM, 6), cp)


def _skin_normals_of(mesh: HeadMesh) -> np.ndarray:
    """Smoothed skin-triangle normals for ``mesh``, through the device path that builds them.

    A ``HeadMesh`` carries no normals of its own; a solver context does, as ``skin_tri_normals``.
    The fixtures below are for tests that want only the surface geometry, not a whole context.
    """
    import cupy as cp

    from cunibs.fem.context import skin_triangle_normals

    return cp.asnumpy(
        skin_triangle_normals(cp.asarray(mesh.nodes_mm), cp.asarray(mesh.skin_tris))
    )


@pytest.fixture(scope="session")
def cube_skin_normals(cube_mesh) -> np.ndarray:
    """Smoothed skin-triangle normals of ``cube_mesh``."""
    return _skin_normals_of(cube_mesh)


@pytest.fixture(scope="session")
def patch_skin_normals(patch_mesh) -> np.ndarray:
    """Smoothed skin-triangle normals of the cropped real-head patch."""
    return _skin_normals_of(patch_mesh)


@pytest.fixture
def device_memory(cp):
    """Reads the device bytes this process holds, which the other programs on the card do not
    move. CuPy's pools would miss what the native state allocates."""
    from cuda.core import Device

    device = Device().to_system_device()

    def read() -> int:
        gc.collect()
        cp.cuda.Device().synchronize()
        held = [
            p.used_gpu_memory for p in device.compute_running_processes if p.pid == os.getpid()
        ]
        if not held:
            pytest.skip("NVML does not list this process, as inside a container")
        return held[0]

    return read


@pytest.fixture(scope="session", autouse=True)
def _free_gpu_pool():
    yield
    if has_gpu():
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()


def scalp_surface(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(surf_tris, surf_tags)`` for a mesh whose only surface is its scalp."""
    tris = np.ascontiguousarray(tris, dtype=np.int32)
    return tris, np.full(tris.shape[0], SKIN_SURFACE_TAG, dtype=np.int32)


@pytest.fixture(scope="session")
def cube_mesh() -> HeadMesh:
    """A solvable 100 mm all-gray-matter cube."""
    surf_tris, surf_tags = scalp_surface(_CUBE_TRIS)
    return HeadMesh(
        nodes_mm=np.ascontiguousarray(_CUBE_CORNERS * 100.0),
        tet_nodes=_CUBE_TETS.copy(),
        tet_tags=np.full(_CUBE_TETS.shape[0], 2, dtype=np.int32),
        surf_tris=surf_tris,
        surf_tags=surf_tags,
    )


@pytest.fixture(scope="session")
def two_tissue_cube_mesh() -> HeadMesh:
    """A 100 mm cube split into gray matter (2) and CSF (3) so |E| depends on the σ ratio."""
    surf_tris, surf_tags = scalp_surface(_CUBE_TRIS)
    return HeadMesh(
        nodes_mm=np.ascontiguousarray(_CUBE_CORNERS * 100.0),
        tet_nodes=_CUBE_TETS.copy(),
        tet_tags=np.array([2, 2, 2, 3, 3, 3], dtype=np.int32),
        surf_tris=surf_tris,
        surf_tags=surf_tags,
    )


#: The conforming interface plane of ``two_region_mesh``, in mm.
TWO_REGION_Z0 = 50.0


def _boundary_faces(tets: np.ndarray, nodes: np.ndarray | None = None) -> np.ndarray:
    """Faces owned by exactly one tetrahedron, i.e. the outer surface of the volume.

    Pass ``nodes`` to wind them consistently outward. Unoriented faces are fine for asking which
    nodes are on the boundary, but a mesh built from them has neighbouring triangle normals
    pointing opposite ways, and the area-weighted smoothing in ``skin_triangle_normals`` then
    cancels them to zero.
    """
    corners = tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    opposite = tets[:, [3, 2, 1, 0]].reshape(-1)
    _, inverse, counts = np.unique(
        np.sort(corners, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    # NumPy 2.0 returns the inverse as a column, later releases as a vector.
    keep = counts[inverse.reshape(-1)] == 1
    faces, opposite = corners[keep], opposite[keep]
    if nodes is None:
        return faces
    tri = nodes[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = np.einsum("ij,ij->i", normal, nodes[opposite] - tri[:, 0]) > 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces


def _grid_tet_mesh(
    cells: int, *, keep_plane_z: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A 100 mm ``cells``-cubed grid of the 6-tet cube, with interior nodes jittered.

    Every corner of the 8-node ``cube_mesh`` is on the outer boundary, so it can only ever exercise
    a recovery's boundary rule. This is the smallest mesh that reaches the interior branch.
    Jittering breaks the grid symmetry that would otherwise flatter a patch fit; boundary nodes
    stay put so the outer surface is planar, and so do the nodes at ``keep_plane_z``, which keeps
    an interface plane flat and conforming.
    """
    rng = np.random.default_rng(0)
    gid = np.arange((cells + 1) ** 3).reshape((cells + 1,) * 3)
    lin = np.linspace(0.0, 100.0, cells + 1)
    nodes = np.stack(np.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3)
    movable = np.ones((cells + 1,) * 3, dtype=bool)
    movable[[0, -1], :, :] = movable[:, [0, -1], :] = movable[:, :, [0, -1]] = False
    movable = movable.ravel()
    if keep_plane_z is not None:
        movable &= ~np.isclose(nodes[:, 2], keep_plane_z)
    nodes[movable] += rng.uniform(-0.25, 0.25, (int(movable.sum()), 3)) * (100.0 / cells)
    tets = np.concatenate(
        [
            gid[
                i + _CUBE_CORNERS[:, 0],
                j + _CUBE_CORNERS[:, 1],
                k + _CUBE_CORNERS[:, 2],
            ][_CUBE_TETS]
            for i in range(cells)
            for j in range(cells)
            for k in range(cells)
        ]
    )
    return np.ascontiguousarray(nodes), np.ascontiguousarray(tets, dtype=np.int32)


def _grid_head_mesh(nodes: np.ndarray, tets: np.ndarray, tags: np.ndarray) -> HeadMesh:
    surf_tris, surf_tags = scalp_surface(_boundary_faces(tets, nodes))
    return HeadMesh(
        nodes_mm=nodes,
        tet_nodes=tets,
        tet_tags=tags,
        surf_tris=surf_tris,
        surf_tags=surf_tags,
    )


@pytest.fixture(scope="session")
def boundary_faces():
    """The outer-surface faces of a tet mesh, for tests that need a reference set."""
    return _boundary_faces


@pytest.fixture(scope="session")
def refined_cube_mesh() -> HeadMesh:
    """A jittered 6-cubed all-gray-matter cube: 343 nodes, 1296 tets, 125 of them interior."""
    nodes, tets = _grid_tet_mesh(cells=6)
    return _grid_head_mesh(nodes, tets, np.full(tets.shape[0], 2, dtype=np.int32))


@pytest.fixture(scope="session")
def two_region_z0() -> float:
    """The z of the conforming interface plane in ``two_region_mesh``, in mm."""
    return TWO_REGION_Z0


@pytest.fixture(scope="session")
def two_region_mesh() -> HeadMesh:
    """A cube split at ``TWO_REGION_Z0`` into gray matter below and CSF above.

    The interface stays flat and conforming, so every tetrahedron lies wholly on one side. That
    is what lets a test compare against a two-region analytic solution without also paying for
    geometric error.
    """
    nodes, tets = _grid_tet_mesh(cells=12, keep_plane_z=TWO_REGION_Z0)
    tags = np.where(nodes[tets].mean(axis=1)[:, 2] < TWO_REGION_Z0, 2, 3).astype(np.int32)
    return _grid_head_mesh(nodes, tets, tags)


@pytest.fixture(scope="session")
def refined_cube_subject(refined_cube_mesh):
    from cunibs import Subject

    return Subject(refined_cube_mesh)


@pytest.fixture(scope="session")
def stiffness():
    """Assembles the stiffness matrix of a context's mesh in fp64, any tag's conductivity replaced."""

    def assemble(ctx, sigma_by_tag=None):
        import cupy as cp
        import cupyx.scipy.sparse as csp

        from cunibs.fem import TISSUE_CONDUCTIVITY

        nodes, tets = ctx.nodes_mm, ctx.tet_nodes
        a, b, c = (nodes[tets[:, i]] - nodes[tets[:, 0]] for i in (1, 2, 3))
        g = cp.stack([cp.cross(b, c), cp.cross(c, a), cp.cross(a, b)], axis=1)
        det = (a * g[:, 0]).sum(axis=1)
        g *= 1e3 / det[:, None, None]
        g = cp.concatenate([-g.sum(axis=1, keepdims=True), g], axis=1)

        table = np.zeros(max(TISSUE_CONDUCTIVITY) + 1)
        for tag, value in {**TISSUE_CONDUCTIVITY, **(sigma_by_tag or {})}.items():
            table[tag] = value
        vc = cp.abs(det) * 1e-9 / 6 * cp.asarray(table)[ctx.tet_tags]
        values = cp.einsum("e,eic,ejc->eij", vc, g, g)
        rows, cols = cp.repeat(tets, 4, axis=1), cp.tile(tets, (1, 4))
        n = int(ctx.n_nodes)
        return csp.coo_matrix(
            (values.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n)
        ).tocsr()

    return assemble


@pytest.fixture
def block_width(monkeypatch):
    """A context manager capping the chunk width of sweeps started inside it, as running out of
    device memory does."""

    @contextmanager
    def cap(k: int):
        with monkeypatch.context() as patch:
            patch.setattr("cunibs.simulation.MAX_BLOCK", k)
            yield

    return cap


@pytest.fixture(scope="session")
def synthetic_coil():
    """A two-dipole coil in its local frame."""
    from cunibs.coil import Coil

    return Coil(
        positions_m=np.array([[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float64),
        moments=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64),
        name="synthetic",
        didt_max=100e6,
    )


@pytest.fixture(scope="session")
def figure8_coil():
    """A wider dipole pair, so the field over the cube is non-trivial."""
    from cunibs.coil import Coil

    return Coil(
        positions_m=np.array([[-0.03, 0.0, 0.0], [0.03, 0.0, 0.0]], dtype=np.float64),
        moments=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64),
        name="test",
        didt_max=150e6,
    )


@pytest.fixture(scope="session")
def d70_coil():
    from cunibs.coil import Coil

    return Coil.load("MagStim_D70")


@pytest.fixture(scope="session")
def patch_manifest() -> dict:
    return json.loads(PATCH_MANIFEST.read_text())


@pytest.fixture(scope="session")
def patch_mesh_path(tmp_path_factory) -> Path:
    """Decompress the committed patch once per session (the parser needs a real path)."""
    path = tmp_path_factory.mktemp("mesh") / "head_patch_r25.msh"
    path.write_bytes(gzip.decompress(PATCH_GZ.read_bytes()))
    return path


@pytest.fixture(scope="session")
def patch_mesh(patch_mesh_path) -> HeadMesh:
    from cunibs.mesh import HeadMesh

    return HeadMesh.load(patch_mesh_path)


@pytest.fixture(scope="session")
def patch_top_mm(patch_mesh) -> np.ndarray:
    """The topmost scalp node of the patch, the canonical coil target."""
    skin_nodes = np.unique(patch_mesh.skin_tris)
    coords = patch_mesh.nodes_mm[skin_nodes]
    return np.ascontiguousarray(coords[np.argmax(coords[:, 2])])


# The cube heads face +y with their left at -x, so the top face's centre line x = 50 is the midline.
CUBE_FIDUCIALS = {
    "Nz": [50.0, 100.0, 50.0],
    "Iz": [50.0, 0.0, 50.0],
    "LPA": [0.0, 50.0, 50.0],
    "RPA": [100.0, 50.0, 50.0],
}


def top_pose(center, handle, distance=4.0):
    """The coil over a point on a cube's top face, its origin ``distance`` above and its handle
    toward ``handle``."""
    from cunibs import CoilPose

    y = np.asarray(handle, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    y[2] = 0.0
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, -1.0])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = np.cross(y, z), y, z
    m[:3, 3] = np.asarray(center, dtype=np.float64) + [0.0, 0.0, distance]
    return CoilPose(m)


@pytest.fixture(scope="session")
def cube_pose():
    """:func:`top_pose`, for tests that pose a coil on a cube."""
    return top_pose


def normal_pose(subject, center, handle, distance=4.0):
    """The coil held along the scalp normal at ``center``, its origin ``distance`` out and its
    handle toward ``handle``: the rigid frame the solver tests use."""
    from cunibs.placement import scalp_normal_poses

    return scalp_normal_poses(subject, [center], [handle], distance)[0]


@pytest.fixture(scope="session")
def patch_placement(patch_subject, patch_top_mm):
    return normal_pose(patch_subject, patch_top_mm, patch_top_mm + np.array([0.0, 50.0, 0.0]))


@pytest.fixture(scope="session")
def cube_subject(cube_mesh):
    from cunibs import Subject

    return Subject(cube_mesh, fiducials=CUBE_FIDUCIALS)


@pytest.fixture(scope="session")
def two_tissue_subject(two_tissue_cube_mesh):
    from cunibs import Subject

    return Subject(two_tissue_cube_mesh, fiducials=CUBE_FIDUCIALS)


@pytest.fixture(scope="session")
def patch_subject(patch_mesh):
    from cunibs import Subject

    return Subject(patch_mesh)


@pytest.fixture
def fresh_subject():
    """Factory for throwaway subjects, for tests that free or mutate solver state."""
    from cunibs import Subject

    made = []

    def make(mesh) -> Subject:
        subj = Subject(mesh)
        made.append(subj)
        return subj

    yield make
    for subj in made:
        subj.free()


@pytest.fixture(scope="session")
def reference_mesh_path() -> Path:
    path = Path(os.environ["CUNIBS_HEADS"]) / "subjects" / f"{REFERENCE_SUBJECT}.h5"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist; is CUNIBS_HEADS the extracted dataset?"
        )
    return path
