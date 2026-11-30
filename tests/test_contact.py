"""Contact geometry: contact maps, seated poses, casing contacts and the push that clears them.

Geometry is checked on a sphere scalp against brute-force NumPy references.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

R_MM = 90.0
CLEARANCE_MM = 4.0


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
        self.skin_verts = cp.asarray(tri)
        self.skin_tri_normals = cp.asarray(n / np.linalg.norm(n, axis=1, keepdims=True))


@pytest.fixture(scope="module")
def sphere(cp):
    return _Scalp(_icosphere(R_MM, 6), cp)


def _point_tri_dist(p: np.ndarray, tri: np.ndarray, reach: float = 10.0) -> np.ndarray:
    """Least distance from each point ``(N, 3)`` to the triangles ``(T, 3, 3)`` within ``reach``
    of the points' bounding box (farther ones cannot be the nearest for a distance under it)."""
    lo, hi = p.min(0) - reach, p.max(0) + reach
    tri = tri[((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1)]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    out = np.full(len(p), np.inf)

    def seg(q, x, y):
        e = y - x
        t = np.clip(((q - x) * e).sum(-1) / (e * e).sum(-1), 0.0, 1.0)
        return np.linalg.norm(q - (x + t[..., None] * e), axis=-1)

    for s in range(0, len(p), 64):
        q = p[s : s + 64, None, :]

        ab, ac = b - a, c - a
        n = np.cross(ab, ac)
        nn = (n * n).sum(-1)
        ap = q - a
        v = ((ac * ac).sum(-1) * (ab * ap).sum(-1) - (ab * ac).sum(-1) * (ac * ap).sum(-1)) / nn
        w = ((ab * ab).sum(-1) * (ac * ap).sum(-1) - (ab * ac).sum(-1) * (ab * ap).sum(-1)) / nn
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        face = np.where(inside, np.abs((ap * n).sum(-1)) / np.sqrt(nn), np.inf)
        d = np.minimum(face, np.minimum(seg(q, a, b), np.minimum(seg(q, b, c), seg(q, c, a))))
        out[s : s + 64] = d.min(1)
    return out


def test_min_push_is_the_shortest_clearing_translation():
    from cunibs.placement.contact import _min_push

    rng = np.random.default_rng(3)
    for _ in range(50):
        n = rng.normal(size=(rng.integers(1, 7), 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        # Feasible by construction: every normal has a positive component along z.
        n[:, 2] = np.abs(n[:, 2]) + 0.2
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        need = rng.uniform(-0.02, 0.05, len(n))
        t = _min_push(n, need)
        assert (n @ t >= need - 1e-9).all()
        # No shorter feasible translation among many random ones.
        trial = rng.normal(size=(20000, 3)) * float(np.linalg.norm(t))
        ok = (trial @ n.T >= need - 1e-12).all(1)
        if ok.any():
            assert np.linalg.norm(trial[ok], axis=1).min() >= np.linalg.norm(t) - 1e-9


@pytest.mark.gpu
def test_device_push_matches_the_host_solve(cp):
    from cunibs.placement.contact import _min_push
    from cunibs.solver import casing_push

    rng = np.random.default_rng(5)
    d, reach, tol = 4.0, 0.05, 1e-3
    n_frames, n_tri = 40, 300
    con = np.full((n_frames, n_tri, 4), np.inf, dtype=np.float32)
    for f in range(n_frames):
        k = rng.integers(1, 80)
        rows = rng.choice(n_tri, k, replace=False)
        n = rng.normal(size=(k, 3))
        n[:, 2] = np.abs(n[:, 2]) + 0.3
        # Some rows share a direction to the hundredth, as neighbouring casing triangles do.
        dup = rng.random(k) < 0.3
        n[dup] = n[0]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        con[f, rows, 0] = rng.uniform(d - 0.03, d + 0.2, k)
        con[f, rows, 1:] = n
    frames = cp.tile(cp.eye(4), (n_frames, 1, 1))
    status = cp.empty(n_frames, dtype=cp.int32)
    moved = cp.empty(n_frames, dtype=cp.float64)
    clear = cp.empty(n_frames, dtype=cp.float32)
    active = cp.empty(n_tri, dtype=cp.uint8)
    casing_push(cp.asarray(con), frames, d, reach, tol, status, moved, clear, active, 0)
    st, out = cp.asnumpy(status), cp.asnumpy(frames)
    for f in range(n_frames):
        dist = con[f, :, 0]
        assert clear[f] == dist.min()
        if not dist.min() < np.float32(d - tol):
            assert st[f] == 0 and np.array_equal(out[f, :3, 3], np.zeros(3))
            continue
        near = con[f][dist < d + reach].astype(np.float64)
        want = _min_push(near[:, 1:], d + 0.5 * tol - near[:, 0])
        assert st[f] == 1
        np.testing.assert_allclose(out[f, :3, 3], want, rtol=1e-9, atol=1e-12)
    mv = cp.asnumpy(moved).max()
    expect = (con[:, :, 0] < np.float32(d + reach + mv)).any(axis=0)
    assert np.array_equal(cp.asnumpy(active).astype(bool), expect)


@pytest.mark.gpu
def test_contact_map_is_exact_at_its_nodes(cp, sphere):
    """Each node's height is the highest point of its vertical line within the clearance of a
    scalp triangle, checked against the closed form of the thickened sphere and a brute force."""
    from cunibs.placement.contact import PressFrame, build_contact_map

    frame = PressFrame(
        origin=np.array([0.0, 0.0, R_MM]),
        t1=np.array([1.0, 0.0, 0.0]),
        t2=np.array([0.0, 1.0, 0.0]),
        n0=np.array([0.0, 0.0, 1.0]),
    )
    cmap = build_contact_map(sphere, frame, CLEARANCE_MM, 40.0, 20.0, 12.0)
    nx, ny = cmap.shape
    h = cp.asnumpy(cmap.height).reshape(nx, ny)
    x0, y0, step = cmap.geom
    rng = np.random.default_rng(0)
    for i, j in rng.integers(0, nx, size=(40, 2)):
        x, y = x0 + i * step, y0 + j * step
        # A polyhedral sphere lies inside the true one by at most its chord sag.
        exact = math.sqrt((R_MM + CLEARANCE_MM) ** 2 - x * x - y * y) - R_MM
        assert exact - 0.05 <= h[i, j] <= exact + 1e-4
        # The brute force: the highest z whose point is within the clearance of the mesh.
        tri = cp.asnumpy(sphere.skin_verts)
        lo, hi = h[i, j] - 0.01, h[i, j] + 0.01
        z = np.linspace(lo, hi, 201) + R_MM
        d = _point_tri_dist(np.stack([np.full_like(z, x), np.full_like(z, y), z], 1), tri)
        top = z[d <= CLEARANCE_MM + 1e-6].max() - R_MM
        assert abs(top - h[i, j]) <= 1e-4 + (hi - lo) / 200


@pytest.mark.gpu
def test_seated_poses_rest_at_the_clearance(cp, sphere):
    """A seated pose's casing points clear the scalp by the clearance and one of them touches it,
    to within the map's interpolation; the certificate then makes the casing triangles clear."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        build_contact_map,
        certificate_casing,
        certify_frames,
        contact_clusters,
        contact_frames,
        press_frame,
    )

    coil = Coil.load("MagStim_D70")
    clusters = contact_clusters(coil.contact_m)
    frame = press_frame(sphere, np.array([0.0, 0.0, R_MM]))
    cmap = build_contact_map(
        sphere,
        frame,
        CLEARANCE_MM,
        25.0 + clusters.reach_mm + clusters.super_radius_mm + 2.0,
        30.0,
        2.0 * clusters.super_radius_mm,
    )
    rng = np.random.default_rng(1)
    params = np.stack(
        [
            rng.uniform(-20, 20, 12),
            rng.uniform(-20, 20, 12),
            rng.uniform(0, 2 * np.pi, 12),
            rng.uniform(-0.2, 0.2, 12),
            rng.uniform(-0.2, 0.2, 12),
        ],
        1,
    )
    frames, _, flags = contact_frames(cmap, clusters, cp.asarray(params))
    assert int(cp.count_nonzero(flags)) == 0
    tri = cp.asnumpy(sphere.skin_verts)
    pts = coil.contact_m * 1e3
    for f in cp.asnumpy(frames):
        placed = pts @ f[:3, :3].T + f[:3, 3]
        near = placed[np.linalg.norm(placed, axis=1) < R_MM + CLEARANCE_MM + 3.0]
        assert near.size, "a seated coil touches the scalp"
        d = _point_tri_dist(near, tri).min()
        assert CLEARANCE_MM - 0.02 <= d <= CLEARANCE_MM + 0.02
    certified, clearance = certify_frames(
        sphere, certificate_casing(coil.casing_m), cmap, frames
    )
    assert (clearance >= CLEARANCE_MM - 1e-3).all()
    moved = cp.asnumpy(cp.linalg.norm(certified[:, :3, 3] - frames[:, :3, 3], axis=1))
    assert (moved <= 0.1).all()


@pytest.mark.gpu
def test_casing_contacts_match_brute_force(cp, sphere):
    from cunibs.placement.contact import casing_contacts

    rng = np.random.default_rng(2)
    # A small casing: a few triangles 3-6 mm above the sphere's top.
    casing = rng.uniform(-5, 5, size=(6, 3, 3))
    casing[..., 2] = rng.uniform(-2, 1, size=(6, 3))
    frame = np.eye(4)
    frame[2, 3] = R_MM + 5.0
    out = cp.asnumpy(
        casing_contacts(
            sphere, cp.asarray(casing, dtype=cp.float32), cp.asarray(frame[None]), 8.0
        )
    )[0]
    tri = cp.asnumpy(sphere.skin_verts)
    near = tri[np.linalg.norm(tri.mean(1) - [0, 0, R_MM], axis=1) < 20.0]
    for k, t in enumerate(casing):
        world = t + frame[:3, 3]
        # Sample the casing triangle densely; the brute force is its sampled distance.
        u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
        keep = u + v <= 1
        pts = (
            world[0]
            + u[keep, None] * (world[1] - world[0])
            + v[keep, None] * (world[2] - world[0])
        )
        brute = _point_tri_dist(pts, near).min()
        assert out[k, 0] <= brute + 1e-4
        assert out[k, 0] >= brute - 0.05
        assert abs(np.linalg.norm(out[k, 1:]) - 1.0) < 1e-5


@pytest.mark.gpu
def test_casing_contacts_report_crossing_and_far_triangles(cp, sphere):
    """A casing triangle through the scalp is at distance zero, pushed outward; one beyond the
    scalp's bins entirely is out of reach rather than a fault."""
    from cunibs.placement.contact import casing_contacts

    casing = np.array(
        [
            # Through the sphere's top, straddling its surface.
            [[-3.0, -3.0, -2.0], [3.0, -3.0, -2.0], [0.0, 3.0, 2.0]],
            # Far above every scalp bin.
            [[0.0, 0.0, 500.0], [1.0, 0.0, 500.0], [0.0, 1.0, 500.0]],
        ]
    )
    frame = np.eye(4)
    frame[2, 3] = R_MM
    out = cp.asnumpy(
        casing_contacts(
            sphere, cp.asarray(casing, dtype=cp.float32), cp.asarray(frame[None]), 8.0
        )
    )[0]
    assert out[0, 0] == 0.0
    assert out[0, 3] > 0.9
    assert np.isinf(out[1, 0])
