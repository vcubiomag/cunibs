"""Contact geometry: contact maps, seated poses, casing contacts and the push that clears them.

Geometry is checked on a sphere scalp against brute-force NumPy references.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

R_MM = 90.0
CLEARANCE_MM = 4.0
# The flag contact_pose reports for a pose with no scalp under its origin.
OFF_SCALP = 8


def _tri_dists(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """The distance from each point ``(N, 3)`` to each triangle ``(T, 3, 3)``: ``(N, T)``."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    q = p[:, None, :]

    def seg(x, y):
        e = y - x
        t = np.clip(((q - x) * e).sum(-1) / (e * e).sum(-1), 0.0, 1.0)
        return np.linalg.norm(q - (x + t[..., None] * e), axis=-1)

    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = (n * n).sum(-1)
    ap = q - a
    v = ((ac * ac).sum(-1) * (ab * ap).sum(-1) - (ab * ac).sum(-1) * (ac * ap).sum(-1)) / nn
    w = ((ab * ab).sum(-1) * (ac * ap).sum(-1) - (ab * ac).sum(-1) * (ab * ap).sum(-1)) / nn
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    face = np.where(inside, np.abs((ap * n).sum(-1)) / np.sqrt(nn), np.inf)
    return np.minimum(face, np.minimum(seg(a, b), np.minimum(seg(b, c), seg(c, a))))


def _point_tri_dist(p: np.ndarray, tri: np.ndarray, reach: float = 10.0) -> np.ndarray:
    """Least distance from each point ``(N, 3)`` to the triangles ``(T, 3, 3)`` within ``reach``
    of the points' bounding box (farther ones cannot be the nearest for a distance under it)."""
    lo, hi = p.min(0) - reach, p.max(0) + reach
    tri = tri[((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1)]
    return np.concatenate([_tri_dists(p[s : s + 64], tri).min(1) for s in range(0, len(p), 64)])


@pytest.mark.gpu
def test_press_frames_average_the_scalp_disc_and_ignore_their_batch(cp, sphere):
    """A press axis is the area-weighted normal of the scalp triangles whose closest point lies
    within the disc about the site's scalp point, whatever else is in the call."""
    from cunibs.placement.contact import NORMAL_RADIUS_MM, press_frames

    rng = np.random.default_rng(0)
    out = rng.standard_normal((5, 3))
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    points = out * (R_MM + rng.uniform(-3.0, 8.0, (5, 1)))
    frames = press_frames(sphere, points)

    tri = cp.asnumpy(sphere.skin_verts)
    weighted = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for point, frame in zip(points, frames, strict=True):
        from_point = _tri_dists(point[None], tri)[0]
        assert np.linalg.norm(point - frame.origin) == pytest.approx(from_point.min(), abs=1e-9)
        from_origin = _tri_dists(frame.origin[None], tri)[0]
        assert from_origin.min() < 1e-9
        # Every triangle of a 20 mm disc on this sphere faces the way the one under the site does.
        n0 = weighted[from_origin <= NORMAL_RADIUS_MM].sum(axis=0)
        np.testing.assert_allclose(frame.n0, n0 / np.linalg.norm(n0), atol=1e-12)
        assert abs(frame.n0 @ frame.t1) < 1e-12

    alone = press_frames(sphere, points[2])[0]
    for name in ("origin", "n0", "t1", "t2"):
        np.testing.assert_array_equal(getattr(alone, name), getattr(frames[2], name))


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
def test_a_flat_coil_on_a_flat_scalp_is_pushed_clear(cp, sphere, monkeypatch):
    """A flat casing resting on a flat scalp has thousands of triangles at the clearance at once,
    more than the device's push holds, so the host solves that pose."""
    from cunibs import Coil
    from cunibs.placement import contact

    lattice = np.arange(-200.0, 200.0, 5.0)
    x, y = (g.ravel() for g in np.meshgrid(lattice, lattice, indexing="ij"))
    corner = np.stack([x, y, np.zeros_like(x)], axis=1)
    dx, dy = np.array([5.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0])
    tri = np.concatenate(
        [
            np.stack([corner, corner + dx, corner + dx + dy], axis=1),
            np.stack([corner, corner + dx + dy, corner + dy], axis=1),
        ]
    )
    scalp = type(sphere)(tri, cp)
    casing = contact.casing_triangles(Coil.load("MagStim_D70"))

    solved = []
    host_solve = contact._min_push
    monkeypatch.setattr(
        contact, "_min_push", lambda n, need: solved.append(len(need)) or host_solve(n, need)
    )
    # The coil's z axis points down at the scalp, its lowest face 10 um short of the clearance.
    frame = np.diag([1.0, -1.0, -1.0, 1.0])
    frame[2, 3] = float(casing[:, :, 2].max()) + CLEARANCE_MM - 0.01
    out, clear = contact.certify_frames(scalp, casing, CLEARANCE_MM, cp.asarray(frame[None]))

    assert solved and solved[0] > 512
    assert clear[0] >= CLEARANCE_MM - contact.CERTIFY_TOL_MM
    moved = cp.asnumpy(out[0, :3, 3]) - frame[:3, 3]
    np.testing.assert_allclose(
        moved, [0.0, 0.0, 0.01 + 0.5 * contact.CERTIFY_TOL_MM], atol=1e-5
    )


@pytest.mark.gpu
def test_contact_map_is_exact_at_its_nodes(cp, sphere):
    """Each node's height is the highest point of its vertical line within the clearance of a
    scalp triangle, checked against the closed form of the thickened sphere and a brute force."""
    from cunibs import Coil
    from cunibs.placement.contact import PressFrame, build_contact_map, contact_clusters

    frame = PressFrame(
        origin=np.array([0.0, 0.0, R_MM]),
        t1=np.array([1.0, 0.0, 0.0]),
        t2=np.array([0.0, 1.0, 0.0]),
        n0=np.array([0.0, 0.0, 1.0]),
    )
    clusters = contact_clusters(Coil.load("MagStim_D70"))
    cmap = build_contact_map(sphere, frame, CLEARANCE_MM, 40.0, 20.0, clusters)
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
def test_a_pose_rests_only_where_scalp_lies_under_its_origin(cp, sphere):
    """A pose centred past the scalp's outline, or over a hole in the scalp wider than the
    normals' lattice spans, is flagged and not seated. Over a narrower hole it rests on the rim."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        PressFrame,
        build_contact_map,
        contact_clusters,
        contact_frames,
    )

    frame = PressFrame(
        origin=np.array([0.0, 0.0, R_MM]),
        t1=np.array([1.0, 0.0, 0.0]),
        t2=np.array([0.0, 1.0, 0.0]),
        n0=np.array([0.0, 0.0, 1.0]),
    )
    clusters = contact_clusters(Coil.load("MagStim_D70"))
    tri = cp.asnumpy(sphere.skin_verts)
    hole = np.array([30.0, 0.0, math.sqrt(R_MM**2 - 30.0**2)])
    # On the axis, near the outline, over the hole, and past the outline at 94 mm.
    params = np.zeros((4, 5))
    params[:, 0] = [0.0, 80.0, 30.7, 105.0]
    params[2, 1] = 0.9
    params[:, 2] = 0.3
    cases = {
        0.0: [0, 0, 0, OFF_SCALP],
        6.5: [0, 0, 0, OFF_SCALP],
        12.0: [0, 0, OFF_SCALP, OFF_SCALP],
    }
    for radius, want in cases.items():
        keep = np.linalg.norm(tri.mean(axis=1) - hole, axis=1) > radius
        scalp = type(sphere)(tri[keep], cp)
        cmap = build_contact_map(
            scalp, frame, CLEARANCE_MM, 110.0 + clusters.margin_mm, 115.0, clusters
        )
        frames, seat, flags = (
            cp.asnumpy(a) for a in contact_frames(cmap, clusters, cp.asarray(params))
        )
        assert flags.tolist() == want
        rests = np.array(want) == 0
        assert np.isfinite(seat[rests]).all() and np.isfinite(frames[rests]).all()
        assert np.isnan(seat[~rests]).all() and np.isnan(frames[~rests]).all()
        if radius == 6.5:
            nn = cmap.normal_shape[0]
            x0, _, step = cmap.normal_geom
            bare = ~cp.asnumpy(cmap.normals).reshape(nn, nn, 3).any(axis=2)
            at = x0 + step * np.argwhere(bare)
            assert (np.linalg.norm(at - hole[:2], axis=1) < 3.0).any()
            # The pose over the hole takes its normal from the scalp around it.
            inward = -frames[2, :3, 3] / np.linalg.norm(frames[2, :3, 3])
            assert frames[2, :3, 2] @ inward > math.cos(math.radians(3.0))


@pytest.mark.gpu
def test_seated_poses_rest_at_the_clearance(cp, sphere):
    """A seated pose's casing points clear the scalp by the clearance and one of them touches it,
    to within the map's interpolation; the certificate then makes the casing triangles clear."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        build_contact_map,
        casing_triangles,
        certify_frames,
        contact_clusters,
        contact_frames,
        press_frames,
    )

    coil = Coil.load("MagStim_D70")
    clusters = contact_clusters(coil)
    frame = press_frames(sphere, np.array([0.0, 0.0, R_MM]))[0]
    cmap = build_contact_map(
        sphere,
        frame,
        CLEARANCE_MM,
        25.0 + clusters.margin_mm,
        30.0,
        clusters,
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
    certified, clearance = certify_frames(sphere, casing_triangles(coil), CLEARANCE_MM, frames)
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


def _map_heights(cp, cmap, xy):
    """Bilinear contact-map heights at map-frame points ``(N, 2)``."""
    x0, y0, step = cmap.geom
    h = cmap.height.reshape(cmap.shape)
    f = (xy - cp.asarray([x0, y0])) / step
    i = cp.clip(cp.floor(f).astype(cp.int64), 0, cp.asarray(cmap.shape) - 2)
    t = f - i
    a = h[i[:, 0], i[:, 1]] + t[:, 1] * (h[i[:, 0], i[:, 1] + 1] - h[i[:, 0], i[:, 1]])
    b = h[i[:, 0] + 1, i[:, 1]] + t[:, 1] * (
        h[i[:, 0] + 1, i[:, 1] + 1] - h[i[:, 0] + 1, i[:, 1]]
    )
    return a + t[:, 0] * (b - a)


@pytest.mark.gpu
def test_seats_match_the_highest_contact_point(cp, sphere):
    """The seat is the maximum over every contact point, whatever clusters the bounds skip."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        build_contact_map,
        contact_clusters,
        contact_frames,
        press_frames,
    )

    for name in ("MagStim_D70", "MagStim_DCC"):
        clusters = contact_clusters(Coil.load(name))
        frame = press_frames(sphere, np.array([0.0, 0.0, R_MM]))[0]
        cmap = build_contact_map(
            sphere, frame, CLEARANCE_MM, 25.0 + clusters.margin_mm, 30.0, clusters
        )
        rng = np.random.default_rng(2)
        n = 24
        params = np.column_stack(
            [
                rng.uniform(-20, 20, (n, 2)),
                rng.uniform(0, 2 * np.pi, n),
                rng.uniform(-0.3, 0.3, (n, 2)),
            ]
        )
        frames, seat, flags = contact_frames(cmap, clusters, cp.asarray(params))
        assert int(flags.max()) == 0
        basis = cp.asarray(np.stack([frame.t1, frame.t2, frame.n0], axis=1))
        pts = clusters.points[:, :3].astype(cp.float64)
        for k in range(n):
            w = pts @ (basis.T @ frames[k, :3, :3]).T
            h = _map_heights(cp, cmap, w[:, :2] + cp.asarray(params[k, :2])) - w[:, 2]
            assert abs(float(cp.nanmax(h)) - float(seat[k])) < 1e-3
