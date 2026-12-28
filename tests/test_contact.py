"""Contact geometry: contact maps, seated poses, casing distances and the push that clears them.

Geometry is checked on a sphere scalp against brute-force NumPy references.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

R_MM = 90.0
CLEARANCE_MM = 4.0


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
        assert np.linalg.norm(point - frame.origin) == pytest.approx(from_point.min(), abs=5e-5)
        from_origin = _tri_dists(frame.origin[None], tri)[0]
        assert from_origin.min() < 5e-5
        # Every triangle of a 20 mm disc on this sphere faces the way the one under the site does.
        n0 = weighted[from_origin <= NORMAL_RADIUS_MM].sum(axis=0)
        np.testing.assert_allclose(frame.n0, n0 / np.linalg.norm(n0), atol=1e-6)
        assert abs(frame.n0 @ frame.t1) < 1e-12

    alone = press_frames(sphere, points[2])[0]
    for name in ("origin", "n0", "t1", "t2"):
        np.testing.assert_array_equal(getattr(alone, name), getattr(frames[2], name))


def _shortest_push(n: np.ndarray, need: np.ndarray) -> np.ndarray:
    """The shortest translation with ``n @ t >= need``: at the optimum some of the rows hold with
    equality and pull it no way they should not, so trying every set of up to three finds it."""
    tight = [list(rows) for k in range(4) for rows in itertools.combinations(range(len(n)), k)]
    tried = [np.linalg.pinv(n[rows]) @ need[rows] for rows in tight]
    return min((t for t in tried if (n @ t >= need - 1e-9).all()), key=np.linalg.norm)


@pytest.mark.gpu
def test_a_pose_is_moved_clear_by_the_shortest_translation(cp, sphere):
    """A point coil among facets that face it from half a space of directions, at about the
    clearance, is moved the least distance that puts every one of them the clearance away."""
    from cunibs import Coil
    from cunibs.placement.contact import CERTIFY_TOL_MM, certify_frames

    coil = Coil(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))
    rng = np.random.default_rng(3)
    pushed = 0
    for _ in range(40):
        n = rng.normal(size=(rng.integers(1, 7), 3))
        n[:, 2] = np.abs(n[:, 2]) + 0.4
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        distance = CLEARANCE_MM + rng.uniform(-0.02, 0.06, len(n))
        # Each facet is square to its direction, with the coil over its middle.
        across = np.cross(n, np.eye(3)[np.argmin(np.abs(n), axis=1)])
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        up = np.cross(n, across)
        corner = 0.4 * np.array([[1.0, 0.0], [-0.5, 0.75], [-0.5, -0.75]])
        tri = (
            -distance[:, None, None] * n[:, None]
            + corner[None, :, :1] * across[:, None]
            + corner[None, :, 1:] * up[:, None]
        )
        frames, clear = certify_frames(
            type(sphere)(tri, cp), coil, CLEARANCE_MM, np.eye(4)[None]
        )
        assert clear[0] >= CLEARANCE_MM - CERTIFY_TOL_MM
        want = np.zeros(3)
        if distance.min() < CLEARANCE_MM - CERTIFY_TOL_MM:
            pushed += 1
            want = _shortest_push(n, CLEARANCE_MM + 0.5 * CERTIFY_TOL_MM - distance)
        # The casing of a coil without one is a triangle of a micrometre at each dipole.
        np.testing.assert_allclose(frames[0, :3, 3], want, atol=3e-3)
    assert pushed > 20


@pytest.mark.gpu
def test_a_flat_coil_on_a_flat_scalp_is_pushed_clear(cube_subject):
    """A flat casing on a flat scalp has thousands of pairs of triangles at the clearance."""
    from cunibs import Coil
    from cunibs.placement.contact import CERTIFY_TOL_MM, certify_frames

    # The coil's z axis points down at the cube's top face, its lowest face 10 um short of the
    # clearance.
    coil = Coil.load("MagStim_D70")
    assert coil.casing_m is not None
    frame = np.diag([1.0, -1.0, -1.0, 1.0])
    lowest = float(coil.casing_m[:, :, 2].max()) * 1e3
    frame[:3, 3] = [50.0, 50.0, 100.0 + lowest + CLEARANCE_MM - 0.01]
    out, clear = certify_frames(cube_subject.context, coil, CLEARANCE_MM, frame[None])
    assert clear[0] >= CLEARANCE_MM - CERTIFY_TOL_MM
    np.testing.assert_allclose(
        out[0, :3, 3] - frame[:3, 3], [0.0, 0.0, 0.01 + 0.5 * CERTIFY_TOL_MM], atol=1e-4
    )


def _pole_frame():
    """The map frame that presses down on the sphere's pole."""
    from cunibs.placement.contact import PressFrame

    return PressFrame(
        origin=np.array([0.0, 0.0, R_MM]),
        t1=np.array([1.0, 0.0, 0.0]),
        t2=np.array([0.0, 1.0, 0.0]),
        n0=np.array([0.0, 0.0, 1.0]),
    )


@pytest.mark.gpu
@pytest.mark.parametrize("fine", [False, True])
def test_contact_map_is_exact_at_its_nodes(cp, sphere, fine):
    """Each node's height is the highest point of its vertical line within the clearance of a
    scalp triangle, checked against the closed form of the thickened sphere and a brute force."""
    from cunibs.placement.contact import FINE_MAP_STEP_MM, MAP_STEP_MM, build_contact_map

    step = FINE_MAP_STEP_MM if fine else MAP_STEP_MM
    cmap = build_contact_map(sphere, _pole_frame(), CLEARANCE_MM, 40.0, fine=fine)
    n = cmap.shape[0]
    h = cp.asnumpy(cmap.height)
    tri = cp.asnumpy(sphere.skin_verts)
    rng = np.random.default_rng(0)
    for i, j in rng.integers(0, n, size=(40, 2)):
        x, y = step * (np.array([i, j]) - 0.5 * (n - 1))
        # A polyhedral sphere lies inside the true one by at most its chord sag.
        exact = math.sqrt((R_MM + CLEARANCE_MM) ** 2 - x * x - y * y) - R_MM
        assert exact - 0.05 <= h[j, i] <= exact + 1e-4
        # The brute force: the highest z whose point is within the clearance of the mesh.
        z = h[j, i] + np.linspace(-0.01, 0.01, 201)
        d = _point_tri_dist(
            np.stack([np.full_like(z, x), np.full_like(z, y), z + R_MM], 1), tri
        )
        assert abs(z[d <= CLEARANCE_MM + 1e-6].max() - h[j, i]) <= 2e-4


@pytest.mark.gpu
def test_a_pose_rests_only_where_scalp_lies_under_it(cp, sphere):
    """A pose centred past the scalp's outline, or over a hole that takes up most of the disc its
    normal is from, cannot rest. Over one the size of an ear canal's opening it rests as if the
    scalp went on across it."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        build_contact_map,
        coil_reach_mm,
        contact_frames,
        contact_seats,
    )

    coil = Coil.load("MagStim_D70")
    tri = cp.asnumpy(sphere.skin_verts)
    # The outward normal of the scalp raised by the clearance, 30 mm from the axis.
    out = np.array([30.0, 0.0, math.sqrt((R_MM + CLEARANCE_MM) ** 2 - 30.0**2)])
    out /= np.linalg.norm(out)
    # On the axis, near the outline, over the hole, and past the outline at 94 mm.
    params = np.zeros((4, 5))
    params[:, 0] = [0.0, 80.0, 30.0, 105.0]
    params[:, 2] = 0.3
    for radius, over_hole in ((0.0, True), (4.0, True), (18.0, False)):
        keep = np.linalg.norm(tri.mean(axis=1) - R_MM * out, axis=1) > radius
        cmap = build_contact_map(
            type(sphere)(tri[keep], cp),
            _pole_frame(),
            CLEARANCE_MM,
            110.0 + coil_reach_mm(coil),
        )
        rests = np.array([True, True, over_hole, False])
        frames, seats = contact_frames(cmap, coil, params), contact_seats(cmap, coil, params)
        np.testing.assert_array_equal(np.isfinite(seats), rests)
        assert np.isfinite(frames[rests]).all() and np.isnan(frames[~rests, :3]).all()
        if over_hole:
            assert -frames[2, :3, 2] @ out > math.cos(math.radians(0.5))


def _tilted_poses(n: int, rng, tilt: float) -> np.ndarray:
    """Pose parameters over a 20 mm square about the axis, at any handle angle."""
    return np.column_stack(
        [
            rng.uniform(-20.0, 20.0, (n, 2)),
            rng.uniform(0.0, 2.0 * np.pi, n),
            rng.uniform(-tilt, tilt, (n, 2)),
        ]
    )


@pytest.mark.gpu
@pytest.mark.parametrize("coil_name", ["MagStim_D70", "MagStim_DCC"])
def test_a_seat_is_the_highest_any_contact_point_asks_for(cp, sphere, coil_name):
    """A pose's seat is the greatest of map height less axial offset over the coil's contact
    points, for the affine it reports, whatever it is evaluated with."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        MAP_STEP_MM,
        build_contact_map,
        coil_reach_mm,
        contact_frames,
        contact_seats,
        press_frames,
    )

    coil = Coil.load(coil_name)
    frame = press_frames(sphere, np.array([0.0, 0.0, R_MM]))[0]
    cmap = build_contact_map(sphere, frame, CLEARANCE_MM, 30.0 + coil_reach_mm(coil))
    n = cmap.shape[0]
    h = cp.asnumpy(cmap.height)[:, :n].astype(np.float64)
    params = _tilted_poses(24, np.random.default_rng(2), 0.3)
    frames, seats = contact_frames(cmap, coil, params), contact_seats(cmap, coil, params)
    basis = np.stack([frame.t1, frame.t2, frame.n0], axis=1)
    for param, matrix, seat in zip(params, frames, seats, strict=True):
        np.testing.assert_allclose(
            (matrix[:3, 3] - frame.origin) @ basis, [*param[:2], seat], atol=1e-4
        )
        placed = coil.contact_m * 1e3 @ (basis.T @ matrix[:3, :3]).T
        at = (placed[:, :2] + param[:2]) / MAP_STEP_MM + 0.5 * (n - 1)
        i, j = np.floor(at).astype(int).T
        s, t = (at - np.floor(at)).T
        height = (1 - t) * ((1 - s) * h[j, i] + s * h[j, i + 1]) + t * (
            (1 - s) * h[j + 1, i] + s * h[j + 1, i + 1]
        )
        # A texture weighs its nodes in steps of 1/256.
        assert (height - placed[:, 2]).max() == pytest.approx(float(seat), abs=0.01)
    np.testing.assert_array_equal(contact_seats(cmap, coil, params[5]), seats[5:6])


@pytest.mark.gpu
def test_seated_poses_rest_at_the_clearance(cp, sphere):
    """A seated pose's contact points clear the scalp by the clearance and one of them touches it,
    to within the map's interpolation; the certificate then makes the casing's triangles clear."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        CERTIFY_TOL_MM,
        build_contact_map,
        casing_distances,
        certify_frames,
        coil_reach_mm,
        contact_frames,
        press_frames,
    )

    coil = Coil.load("MagStim_D70")
    frame = press_frames(sphere, np.array([0.0, 0.0, R_MM]))[0]
    cmap = build_contact_map(sphere, frame, CLEARANCE_MM, 30.0 + coil_reach_mm(coil))
    frames = contact_frames(cmap, coil, _tilted_poses(12, np.random.default_rng(1), 0.2))
    tri = cp.asnumpy(sphere.skin_verts)
    for f in frames:
        placed = coil.contact_m * 1e3 @ f[:3, :3].T + f[:3, 3]
        near = placed[np.linalg.norm(placed, axis=1) < R_MM + CLEARANCE_MM + 3.0]
        assert near.size, "a seated coil touches the scalp"
        assert _point_tri_dist(near, tri).min() == pytest.approx(CLEARANCE_MM, abs=0.02)
    certified, clearance = certify_frames(sphere, coil, CLEARANCE_MM, frames)
    assert (clearance >= CLEARANCE_MM - CERTIFY_TOL_MM).all()
    np.testing.assert_allclose(
        clearance, casing_distances(sphere, coil, certified, 10.0), atol=1e-6
    )
    assert (np.linalg.norm(certified[:, :3, 3] - frames[:, :3, 3], axis=1) <= 0.1).all()


@pytest.mark.gpu
def test_a_fine_map_seats_a_pose_closer_to_where_it_clears(sphere):
    """The certificate moves poses seated on a targeted search's map at most half as far as those
    seated on a rest's. A search that ranks poses by seats too low loses what the move costs."""
    from cunibs import Coil
    from cunibs.placement.contact import (
        build_contact_map,
        certify_frames,
        coil_reach_mm,
        contact_frames,
        press_frames,
    )

    coil = Coil.load("MagStim_DCC")
    frame = press_frames(sphere, np.array([0.0, 0.0, R_MM]))[0]
    params = _tilted_poses(200, np.random.default_rng(1), 0.2)
    moved = []
    for fine in (False, True):
        cmap = build_contact_map(
            sphere, frame, CLEARANCE_MM, 30.0 + coil_reach_mm(coil), fine=fine
        )
        frames = contact_frames(cmap, coil, params)
        certified, _ = certify_frames(sphere, coil, CLEARANCE_MM, frames)
        moved.append(np.linalg.norm(certified[:, :3, 3] - frames[:, :3, 3], axis=1).max())
    assert moved[1] <= 0.5 * moved[0]


def _one_triangle_coil(tri_mm: np.ndarray):
    from cunibs import Coil

    return Coil(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), casing_m=tri_mm[None] * 1e-3)


@pytest.mark.gpu
def test_casing_distances_match_brute_force(cp, sphere):
    """One triangle's distance to the scalp, in several poses at once, against its points'."""
    from cunibs.placement.contact import casing_distances

    rng = np.random.default_rng(2)
    tri = cp.asnumpy(sphere.skin_verts)
    near = tri[np.linalg.norm(tri.mean(1) - [0, 0, R_MM], axis=1) < 20.0]
    u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    u, v = u[u + v <= 1, None], v[u + v <= 1, None]
    for _ in range(6):
        casing = rng.uniform(-5, 5, size=(3, 3))
        casing[:, 2] = rng.uniform(-2, 1, size=3)
        frames = np.repeat(np.eye(4)[None], 3, axis=0)
        frames[:, 2, 3] = R_MM + np.array([4.0, 5.0, 7.5])
        got = casing_distances(sphere, _one_triangle_coil(casing), frames, 12.0)
        for frame, distance in zip(frames, got, strict=True):
            a, b, c = casing + frame[:3, 3]
            brute = _point_tri_dist(a + u * (b - a) + v * (c - a), near).min()
            assert brute - 0.05 <= distance <= brute + 1e-4


@pytest.mark.gpu
def test_casing_distances_report_crossing_and_far_casings(sphere):
    """A casing through the scalp is at distance zero, and one past the reach, or past every cell
    of the scalp's grid, at infinity."""
    from cunibs.placement.contact import casing_distances

    across = np.array([[-3.0, -3.0, -2.0], [3.0, -3.0, -2.0], [0.0, 3.0, 2.0]])
    frames = np.repeat(np.eye(4)[None], 3, axis=0)
    frames[:, 2, 3] = [R_MM, R_MM + 12.0, 500.0]
    got = casing_distances(sphere, _one_triangle_coil(across), frames, 8.0)
    np.testing.assert_array_equal(got, [0.0, np.inf, np.inf])
