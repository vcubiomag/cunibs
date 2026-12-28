"""Targeted placement: the reciprocity tree code and the search.

The tree code is checked on random sources against direct summation, the search end to end on the
reference head.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

CLEARANCE_MM = 4.0
WINDOW_MM = 25.0
CAP_RAD = math.radians(20.0)
DEPTH_MM = 22.0


def _reciprocity(ctx, weights, cp):
    """The reciprocity field of nodal weights ``(D, n_nodes, 3)``, its first records filled as the
    adjoint's are: each node's position, then its weights."""
    from cunibs.adm import ReciprocityField, ResolvedTarget
    from cunibs.adm.tree import source_tree
    from cunibs.solver import tree_equivalents, tree_record_floats

    tree = source_tree(ctx)
    d, n = weights.shape[:2]
    records = cp.zeros((tree.n_records, tree_record_floats(d)), dtype=cp.float32)
    records[:n, :3] = tree.src
    ordered = cp.asarray(weights, dtype=cp.float32)[:, tree.order]
    records[:n, 3 : 3 + 3 * d] = ordered.transpose(1, 0, 2).reshape(n, 3 * d)
    for cells in tree.levels:
        tree_equivalents(
            cells, tree.box, tree.link, records, d, cp.cuda.get_current_stream().ptr
        )
    target = ResolvedTarget(
        elem_idx=cp.zeros(1, dtype=cp.int32),
        weights=cp.ones(1),
        directions=cp.eye(3)[:d],
        magnitude=d == 3,
        barycenter_mm=cp.zeros(3),
    )
    return ReciprocityField(ctx=ctx, target=target, tree=tree, records=records)


def _direct_q(weights, nodes_mm, points_mm):
    """Q = 1e-7 sum W x (p - r) / |p - r|^3 in SI, for nodal weights ``(D, n_nodes, 3)``."""
    r, p = nodes_mm * 1e-3, points_mm * 1e-3
    q = np.zeros((len(p), len(weights), 3))
    for s in range(0, len(p), 200):
        d = p[s : s + 200, None, :] - r[None]
        g = 1.0 / np.linalg.norm(d, axis=-1) ** 3
        for k in range(len(weights)):
            q[s : s + 200, k] = 1e-7 * (np.cross(weights[k][None], d) * g[..., None]).sum(1)
    return q


class _Problem:
    """A search's pieces on the sphere scalp: a D70 over a small source 22 mm under the pole."""

    def __init__(self, sphere, cp, n_directions: int = 3, window_mm: float = WINDOW_MM) -> None:
        from cunibs import Coil
        from cunibs.placement.contact import build_contact_map, coil_reach_mm, press_frames
        from cunibs.placement.field import coil_arrays, graded_field
        from cunibs.placement.search import coil_hotspot_mm, coil_lever_mm

        radius = float(cp.asnumpy(cp.linalg.norm(sphere.skin_verts[0, 0])))
        rng = np.random.default_rng(3)
        nodes = rng.normal(scale=2.0, size=(4000, 3)) + [0.0, 0.0, radius - DEPTH_MM]
        sphere.nodes_mm = cp.asarray(nodes)
        # One current element per adjoint direction, so the objective is the field's magnitude.
        weights = np.zeros((n_directions, len(nodes), 3))
        for d in range(n_directions):
            weights[d, :, d] = 1.0 / len(nodes)
        self.window_mm = window_mm
        self.coil = Coil.load("MagStim_D70")
        self.hotspot = coil_hotspot_mm(self.coil)
        self.lever = coil_lever_mm(self.coil)
        origin_mm = window_mm + float(np.hypot(*self.hotspot))
        frame = press_frames(sphere, np.array([0.0, 0.0, radius]))[0]
        self.cmap = build_contact_map(
            sphere, frame, CLEARANCE_MM, origin_mm + coil_reach_mm(self.coil), fine=True
        )
        self.recip = _reciprocity(sphere, weights, cp)
        self.fld = graded_field(
            self.recip, self.cmap, coil_arrays(self.coil).reach_mm, origin_mm
        )

    def evolve(self, means, sigma_mm, population, seed=0):
        """The runs' records at their end."""
        from cunibs.placement.search import evolve

        return evolve(
            self.fld,
            self.coil,
            means,
            sigma_mm,
            population=population,
            radius_mm=self.window_mm,
            cap_rad=CAP_RAD,
            didt=1e6,
            seed=seed,
        )

    def headings(self, n):
        means = np.zeros((n, 5))
        means[:, 2] = self.lever * 2.0 * math.pi * np.arange(n) / n
        return means

    def exact(self, points):
        """The functional at search coordinates ``points`` ``(n, 5)``, through the tree code at
        the coil's own dipoles."""
        from cunibs.adm import evaluate_frames
        from cunibs.placement.contact import contact_frames
        from cunibs.placement.search import pose_parameters

        frames = contact_frames(
            self.cmap, self.coil, pose_parameters(points, self.hotspot, self.lever)
        )
        e = evaluate_frames(self.recip, self.coil, frames)
        return np.linalg.norm(e, axis=1) if e.shape[1] == 3 else e[:, 0]

    def random_search(self, n):
        """The best of ``n`` poses drawn evenly from everything a search may name."""
        rng = np.random.default_rng(11)
        points = np.empty((n, 5))
        for pair, most in ((slice(0, 2), self.window_mm), (slice(3, 5), CAP_RAD * self.lever)):
            r, turn = most * np.sqrt(rng.random(n)), 2.0 * math.pi * rng.random(n)
            points[:, pair] = np.stack([r * np.cos(turn), r * np.sin(turn)], axis=1)
        points[:, 2] = self.lever * 2.0 * math.pi * rng.random(n)
        return self.exact(points).max()


@pytest.fixture(scope="module")
def problem(sphere, cp):
    return _Problem(sphere, cp)


@pytest.mark.gpu
@pytest.mark.slow
def test_evolution_handles_a_directional_target(sphere, cp):
    """One adjoint direction: the objective is a signed component."""
    problem = _Problem(sphere, cp, n_directions=1)
    runs = problem.evolve(problem.headings(4), WINDOW_MM / 3.0, 64)
    exact = problem.exact(runs["best_x"])
    np.testing.assert_allclose(runs["best_f"], exact, rtol=2e-3)
    # A figure-8's field reverses with its handle, so the best signed component is positive.
    assert exact.max() > 0.0
    assert exact.max() > problem.random_search(20000)


def test_pose_parameters_put_the_hotspot_at_the_search_position():
    from cunibs.placement.search import pose_parameters

    rng = np.random.default_rng(0)
    hotspot, lever = np.array([3.0, -7.0]), 61.0
    q = np.column_stack([rng.uniform(-30, 30, (50, 2)), rng.uniform(-20, 20, (50, 3))])
    x = pose_parameters(q, hotspot, lever)
    c, s = np.cos(x[:, 2]), np.sin(x[:, 2])
    spot = x[:, :2] + np.column_stack(
        [c * hotspot[0] - s * hotspot[1], s * hotspot[0] + c * hotspot[1]]
    )
    assert np.allclose(spot, q[:, :2])
    assert np.allclose(np.exp(1j * x[:, 2]), np.exp(1j * q[:, 2] / lever))
    assert np.allclose(x[:, 3:] * lever, q[:, 3:])
    assert ((x[:, 2] >= 0.0) & (x[:, 2] < 2.0 * math.pi)).all()


@pytest.fixture(scope="module")
def wide(sphere, cp):
    """A window that reaches past the scalp's outline, 94 mm from the axis."""
    return _Problem(sphere, cp, window_mm=115.0)


@pytest.mark.gpu
def test_evolution_draws_are_standard_normal_and_repeat(wide):
    """A candidate is its run's mean plus sigma times independent standard normals, the same on
    every call and different for every run and seed.

    Where no candidate can rest all of them tie, so a run of two moves its mean to its first."""
    start, sigma = np.zeros((8192, 5)), 0.03
    start[:, 0] = 108.0

    def first_candidates(seed):
        # The spread is under what a run stops at, so each runs for one generation.
        runs = wide.evolve(start, sigma, 2, seed)
        assert (runs["gen"] == 1).all() and np.isneginf(runs["best_f"]).all()
        return (runs["mean"] - start) / sigma

    z = first_candidates(0)
    assert np.abs(z.mean(0)).max() < 0.04
    assert np.abs(z.std(0) - 1.0).max() < 0.03
    assert np.abs(np.corrcoef(z.T) - np.eye(5)).max() < 0.04
    assert abs(float(np.mean(z**4)) - 3.0) < 0.15
    assert np.abs(np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1]) < 0.02
    np.testing.assert_array_equal(z, first_candidates(0))
    assert not np.array_equal(z, first_candidates(1))


@pytest.mark.gpu
@pytest.mark.slow
def test_evolution_beats_a_random_search_and_repeats(sphere, cp, problem):
    from cunibs.placement.search import pose_parameters

    def search():
        fresh = _Problem(sphere, cp)
        return fresh.evolve(fresh.headings(4), WINDOW_MM / 3.0, 64)

    runs = search()
    assert runs["done"].all() and not runs["waiting"].any()
    np.testing.assert_array_equal(runs, search())

    # Each run's best point scores what it reports, and lies in the window and under the cap.
    best = runs["best_x"].astype(np.float64)
    exact = problem.exact(best)
    np.testing.assert_allclose(runs["best_f"], exact, rtol=2e-3)
    x = pose_parameters(best, problem.hotspot, problem.lever)
    assert (np.hypot(best[:, 0], best[:, 1]) <= WINDOW_MM * (1 + 1e-6)).all()
    assert (np.hypot(x[:, 3], x[:, 4]) <= CAP_RAD * (1 + 1e-6)).all()
    assert exact.max() > problem.random_search(20000)
    # The source lies under the pole, so the best pose keeps the hotspot near it.
    top = best[int(np.argmax(exact))]
    assert np.hypot(top[0], top[1]) < 10.0


@pytest.mark.gpu
@pytest.mark.slow
def test_evolution_passes_over_candidates_that_cannot_rest(wide):
    """Past the scalp's outline no candidate rests. A run started there that still draws some
    candidates over the scalp reaches the pose a run started over the target finds, and one that
    draws none ends without a pose."""
    best = wide.evolve(wide.headings(4), 8.0, 64)["best_f"].max()
    outside = wide.headings(4)
    outside[:, 0] = 100.0
    found = wide.evolve(outside, 15.0, 64)
    assert found["best_f"].max() > best * (1.0 - 1e-3)

    lost = wide.headings(1)
    lost[:, 0] = 115.0
    assert wide.evolve(lost, 0.3, 16)["best_f"][0] == -np.inf


class _Nodes:
    """As much of a solver context as the tree needs."""

    def __init__(self, nodes_mm) -> None:
        self.nodes_mm = nodes_mm


@pytest.mark.gpu
@pytest.mark.parametrize("n_directions", [1, 3])
def test_functional_matches_direct_summation(cp, n_directions):
    """A coil's functional through the tree against its dipoles' over every source, whatever poses
    it is evaluated with."""
    from cunibs import Coil
    from cunibs.adm import evaluate_frames

    rng = np.random.default_rng(4)
    nodes = rng.normal(scale=30.0, size=(60000, 3)) + [5.0, -3.0, 11.0]
    weights = rng.normal(size=(n_directions, 60000, 3)) + rng.normal(size=(n_directions, 1, 3))
    recip = _reciprocity(_Nodes(cp.asarray(nodes)), weights, cp)
    coil = Coil(
        rng.uniform(-60.0, 60.0, (300, 3)) * [1e-3, 1e-3, 1e-4], rng.normal(size=(300, 3))
    )
    frames = np.repeat(np.eye(4)[None], 5, axis=0)
    frames[:, :3, :3] = np.linalg.qr(rng.normal(size=(5, 3, 3)))[0]
    out = rng.normal(size=(5, 3))
    frames[:, :3, 3] = nodes.mean(0) + 130.0 * out / np.linalg.norm(out, axis=1)[:, None]

    got = evaluate_frames(recip, coil, frames, 1.0)
    for frame, e in zip(frames, got, strict=True):
        placed = coil.positions_m * 1e3 @ frame[:3, :3].T + frame[:3, 3]
        q = _direct_q(weights, nodes, placed)
        shares = np.einsum("jdk,jk->jd", q, coil.moments @ frame[:3, :3].T)
        assert np.linalg.norm(e - shares.sum(0)) < 1e-5 * np.linalg.norm(np.abs(shares).sum(0))
        np.testing.assert_array_equal(evaluate_frames(recip, coil, frame, 1.0)[0], e)


@pytest.mark.gpu
def test_a_sampled_lattice_matches_direct_summation(cp, problem):
    """Marking a cell gives every node its refinement reads a value, in the map's frame."""
    from cunibs.placement.field import LEVEL

    fld = problem.fld
    for level in np.frombuffer(cp.asnumpy(fld.levels).tobytes(), dtype=LEVEL):
        shape = np.array([level["nx"], level["ny"], level["nz"]])
        cell = shape // 2
        fld.need[int(level["node_off"]) + int(np.ravel_multi_index(cell, shape))] = 1
        fld.sample_needed()
        near = np.stack(np.meshgrid(*[np.arange(-1, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
        node = cell + near
        got = fld.q[int(level["node_off"]) + np.ravel_multi_index(node.T, shape)].get()

        frame, recip = fld.cmap.frame, fld.recip
        basis = np.stack([frame.t1, frame.t2, frame.n0], 1)
        start = np.array([level["x0"], level["y0"], level["z0"]])
        points = frame.origin + (start + level["step"] * node) @ basis.T
        n = len(recip.tree.src)
        source = recip.records[:n].get().astype(np.float64)
        weights = source[:, 3:12].reshape(n, 3, 3).transpose(1, 0, 2)
        want = _direct_q(weights, source[:, :3] + recip.tree.center_mm, points) @ basis
        error = np.linalg.norm(got[:, :9].reshape(-1, 3, 3) - want, axis=(1, 2))
        assert (error < 2e-3 * np.linalg.norm(want, axis=(1, 2))).all()


@pytest.mark.gpu
@pytest.mark.reference
@pytest.mark.slow
def test_a_search_returns_a_certified_pose_and_repeats(reference_mesh_path):
    from cunibs import Coil, Subject
    from cunibs.head import project_to_scalp
    from cunibs.placement.pose import DEFAULT_CLEARANCE_MM, DEFAULT_MAX_TILT_DEG

    coil = Coil.load("MagVenture_C-B70")
    with Subject.from_mesh(reference_mesh_path) as subject:
        proj, inward = project_to_scalp(subject, subject.electrodes["C3"])
        roi = subject.roi(proj[0] + 20.0 * inward[0], radius_mm=10.0)
        found = subject.target(coil, roi)
        clearance, tilt = found.pose.clearance_mm, found.pose.tilt_deg
        assert clearance is not None and clearance >= DEFAULT_CLEARANCE_MM - 1e-3
        assert tilt is not None and tilt <= DEFAULT_MAX_TILT_DEG + 1e-6
        assert found.objective == pytest.approx(float(np.linalg.norm(found.E)))
        # The surrogate stands within a fraction of a percent of the exact functional.
        assert found.surrogate == pytest.approx(found.objective, rel=5e-3)
        assert 1 <= found.n_agree <= found.n_runs

        again, other = subject.target(coil, roi), subject.target(coil, roi, seed=1)
        assert again.pose == found.pose and again.objective == found.objective
        assert other.pose != found.pose
        assert other.objective == pytest.approx(found.objective, rel=5e-3)

        # A pose placed for this coil needs no check, so none warns.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forward = subject.simulate(coil, found.pose, recovery="raw")
        assert forward.pose == found.pose
