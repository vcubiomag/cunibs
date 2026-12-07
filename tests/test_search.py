"""Targeted placement: the reciprocity tree code and the search.

The tree code is checked on random sources against direct summation, the search end to end on the
reference head.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

CLEARANCE_MM = 4.0
WINDOW_MM = 25.0
CAP_RAD = math.radians(20.0)
DEPTH_MM = 22.0


def _tree_field(ctx, weights, cp):
    """The tree field of nodal weights ``(D, n_nodes, 3)``, its point records filled as the
    adjoint's are: each node's position, then its weights."""
    from cunibs.adm.qtree import ORDER, THETA, _records, _with_equivalents, source_tree
    from cunibs.solver import qtree_record_floats

    tree = source_tree(ctx)
    d, n = weights.shape[:2]
    width = qtree_record_floats(d)
    rec = _records(tree, d, ORDER)
    points = rec[: n * width].reshape(n, width)
    points[:] = 0.0
    points[:, :3] = tree.src
    ordered = cp.asarray(weights, dtype=cp.float32)[:, tree.order]
    points[:, 3 : 3 + 3 * d] = ordered.transpose(1, 0, 2).reshape(n, 3 * d)
    return _with_equivalents(tree, rec, d, ORDER, THETA)


class _Problem:
    """A search's pieces on the sphere scalp: a D70 over a small source 22 mm under the pole."""

    def __init__(self, sphere, cp, n_directions: int = 3, window_mm: float = WINDOW_MM) -> None:
        from cunibs import Coil
        from cunibs.placement.contact import build_contact_map, contact_clusters, press_frames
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
        self.magnitude = n_directions == 3
        self.window_mm = window_mm
        self.coil = Coil.load("MagStim_D70")
        self.hotspot = coil_hotspot_mm(self.coil)[:2]
        self.lever = coil_lever_mm(self.coil)
        self.clusters = contact_clusters(self.coil)
        self.dipoles = coil_arrays(self.coil)
        offset = float(np.hypot(*self.hotspot))
        frame = press_frames(sphere, np.array([0.0, 0.0, radius]))[0]
        cmap = build_contact_map(
            sphere,
            frame,
            CLEARANCE_MM,
            window_mm + offset + self.clusters.margin_mm,
            window_mm + offset + 5.0,
            self.clusters,
        )
        reach = float(np.linalg.norm(self.coil.positions_m, axis=1).max() * 1e3)
        self.fld = graded_field(
            _tree_field(sphere, weights, cp), cmap, reach, window_mm + offset
        )

    def evolve(self, means, sigma_mm, population, search=0):
        from cunibs.placement.search import evolve

        return evolve(
            self.fld,
            self.clusters,
            self.dipoles,
            means,
            sigma_mm,
            population=population,
            radius_mm=self.window_mm,
            hotspot=self.hotspot,
            lever_mm=self.lever,
            cap_rad=CAP_RAD,
            didt=1e6,
            magnitude=self.magnitude,
            search=search,
        )

    def headings(self, n):
        means = np.zeros((n, 5))
        means[:, 2] = self.lever * 2.0 * math.pi * np.arange(n) / n
        return means

    def first_generation(self, means, sigma_mm, population, search=0):
        """The state of runs from ``means`` after one generation: its candidates and their
        scores."""
        from cunibs.placement.field import evolve_poses, evolve_state

        state = evolve_state(means, sigma_mm, population)
        args = (self.fld, self.clusters, self.dipoles, state, 1e6, self.magnitude, self.lever)
        tail = (CAP_RAD, self.window_mm, self.hotspot, 1e-3, 100, 7, search)
        evolve_poses(*args, *tail, 0, mark=True)
        self.fld.sample_needed()
        state["flags"][:] = 0
        evolve_poses(*args, *tail, 1)
        return state

    def score(self, points):
        """The objective at search coordinates ``points`` ``(n, 5)``: the best of a generation
        drawn at each with next to no spread."""
        state = self.first_generation(points, 1e-6, 8)
        assert int(state["flags"].max()) == 0
        return state["best_f"].get()

    def random_search(self, n_runs, search):
        """The best score of ``64 n_runs`` candidates drawn across the window and every
        heading."""
        state = self.first_generation(self.headings(n_runs), self.window_mm / 2.0, 64, search)
        assert int(state["flags"].max()) == 0
        return float(state["score"].max())


@pytest.fixture(scope="module")
def problem(sphere, cp):
    return _Problem(sphere, cp)


@pytest.mark.gpu
@pytest.mark.slow
def test_evolution_handles_a_directional_target(sphere, cp):
    """One adjoint direction: the objective is a signed component."""
    problem = _Problem(sphere, cp, n_directions=1)
    state = problem.evolve(problem.headings(4), WINDOW_MM / 3.0, 64)
    best_x, best_f = cp.asnumpy(state["best_x"]), cp.asnumpy(state["best_f"])
    assert np.allclose(problem.score(best_x), best_f, rtol=1e-5)
    # A figure-8's field reverses with its handle, so the best signed component is positive.
    assert best_f.max() > 0.0
    assert best_f.max() > problem.random_search(800, search=1)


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


@pytest.mark.gpu
def test_evolution_draws_are_standard_normal_and_repeat(cp, problem):
    """A run's first generation is its mean plus sigma times independent standard normals, the
    same on every call and different for every run, candidate and search number."""

    def first_generation(search):
        state = problem.first_generation(np.zeros((64, 5)), 0.5, 256, search)
        assert int(state["flags"].max()) == 0
        return cp.asnumpy(state["cand"]) / 0.5

    z = first_generation(0)
    flat = z.reshape(-1, 5)
    assert np.abs(flat.mean(0)).max() < 0.02
    assert np.abs(flat.std(0) - 1.0).max() < 0.02
    assert np.abs(np.corrcoef(flat.T) - np.eye(5)).max() < 0.03
    assert abs(float(np.mean(flat**4)) - 3.0) < 0.15
    assert np.abs(np.corrcoef(z[0].ravel(), z[1].ravel())[0, 1]) < 0.1
    assert np.array_equal(z, first_generation(0))
    assert not np.array_equal(z, first_generation(1))


@pytest.mark.gpu
@pytest.mark.slow
def test_evolution_beats_a_random_search_and_repeats(cp, problem):
    from cunibs.placement.search import pose_parameters

    state = problem.evolve(problem.headings(4), WINDOW_MM / 3.0, 64)
    best_x, best_f = cp.asnumpy(state["best_x"]), cp.asnumpy(state["best_f"])
    assert (cp.asnumpy(state["done"]) == 1).all() and (cp.asnumpy(state["flags"]) == 0).all()
    again = problem.evolve(problem.headings(4), WINDOW_MM / 3.0, 64)
    assert np.array_equal(best_x, cp.asnumpy(again["best_x"]))
    assert np.array_equal(best_f, cp.asnumpy(again["best_f"]))

    # Each run's best point scores what it reports, and lies in the window and under the cap.
    assert np.allclose(problem.score(best_x), best_f, rtol=1e-5)
    x = pose_parameters(best_x, problem.hotspot, problem.lever)
    assert (np.hypot(best_x[:, 0], best_x[:, 1]) <= WINDOW_MM * (1 + 1e-12)).all()
    assert (np.hypot(x[:, 3], x[:, 4]) <= CAP_RAD * (1 + 1e-12)).all()
    assert best_f.max() > problem.random_search(3125, search=1)
    # The source lies under the pole, so the best pose keeps the hotspot near it.
    top = best_x[int(np.argmax(best_f))]
    assert np.hypot(top[0], top[1]) < 10.0


@pytest.mark.gpu
@pytest.mark.slow
def test_evolution_passes_over_candidates_that_cannot_rest(sphere, cp):
    """Past the scalp's outline no candidate rests. A run started there that still draws some
    candidates over the scalp reaches the pose a run started over the target finds, and one that
    draws none ends without a pose and without a fault."""
    wide = _Problem(sphere, cp, window_mm=115.0)
    over = wide.evolve(wide.headings(4), 8.0, 64)
    best = float(over["best_f"].max())

    # The sphere's outline is 94 mm from the axis at this clearance.
    outside = wide.headings(4)
    outside[:, 0] = 100.0
    found = wide.evolve(outside, 15.0, 64, search=1)
    assert int(cp.asnumpy(found["flags"]).max()) == 0
    assert float(found["best_f"].max()) > best * (1.0 - 1e-3)

    lost = wide.headings(1)
    lost[:, 0] = 115.0
    state = wide.evolve(lost, 0.3, 16, search=2)
    assert int(cp.asnumpy(state["flags"]).max()) == 0
    assert float(state["best_f"][0]) == -math.inf


@pytest.mark.gpu
def test_a_generation_never_waits_on_a_node_the_lattice_cannot_fill(sphere, cp):
    """A dipole in the upper half of a cell reads the next cell's refinement, which the last cell
    with a full stencil does not have. Lowering the lattices until the coil leaves through their
    tops, a generation whose marked nodes were sampled never still waits: it scores or is off the
    map."""
    from cunibs.placement.field import LEVEL, UNSAMPLED

    problem = _Problem(sphere, cp)
    fld = problem.fld
    levels = cp.asnumpy(fld.levels)
    step = float(levels.view(LEVEL)["step"].min())

    def generation(shift):
        lowered = levels.copy()
        lowered.view(LEVEL)["z0"] -= shift
        fld.levels = cp.asarray(lowered)
        fld.sampled[:] = 0
        fld.need[:] = 0
        fld.fine[:] = cp.nan
        state = problem.first_generation(problem.headings(1), 1e-6, 8)
        return int(state["flags"].max()), float(state["best_f"][0])

    inside, outside = 0.0, 400.0
    assert generation(inside) == (0, pytest.approx(generation(inside)[1]))
    while outside - inside > 0.25 * step:
        middle = 0.5 * (inside + outside)
        flags, best = generation(middle)
        inside, outside = (
            (middle, outside) if flags == 0 and np.isfinite(best) else (inside, middle)
        )
    for shift in inside + 0.125 * step * np.arange(-8, 17):
        assert not generation(shift)[0] & UNSAMPLED, shift


@pytest.mark.gpu
def test_tree_field_matches_direct_summation_and_is_deterministic(cp):
    from cunibs.adm.qtree import build_source_tree

    class _Nodes:
        pass

    rng = np.random.default_rng(4)
    ctx = _Nodes()
    ctx.nodes_mm = cp.asarray(rng.uniform(-60, 60, (60000, 3)))
    w = rng.normal(size=(3, 60000, 3))
    tf = _tree_field(ctx, w, cp)
    pts = rng.uniform(70, 110, (3000, 3)) * rng.choice([-1, 1], (3000, 3))
    q = cp.asnumpy(tf.at(pts)).astype(np.float64)
    # Direct: Q = 1e-7 sum W x (p - r) / |p - r|^3 in SI, positions in metres.
    r = cp.asnumpy(ctx.nodes_mm) * 1e-3
    p = pts * 1e-3
    direct = np.zeros_like(q)
    for s in range(0, len(p), 200):
        d = p[s : s + 200, None, :] - r[None]
        g = 1.0 / np.linalg.norm(d, axis=-1) ** 3
        for k in range(3):
            direct[s : s + 200, k] = 1e-7 * (np.cross(w[k][None], d) * g[..., None]).sum(1)
    err = np.linalg.norm(q - direct, axis=(1, 2)) / np.linalg.norm(direct, axis=(1, 2))
    assert np.median(err) < 2e-4
    assert err.max() < 5e-3
    assert np.array_equal(cp.asnumpy(tf.at(pts)), q.astype(np.float32))
    # A point's value does not depend on what is evaluated with it.
    alone = cp.asnumpy(tf.at(pts[:7]))
    assert np.array_equal(alone, q[:7].astype(np.float32))
    assert build_source_tree(ctx.nodes_mm).box.shape == tf.tree.box.shape


@pytest.mark.gpu
@pytest.mark.reference
@pytest.mark.slow
def test_adjoint_weights_match_the_reference_path(reference_mesh_path, cp):
    from cunibs import Subject
    from cunibs.adm import Target, resolve_target
    from cunibs.adm.qtree import adjoint_tree_field
    from cunibs.adm.reciprocity import solve_adjoint
    from cunibs.head import project_to_scalp
    from cunibs.solver import qtree_record_floats

    with Subject.from_mesh(reference_mesh_path) as subject:
        ctx = subject.context
        centre = cp.asnumpy(ctx.nodes_mm).mean(0)
        proj, inward = project_to_scalp(subject, centre + [0, 0, 80])
        roi = resolve_target(subject, Target(proj[0] + 20 * inward[0], radius_mm=10.0))
        a = solve_adjoint(ctx, roi).node_weights
        tf = adjoint_tree_field(ctx, roi)
        # The tree's point records hold each node's position, then its weights, in tree order.
        n, d = int(tf.tree.src.shape[0]), tf.n_directions
        width = qtree_record_floats(d)
        records = tf.rec[: n * width].reshape(n, width)[:, 3 : 3 + 3 * d]
        b = cp.empty_like(a)
        b[:, tf.tree.order] = records.reshape(n, d, 3).transpose(1, 0, 2)
        assert float(cp.linalg.norm(a - b) / cp.linalg.norm(a)) < 1e-6


@pytest.mark.gpu
@pytest.mark.reference
@pytest.mark.slow
def test_search_returns_a_certified_deterministic_pose(reference_mesh_path, cp):
    from cunibs import Coil, Subject
    from cunibs.adm import Target, resolve_target
    from cunibs.head import project_to_scalp
    from cunibs.placement.pose import DEFAULT_CLEARANCE_MM
    from cunibs.placement.search import search_contact

    coil = Coil.load("MagVenture_C-B70")
    with Subject.from_mesh(reference_mesh_path) as subject:
        centre = cp.asnumpy(subject.context.nodes_mm).mean(0)
        proj, inward = project_to_scalp(subject, centre + [-40, 0, 70])
        roi = resolve_target(subject, Target(proj[0] + 20 * inward[0], radius_mm=10.0))
        a = search_contact(subject, coil, roi)
        b = search_contact(subject, coil, roi)
        assert a.clearance_mm >= DEFAULT_CLEARANCE_MM - 1e-3
        assert np.array_equal(a.pose, b.pose) and a.objective == b.objective
        # The surrogate stands within a fraction of a percent of the exact functional.
        assert abs(a.surrogate - a.objective) / a.objective < 5e-3
        assert 1 <= a.n_agree <= len(a.generations)
        assert a.run_objective.max() == a.objective
