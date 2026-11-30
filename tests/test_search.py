"""Targeted placement: the reciprocity tree code and the search.

The tree code is checked on random sources against direct summation, the search end to end on the
reference head.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.gpu
def test_device_separation_matches_the_host_greedy(cp):
    from cunibs.placement.search import _separated, _separated_device

    rng = np.random.default_rng(1)
    for _ in range(20):
        m = int(rng.integers(1, 3000))
        p = np.column_stack(
            [
                rng.uniform(-30, 30, (m, 2)),
                rng.uniform(-7, 7, m),
                rng.uniform(-0.2, 0.2, (m, 2)),
            ]
        )
        order = rng.permutation(m)
        pos, count = _separated_device(cp.asarray(p[order]), 32)
        got = [int(order[k]) for k in cp.asnumpy(pos)[: int(count[0])]]
        assert got == _separated(p, order, 32)


@pytest.mark.gpu
def test_tree_field_matches_direct_summation_and_is_deterministic(cp):
    from cunibs.adm.qtree import build_source_tree, tree_field

    class _Nodes:
        pass

    rng = np.random.default_rng(4)
    ctx = _Nodes()
    ctx.nodes_mm = cp.asarray(rng.uniform(-60, 60, (60000, 3)))
    w = rng.normal(size=(3, 60000, 3))
    tf = tree_field(ctx, cp.asarray(w))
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
    from cunibs.adm.qtree import adjoint_tree_field, node_weights
    from cunibs.adm.reciprocity import solve_adjoint
    from cunibs.head import project_to_scalp

    with Subject.from_mesh(reference_mesh_path) as subject:
        ctx = subject.context
        centre = cp.asnumpy(ctx.nodes_mm).mean(0)
        proj, inward = project_to_scalp(subject, centre + [0, 0, 80])
        roi = resolve_target(subject, Target(proj[0] + 20 * inward[0], radius_mm=10.0))
        a = solve_adjoint(ctx, roi).node_weights
        b = node_weights(adjoint_tree_field(ctx, roi))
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
