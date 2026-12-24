from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _retagged(mesh, tags):
    from cunibs.mesh import HeadMesh

    tags = np.asarray(tags, dtype=np.int32)
    return HeadMesh(mesh.nodes_mm, mesh.tet_nodes, tags, mesh.surf_tris, mesh.surf_tags)


def test_every_tissue_takes_its_table_conductivity(cp, refined_cube_mesh):
    from cunibs.fem import TISSUE_CONDUCTIVITY, build_context

    table = np.array(sorted(TISSUE_CONDUCTIVITY))
    n_tet = refined_cube_mesh.tet_nodes.shape[0]
    ctx = build_context(_retagged(refined_cube_mesh, table[np.arange(n_tet) % table.size]))
    tags = cp.asnumpy(ctx.tet_tags)
    assert set(tags) == set(table)
    cond = -cp.asnumpy(ctx.neg_vc).astype(np.float64) / cp.asnumpy(ctx.vols)
    np.testing.assert_allclose(cond, [TISSUE_CONDUCTIVITY[t] for t in tags], rtol=1e-6)


def test_tet_geometry_reference_tet(cp):
    from cunibs.fem.assembly import tet_geometry

    nodes_mm = cp.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=cp.float64)
    tets = cp.asarray([[0, 1, 2, 3]], dtype=cp.int32)
    g, vols, barycenters = tet_geometry(nodes_mm, tets)
    # Coordinates are millimetres, the operator is in metre units: a 1 mm edge gives a basis
    # gradient of 1000 /m and the unit tet a volume of (1/6) mm^3.
    assert float(vols[0]) == pytest.approx(1e-9 / 6)
    np.testing.assert_array_equal(cp.asnumpy(barycenters[0]), [0.25, 0.25, 0.25])
    np.testing.assert_allclose(
        cp.asnumpy(g[0]), [[-1e3, -1e3, -1e3], [1e3, 0, 0], [0, 1e3, 0], [0, 0, 1e3]], atol=1e-9
    )
    # P1 basis gradients sum to zero (partition of unity).
    np.testing.assert_allclose(cp.asnumpy(g[0].sum(0)), [0, 0, 0], atol=1e-9)


@pytest.mark.parametrize("height", [1e-9, 1e-4, 0.1])
def test_a_tetrahedron_is_as_flat_as_the_least_flatness_at_most(cp, height):
    from cunibs.fem.assembly import tet_geometry
    from cunibs.mesh import LEAST_FLATNESS

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, height]], dtype=np.float64)
    g, vols, _ = tet_geometry(cp.asarray(nodes), cp.asarray([[0, 1, 2, 3]], dtype=cp.int32))
    edges = sum(((p - q) ** 2).sum() for i, p in enumerate(nodes) for q in nodes[:i])
    thinnest = (LEAST_FLATNESS * edges / 12.0) ** 1.5 / 3.0
    assert float(vols[0]) == pytest.approx(max(height / 6.0, thinnest) * 1e-9)
    # The products V g, a third of the opposite faces, are what a right-hand side is made of.
    faces = np.cross(nodes[[2, 3, 1]], nodes[[3, 1, 2]]) / 6.0 * 1e-6
    np.testing.assert_allclose(cp.asnumpy(vols[0] * g[0, 1:]), faces, rtol=1e-6, atol=1e-13)


@pytest.mark.parametrize(
    "nodes",
    [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
    ],
)
def test_build_context_rejects_zero_volume_tetrahedra(nodes):
    from cunibs.fem import build_context
    from cunibs.mesh import HeadMesh

    mesh = HeadMesh(
        np.asarray(nodes),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.empty((0, 3), dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )
    with pytest.raises(ValueError, match="1 tetrahedron has zero or non-finite volume"):
        build_context(mesh)


def test_stiffness_matches_an_fp64_assembly(cp, patch_subject, stiffness):
    from cunibs.fem.assembly import assemble_stiffness, conductivity_per_tet

    ctx = patch_subject.context
    sigma = conductivity_per_tet(ctx.tet_tags)
    a = assemble_stiffness(ctx.g, ctx.vols, sigma, ctx.n_nodes, ctx.tet_nodes)
    want = stiffness(ctx)
    np.testing.assert_array_equal(cp.asnumpy(a.indices), cp.asnumpy(want.indices))
    row = cp.repeat(cp.arange(ctx.n_nodes), cp.asnumpy(cp.diff(a.indptr)).tolist())
    error = cp.abs(a.data - want.data) / want.diagonal()[row]
    assert float(error.max()) < 1e-6


def test_a_levels_scaling_matches_a_dense_reference(cp, cube_subject, stiffness):
    """The JACOBI_L1 scaling is 1 / (sign(aᵢᵢ) · Σⱼ|aᵢⱼ|), diagonal included.

    Also pins the bound the Chebyshev interval rests on: with the diagonal in the row sum,
    D − A is weakly diagonally dominant with a non-negative diagonal, so ρ(D⁻¹A) ≤ 1.
    """
    from cunibs.fem.amg import aggregation_levels

    a = stiffness(cube_subject.context)
    (level, *_), _ = aggregation_levels(a.indptr, a.indices, a.data.astype(cp.float32))
    dense = cp.asnumpy(level.a.toarray()).astype(np.float64)
    dinv = cp.asnumpy(level.dinv).astype(np.float64)
    d = np.abs(dense).sum(axis=1) * np.sign(np.diag(dense))
    np.testing.assert_allclose(dinv, 1.0 / d, rtol=1e-6)

    rho = np.max(np.abs(np.linalg.eigvals(dinv[:, None] * dense)))
    assert rho <= 1.0 + 1e-6, f"rho(D^-1 A) = {rho} breaks the smoother interval's upper bound"


def _centered(x):
    return x - x.mean(axis=0)


def test_solve_potential_matches_a_dense_solve(cp, cube_subject, stiffness):
    """The mixed-precision PCG must reproduce a dense fp64 solve, up to the free constant."""
    from cunibs.fem import solve_potential

    ctx = cube_subject.context
    b = np.random.default_rng(0).standard_normal((ctx.n_nodes, 3))
    v, _ = solve_potential(ctx.solver, cp.asarray(b), tolerance=1e-9)
    want = np.linalg.pinv(cp.asnumpy(stiffness(ctx).toarray())) @ _centered(b)
    # The solver holds the matrix in fp32.
    assert np.linalg.norm(_centered(cp.asnumpy(v)) - want) <= 1e-6 * np.linalg.norm(want)


@pytest.mark.parametrize("shape", [(-1, 1), (1, 1), (0, 0), (0, 9), (0, None)])
def test_solve_potential_rejects_a_block_of_the_wrong_shape(cp, cube_subject, shape):
    from cunibs.fem import solve_potential

    solver = cube_subject.context.solver
    n = solver.pcg.n + shape[0]
    with pytest.raises(ValueError, match="one row per mesh node"):
        solve_potential(solver, cp.ones(n if shape[1] is None else (n, shape[1])))


def test_vcycle_solves_every_block_width_to_the_dense_answer(cp, two_region_mesh, stiffness):
    """Every compiled block width, through a V-cycle of several levels, reaches the dense solve.

    The steps of a smoothing sweep alternate between a level's two buffers, and every one from the
    second on writes the buffer it reads its previous iterate from. That aliasing is per-column, so
    a K-wide bug can leave some columns exact and others NaN at one width only.
    """
    from cunibs.fem import build_context, solve_potential
    from cunibs.fem.amg import build_native_vcycle
    from cunibs.fem.potential import MAX_BLOCK
    from cunibs.solver import BLOCK_SIZES

    ctx = build_context(two_region_mesh)
    solver = ctx.solver
    a = stiffness(ctx)
    solver.precond = build_native_vcycle(
        a.indptr, a.indices, a.data.astype(cp.float32), dense_rows=8
    )
    assert solver.precond.n_levels >= 2
    b = np.random.default_rng(0).standard_normal((ctx.n_nodes, MAX_BLOCK))
    x_ref = np.linalg.pinv(cp.asnumpy(a.toarray())) @ _centered(b)

    widest = None
    for k in reversed(BLOCK_SIZES):
        x, telemetry = solve_potential(solver, cp.asarray(b[:, :k]), tolerance=1e-9)
        assert max(t.iterations for t in telemetry) <= 20, f"k={k}: {telemetry}"
        x = cp.asnumpy(x)
        widest = x if widest is None else widest
        for c in range(k):
            err = np.linalg.norm(_centered(x[:, c]) - x_ref[:, c])
            assert err <= 1e-6 * np.linalg.norm(x_ref[:, c]), f"k={k}, column {c}"
            np.testing.assert_array_equal(x[:, c], widest[:, c], err_msg=f"k={k}, column {c}")


@pytest.mark.realmesh
@pytest.mark.parametrize("factor", [1e-4, 1e4])
def test_a_contrast_far_beyond_tissue_costs_few_iterations(cp, patch_subject, factor):
    """The preconditioner's matrices and vectors are fp16, whose range a contrast uses up."""
    from cunibs.fem.assembly import assemble_stiffness, conductivity_per_tet
    from cunibs.fem.potential import prepare_solver, solve_potential

    ctx = patch_subject.context
    sigma = conductivity_per_tet(ctx.tet_tags)
    iterations = []
    for cond in (sigma, cp.where(ctx.tet_tags == 1, factor * sigma, sigma)):
        a = assemble_stiffness(ctx.g, ctx.vols, cond, ctx.n_nodes, ctx.tet_nodes)
        b = cp.zeros((ctx.n_nodes, 2))
        b[:, 0] = cp.asarray(np.random.default_rng(0).standard_normal(ctx.n_nodes))
        # The source whose potential is the greatest.
        b[a.diagonal().argmin(), 1] = 1.0
        _, telemetry = solve_potential(prepare_solver(a), b)
        iterations.append([t.iterations for t in telemetry])
    assert max(iterations[1]) <= max(iterations[0]) + 3, iterations


@pytest.mark.realmesh
def test_a_flat_tetrahedron_costs_few_iterations(cp, patch_mesh):
    """Its stiffness, the inverse of its thickness, would be a million times its neighbours'."""
    from cunibs.fem import build_context
    from cunibs.fem.potential import solve_potential
    from cunibs.mesh import HeadMesh

    tets = patch_mesh.tet_nodes

    def volumes(nodes, some):
        corners = nodes[tets[some]]
        return np.linalg.det(corners[:, 1:] - corners[:, :1])

    def flattened(e):
        """The nodes with the first of tetrahedron e moved into the plane of the other three."""
        nodes = patch_mesh.nodes_mm.copy()
        apex, p, q, r = nodes[tets[e]]
        normal = np.cross(q - p, r - p)
        nodes[tets[e, 0]] -= (1.0 - 1e-7) * ((apex - p) @ normal) / (normal @ normal) * normal
        return nodes

    def folds_no_other(e):
        around = np.flatnonzero((tets == tets[e, 0]).any(axis=1))
        around = around[around != e]
        left = volumes(flattened(e), around) / volumes(patch_mesh.nodes_mm, around)
        return left.min() > 0.2

    inside = np.flatnonzero(~np.isin(tets[:, 0], patch_mesh.surf_tris))
    nodes = flattened(next(e for e in inside if folds_no_other(e)))

    b = cp.asarray(np.random.default_rng(0).standard_normal((len(nodes), 1)))
    surfaces = patch_mesh.surf_tris, patch_mesh.surf_tags
    iterations = []
    for coordinates in (patch_mesh.nodes_mm, nodes):
        ctx = build_context(HeadMesh(coordinates, tets, patch_mesh.tet_tags, *surfaces))
        _, (telemetry,) = solve_potential(ctx.solver, b)
        iterations.append(telemetry.iterations)
    assert iterations[1] <= 2 * iterations[0], iterations


def test_a_solve_is_linear_in_didt(cp, cube_subject, synthetic_coil):
    from cunibs.fem import compute_coil_transforms, solve_placements_block

    ctx = cube_subject.context
    frames = compute_coil_transforms(ctx, [50, 50, 100], [50, 100, 100], 4.0)
    dipoles = synthetic_coil.positions_m, synthetic_coil.moments
    (one,) = solve_placements_block(ctx, *dipoles, frames, 1e6)
    (two,) = solve_placements_block(ctx, *dipoles, frames, 2e6)
    np.testing.assert_allclose(
        cp.asnumpy(two["E"]), 2.0 * cp.asnumpy(one["E"]), rtol=1e-5, atol=0
    )


@pytest.mark.realmesh
def test_build_node2corner_on_patch(cp, patch_mesh):
    """The corner transpose at 41k tets, where the stable sort actually has work to do."""
    from cunibs.fem.assembly import build_node2corner

    tets = cp.asarray(patch_mesh.tet_nodes)
    ptr, idx = build_node2corner(tets, patch_mesh.n_nodes)
    ptr, idx = cp.asnumpy(ptr), cp.asnumpy(idx)
    flat = patch_mesh.tet_nodes.ravel()

    assert idx.size == patch_mesh.tet_nodes.size
    assert ptr[0] == 0 and ptr[-1] == idx.size
    # Every corner slot appears exactly once, under the node it belongs to.
    np.testing.assert_array_equal(np.sort(idx), np.arange(idx.size))
    owner = np.repeat(np.arange(patch_mesh.n_nodes), np.diff(ptr))
    np.testing.assert_array_equal(flat[idx], owner)


def test_reconstruct_matches_numpy_reference(cp, cube_subject):
    from cunibs.fem import coil_dadt_block, compute_coil_transforms, solve_placements_block

    ctx = cube_subject.context
    coil_pos = np.array([[-0.02, 0, 0], [0.02, 0, 0]])
    coil_mom = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    frames = compute_coil_transforms(ctx, [50, 50, 100], [50, 100, 100], 4.0)
    (out,) = solve_placements_block(ctx, coil_pos, coil_mom, frames, 1e6)
    v = cp.asnumpy(out["v"])
    g = cp.asnumpy(ctx.g).astype(np.float64)
    tet_nodes = cp.asnumpy(ctx.tet_nodes)
    dadt_nodes = coil_dadt_block(coil_pos, coil_mom, frames, 1e6, ctx.nodes_mm)[:, 0]
    dadt = cp.asnumpy(dadt_nodes).astype(np.float64)[tet_nodes].mean(axis=1)
    grad_v = np.einsum("ei,eik->ek", v[tet_nodes], g)
    e_ref = -grad_v - dadt
    np.testing.assert_allclose(
        cp.asnumpy(out["E"]), e_ref, rtol=1e-5, atol=1e-5 * np.abs(e_ref).max()
    )
    np.testing.assert_allclose(
        cp.asnumpy(out["magnE"]), np.linalg.norm(e_ref, axis=1), rtol=1e-5
    )


def test_an_applied_operator_is_the_product(cp, two_tissue_subject, stiffness):
    """At any width, by the solver's own matrix and by the parts an affine one sums."""
    from cunibs.fem.potential import apply_operator
    from cunibs.uq import build_conductivity_uq_precompute

    ctx = two_tissue_subject.context
    x = cp.random.default_rng(0).standard_normal((ctx.n_nodes, 11), dtype=cp.float32)
    want = stiffness(ctx) @ x.astype(cp.float64)
    got = apply_operator(ctx.solver, x)
    assert float(cp.linalg.norm(got - want)) <= 1e-6 * float(cp.linalg.norm(want))
    alone = apply_operator(ctx.solver, x[:, 9:10])
    cp.testing.assert_array_equal(got[:, 9:10], alone)

    pre = build_conductivity_uq_precompute(ctx, (2, 3))
    for tissue, sigma in enumerate(({2: 1.0, 3: 0.0}, {2: 0.0, 3: 1.0})):
        want = stiffness(ctx, sigma) @ x.astype(cp.float64)
        got = pre.apply_part(x, tissue)
        assert float(cp.linalg.norm(got - want)) <= 1e-6 * float(cp.linalg.norm(want))


@pytest.mark.parametrize(
    ("field", "bad"),
    [("tet_nodes", 10**6), ("tet_nodes", -1), ("surf_tris", 10**6), ("surf_tris", -1)],
)
def test_head_mesh_rejects_a_node_outside_the_mesh(cube_mesh, field, bad):
    """Nothing on the device bounds-checks these, and a HeadMesh need not come from a file."""
    from cunibs.mesh import HeadMesh

    arrays = {
        "nodes_mm": cube_mesh.nodes_mm,
        "tet_nodes": cube_mesh.tet_nodes.copy(),
        "tet_tags": cube_mesh.tet_tags,
        "surf_tris": cube_mesh.surf_tris.copy(),
        "surf_tags": cube_mesh.surf_tags,
    }
    arrays[field][0, 0] = bad
    with pytest.raises(ValueError, match="name a node outside"):
        HeadMesh(*arrays.values())
