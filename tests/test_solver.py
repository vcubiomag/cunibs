from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _retagged(mesh, tags):
    from cunibs.mesh import HeadMesh

    tags = np.asarray(tags, dtype=np.int32)
    return HeadMesh(mesh.nodes_mm, mesh.tet_nodes, tags, mesh.surf_tris, mesh.surf_tags)


def test_conductivity_mapping_and_unknown_tag(cp, refined_cube_mesh):
    """Every tissue tag takes its table conductivity, and a tag outside the table is refused."""
    from cunibs.fem import TISSUE_CONDUCTIVITY, build_context

    table = np.array(sorted(TISSUE_CONDUCTIVITY))
    n_tet = refined_cube_mesh.tet_nodes.shape[0]
    ctx = build_context(_retagged(refined_cube_mesh, table[np.arange(n_tet) % table.size]))
    tags = cp.asnumpy(ctx.tet_tags)
    assert set(tags) == set(table)
    cond = -cp.asnumpy(ctx.neg_vc).astype(np.float64) / cp.asnumpy(ctx.vols)
    np.testing.assert_allclose(cond, [TISSUE_CONDUCTIVITY[t] for t in tags], rtol=1e-6)

    tags = refined_cube_mesh.tet_tags.copy()
    tags[0] = 99
    with pytest.raises(ValueError, match="unknown tags"):
        build_context(_retagged(refined_cube_mesh, tags))


def test_gradient_operator_reference_tet(cp):
    from cunibs.fem.assembly import gradient_operator

    nodes_mm = cp.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=cp.float64)
    tets = cp.asarray([[0, 1, 2, 3]], dtype=cp.int32)
    g, vols = gradient_operator(nodes_mm, tets)
    # Coordinates are millimetres, the operator is in metre units: a 1 mm edge gives a basis
    # gradient of 1000 /m and the unit tet a volume of (1/6) mm^3.
    assert float(vols[0]) == pytest.approx(1e-9 / 6)
    np.testing.assert_allclose(
        cp.asnumpy(g[0]), [[-1e3, -1e3, -1e3], [1e3, 0, 0], [0, 1e3, 0], [0, 0, 1e3]], atol=1e-9
    )
    # P1 basis gradients sum to zero (partition of unity).
    np.testing.assert_allclose(cp.asnumpy(g[0].sum(0)), [0, 0, 0], atol=1e-9)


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


def test_stiffness_symmetric_zero_rowsum(cp, cube_mesh):
    from cunibs.fem.assembly import (
        assemble_stiffness,
        conductivity_per_tet,
        gradient_operator,
    )

    nodes = cp.asarray(cube_mesh.nodes_mm)
    tets = cp.asarray(cube_mesh.tet_nodes)
    g, vols = gradient_operator(nodes, tets)
    cond = conductivity_per_tet(cp.asarray(cube_mesh.tet_tags))
    a = assemble_stiffness(g, vols, cond, cube_mesh.n_nodes, tets).toarray()
    a = cp.asnumpy(a)
    np.testing.assert_allclose(a, a.T, atol=1e-12)
    np.testing.assert_allclose(a.sum(1), 0.0, atol=1e-10)


def test_reduce_matrix_drops_row_and_col(cp, cube_mesh):
    from cunibs.fem.assembly import (
        assemble_stiffness,
        conductivity_per_tet,
        gradient_operator,
    )
    from cunibs.fem.solve import ground_node_of, grounded_index, reduce_matrix

    nodes = cp.asarray(cube_mesh.nodes_mm)
    tets = cp.asarray(cube_mesh.tet_nodes)
    g, vols = gradient_operator(nodes, tets)
    cond = conductivity_per_tet(cp.asarray(cube_mesh.tet_tags))
    a = assemble_stiffness(g, vols, cond, cube_mesh.n_nodes, tets)

    ground = ground_node_of(cp.asarray(cube_mesh.nodes_mm))
    a_red = reduce_matrix(a, grounded_index(cube_mesh.n_nodes, ground))

    dense = cp.asnumpy(a.toarray())
    expected = np.delete(np.delete(dense, ground, axis=0), ground, axis=1)
    np.testing.assert_allclose(cp.asnumpy(a_red.toarray()), expected, atol=1e-14)


def test_l1_dinv_matches_dense_reference(cp, cube_subject):
    """The JACOBI_L1 scaling is 1 / (sign(aᵢᵢ) · Σⱼ|aᵢⱼ|), diagonal included.

    Also pins the bound the Chebyshev interval rests on: with the diagonal in the row sum,
    D − A is weakly diagonally dominant with a non-negative diagonal, so ρ(D⁻¹A) ≤ 1.
    """
    import cupyx.scipy.sparse as csp

    from cunibs.fem.solve import _l1_dinv

    a = cube_subject.context.solver.matrix()
    a32 = csp.csr_matrix((a.data.astype(cp.float32), a.indices, a.indptr), shape=a.shape)
    dense = cp.asnumpy(a32.toarray()).astype(np.float64)
    d = np.abs(dense).sum(axis=1) * np.sign(np.diag(dense))
    np.testing.assert_allclose(cp.asnumpy(_l1_dinv(a32)), 1.0 / d, rtol=1e-6)

    dinv = cp.asnumpy(_l1_dinv(a32)).astype(np.float64)
    rho = np.max(np.abs(np.linalg.eigvals(dinv[:, None] * dense)))
    assert rho <= 1.0 + 1e-6, f"rho(D^-1 A) = {rho} breaks the smoother interval's upper bound"


def test_solve_grounded_matches_dense_solve(cp, cube_subject):
    """The mixed-precision PCG must reproduce a dense fp64 solve of the reduced system."""
    from cunibs.fem.solve import solve_grounded

    solver = cube_subject.context.solver
    a_red = solver.matrix()
    rng = np.random.default_rng(0)
    b = cp.asarray(rng.standard_normal(solver.n))

    v, _ = solve_grounded(solver, b)
    assert float(v[int(np.argmin(cp.asnumpy(cube_subject.mesh.nodes_mm)[:, 2]))]) == 0.0

    x_ref = np.linalg.solve(
        cp.asnumpy(a_red.toarray()), cp.asnumpy(b[solver.idx]).astype(np.float64)
    )
    # This mesh has no level to coarsen, so the V-cycle is the dense coarse inverse and one step
    # lands far inside the tolerance.
    got = cp.asnumpy(v[solver.idx])
    assert np.linalg.norm(got - x_ref) / np.linalg.norm(x_ref) <= 1e-6


@pytest.mark.parametrize("n_entries", [-1, 1])
def test_solve_grounded_rejects_a_right_hand_side_of_the_wrong_length(
    cp, cube_subject, n_entries
):
    """Indexing with the grounded row map wraps on the device, so a short b would solve silently."""
    from cunibs.fem.solve import solve_grounded

    solver = cube_subject.context.solver
    with pytest.raises(ValueError, match="one entry per mesh node"):
        solve_grounded(solver, cp.ones(solver.n + n_entries))


def test_vcycle_solves_every_block_width_to_the_dense_answer(cp, two_region_mesh):
    """Every compiled block width, through a V-cycle that smooths, reaches the dense solve.

    A degree-d Chebyshev sweep is d out-of-place writes alternating between the level's two work
    buffers, so the degree's parity decides which buffer the result lands in and which one the
    next stage reads; every step from the second on also writes the buffer it reads x_prev from.
    The aliasing between a step's output and its x_prev is per-column, so a K-wide bug can leave
    some columns exact and others NaN at one width only. Get any of that wrong and the cycle
    silently returns a corrupted correction, which shows up here as a wrong answer or a blown
    iteration count rather than as a crash.
    """
    from cunibs.fem import build_context
    from cunibs.fem.solve import BLOCK_SIZES, MAX_BLOCK, AggregationParams, build_native_vcycle

    solver = build_context(two_region_mesh).solver
    # The mesh is small enough for production to solve it densely, which runs no smoother, so the
    # hierarchy here coarsens regardless of size.
    a = solver.matrix()
    precond = build_native_vcycle(
        a.indptr, a.indices, a.data.astype(cp.float32), AggregationParams(dense_rows=0)
    )
    assert precond.n_levels() >= 1
    n = int(solver.idx.shape[0])
    b = np.random.default_rng(0).standard_normal((n, MAX_BLOCK))
    x_ref = np.linalg.solve(cp.asnumpy(a.toarray()), b)
    tolerance = 1e-9
    stream = cp.cuda.get_current_stream().ptr

    widest = None
    for k in reversed(BLOCK_SIZES):
        B = cp.ascontiguousarray(cp.asarray(b[:, :k]))
        X = cp.empty_like(B)
        iters, _, _ = solver.pcg.solve_mixed_block(
            precond, B, X, tolerance, solver.max_iters, stream
        )
        assert iters <= 20, f"k={k}: {iters} iterations"
        X = cp.asnumpy(X)
        widest = X if widest is None else widest
        for c in range(k):
            err = np.linalg.norm(X[:, c] - x_ref[:, c]) / np.linalg.norm(x_ref[:, c])
            assert err <= 1e-8, f"k={k}, column {c}"
            np.testing.assert_array_equal(X[:, c], widest[:, c], err_msg=f"k={k}, column {c}")


def test_solve_placement_is_linear_in_didt(cp, cube_subject, synthetic_coil):
    from cunibs.fem import solve_placement

    ctx = cube_subject.context
    args = (
        synthetic_coil.positions_m,
        synthetic_coil.moments,
        [50, 50, 100],
        [50, 100, 100],
        4.0,
    )
    one = solve_placement(ctx, *args, 1e6)
    two = solve_placement(ctx, *args, 2e6)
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
    from cunibs.fem import coil_dadt_at_nodes, solve_placement

    ctx = cube_subject.context
    coil_pos = np.array([[-0.02, 0, 0], [0.02, 0, 0]])
    coil_mom = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    out = solve_placement(ctx, coil_pos, coil_mom, [50, 50, 100], [50, 100, 100], 4.0, 1e6)
    v = cp.asnumpy(out["v"])
    g = cp.asnumpy(ctx.g).astype(np.float64)
    tet_nodes = cp.asnumpy(ctx.tet_nodes)
    dadt_nodes = coil_dadt_at_nodes(coil_pos, coil_mom, out["transform"], 1e6, ctx.nodes_mm)
    dadt = cp.asnumpy(dadt_nodes).astype(np.float64)[tet_nodes].mean(axis=1)
    grad_v = np.einsum("ei,eik->ek", v[tet_nodes], g)
    e_ref = -grad_v - dadt
    np.testing.assert_allclose(
        cp.asnumpy(out["E"]), e_ref, rtol=1e-5, atol=1e-5 * np.abs(e_ref).max()
    )
    np.testing.assert_allclose(
        cp.asnumpy(out["magnE"]), np.linalg.norm(e_ref, axis=1), rtol=1e-5
    )


def test_csr_matmul_is_the_product_and_repeats_bitwise(cp):
    """The basis products must not take their bits from a run-time choice of algorithm."""
    import cupyx.scipy.sparse as csp

    from cunibs.fem.assembly import csr_matmul

    rng = np.random.default_rng(0)
    a = csp.random(4000, 4000, density=0.004, format="csr", dtype=cp.float64, random_state=1)
    x = cp.asarray(rng.standard_normal((4000, 8)))
    y = csr_matmul(a, x)
    np.testing.assert_allclose(cp.asnumpy(y), cp.asnumpy(a @ x), rtol=1e-12, atol=1e-12)
    for _ in range(3):
        np.testing.assert_array_equal(cp.asnumpy(csr_matmul(a, x)), cp.asnumpy(y))


def _with_a_detached_tetrahedron(mesh):
    from cunibs.mesh import HeadMesh

    far = mesh.nodes_mm.max(axis=0) + 500.0
    extra = far + np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10.0]])
    n = mesh.nodes_mm.shape[0]
    return HeadMesh(
        np.concatenate([mesh.nodes_mm, extra]),
        np.concatenate([mesh.tet_nodes, np.arange(n, n + 4, dtype=np.int32)[None]]),
        np.concatenate([mesh.tet_tags, mesh.tet_tags[:1]]),
        mesh.surf_tris,
        mesh.surf_tags,
    )


@pytest.mark.realmesh
def test_a_disconnected_mesh_raises_and_says_why(patch_mesh, patch_placement, d70_coil):
    from cunibs import Subject
    from cunibs.fem.solve import SolverConvergenceError

    with Subject(_with_a_detached_tetrahedron(patch_mesh)) as subject:
        with pytest.raises(SolverConvergenceError, match="not connected to the rest"):
            subject.simulate(d70_coil, patch_placement)
        with pytest.raises(SolverConvergenceError, match="not connected to the rest"):
            subject.prepare_sweep(d70_coil, 4)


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
    with pytest.raises(ValueError, match="outside the"):
        HeadMesh(*arrays.values())
