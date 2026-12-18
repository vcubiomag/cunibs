"""Direct unit tests for the native ``cunibs.solver`` kernels.

Every kernel here is otherwise reached only through a full solve, where a wrong answer only shows
up if it is large enough to move a field norm. These call each binding on the arrays a built
context holds and compare against a NumPy transcription of the kernel's own documented formula, so
an indexing or scaling error is caught at the kernel rather than at the pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def mesh_arrays(refined_cube_subject):
    """A built context's connectivity and element data, with random fields over its mesh."""
    import cupy as cp

    ctx = refined_cube_subject.context
    n_tet, n_nodes = int(ctx.tet_nodes.shape[0]), ctx.n_nodes
    rng = np.random.default_rng(0)
    return {
        "tet_nodes": cp.asnumpy(ctx.tet_nodes),
        "ptr": cp.asnumpy(ctx.node2corner_ptr),
        "idx": cp.asnumpy(ctx.node2corner_idx),
        "g": cp.asnumpy(ctx.g),
        "neg_vc": cp.asnumpy(ctx.neg_vc),
        "dadt_elm": rng.standard_normal((n_tet, 3)).astype(np.float32),
        "v": rng.standard_normal(n_nodes),
    }


@pytest.fixture
def dev(cp, mesh_arrays):
    return {k: cp.ascontiguousarray(cp.asarray(v)) for k, v in mesh_arrays.items()}


@pytest.fixture
def stream(cp):
    return cp.cuda.get_current_stream().ptr


def _sizes(mesh_arrays):
    """``(n_tet, n_nodes)`` of the fixture mesh."""
    return mesh_arrays["tet_nodes"].shape[0], mesh_arrays["v"].shape[0]


def test_dadt_node_to_element_averages_the_four_corners(cp, dev, mesh_arrays, stream):
    """dadt_elm[e] = ¼ Σᵢ dadt_nodes[tet_nodes[e,i]]."""
    from cunibs.solver import dadt_node_to_element

    n_tet, n_nodes = _sizes(mesh_arrays)
    rng = np.random.default_rng(1)
    dadt_nodes = rng.standard_normal((n_nodes, 3)).astype(np.float32)
    out = cp.empty((n_tet, 3), dtype=cp.float32)
    dadt_node_to_element(cp.asarray(dadt_nodes), dev["tet_nodes"], out, stream)

    expected = dadt_nodes[mesh_arrays["tet_nodes"]].mean(axis=1)
    np.testing.assert_allclose(cp.asnumpy(out), expected, rtol=1e-6)


def rhs_reference(mesh_arrays, wg=None):
    """b[node] = Σ_{corners c of node} dot(dadt_elm[c>>2], wg[c]), with wg = g·neg_vc."""
    tet_nodes = mesh_arrays["tet_nodes"]
    corner_g = (
        mesh_arrays["g"] * mesh_arrays["neg_vc"][:, None, None] if wg is None else wg
    ).reshape(-1, 3)
    dadt_per_corner = np.repeat(mesh_arrays["dadt_elm"], 4, axis=0)
    q = (dadt_per_corner.astype(np.float64) * corner_g.astype(np.float64)).sum(axis=1)
    b = np.zeros(_sizes(mesh_arrays)[1])
    np.add.at(b, tet_nodes.ravel(), q)
    return b


def _rhs_assemble(cp, dev, dadt_elm, stream, part=None, n_parts=1):
    """The per-element assembly the UQ draws use: one right-hand side per part of the mesh."""
    from cunibs.solver import rhs_assemble_parts

    n_tet = int(dev["tet_nodes"].shape[0])
    b = cp.empty((n_parts, int(dev["v"].shape[0])), dtype=cp.float32)
    part = cp.zeros(n_tet, dtype=cp.int8) if part is None else part
    rhs_assemble_parts(
        dadt_elm, dev["g"], dev["neg_vc"], part, dev["ptr"], dev["idx"], b, stream
    )
    return b


def test_rhs_assemble_parts_matches_numpy(cp, dev, mesh_arrays, stream):
    """Each part's right-hand side is the assembly over that part's elements alone."""
    n_tet, _ = _sizes(mesh_arrays)
    part = np.random.default_rng(2).integers(0, 3, n_tet).astype(np.int8)
    b = cp.asnumpy(_rhs_assemble(cp, dev, dev["dadt_elm"], stream, cp.asarray(part), 3))
    wg = mesh_arrays["g"] * mesh_arrays["neg_vc"][:, None, None]
    for q in range(3):
        ref = rhs_reference(mesh_arrays, wg * (part == q)[:, None, None])
        np.testing.assert_allclose(b[q], ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())
    whole = cp.asnumpy(_rhs_assemble(cp, dev, dev["dadt_elm"], stream))[0]
    ref = rhs_reference(mesh_arrays)
    np.testing.assert_allclose(whole, ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


def test_rhs_operator_matches_the_element_assembly(
    cp, refined_cube_subject, dev, mesh_arrays, stream
):
    """B a must equal the per-element assembly fed the element average of the same nodal field."""
    from cunibs.solver import dadt_node_to_element, rhs_operator_apply

    ctx = refined_cube_subject.context
    n_tet, n_nodes = _sizes(mesh_arrays)
    rng = np.random.default_rng(4)
    nodal = cp.asarray(rng.standard_normal((n_nodes, 3)).astype(np.float32))

    b = cp.empty((n_nodes, 1), dtype=cp.float32)
    rhs_operator_apply(ctx.rhs_indptr, ctx.rhs_op, nodal.reshape(n_nodes, 1, 3), b, stream)

    elm = cp.empty((n_tet, 3), dtype=cp.float32)
    dadt_node_to_element(nodal, dev["tet_nodes"], elm, stream)
    by_element = cp.asnumpy(_rhs_assemble(cp, dev, elm, stream)[0])
    np.testing.assert_allclose(
        cp.asnumpy(b[:, 0]), by_element, rtol=1e-5, atol=1e-6 * np.abs(by_element).max()
    )


def test_reconstruct_e_nodal_block_skips_an_output_without_moving_the_other(
    cp, dev, mesh_arrays, stream
):
    from cunibs.solver import reconstruct_e_nodal_block

    n_tet, n_nodes = _sizes(mesh_arrays)
    k = 4
    rng = np.random.default_rng(4)
    v_block = cp.ascontiguousarray(cp.asarray(rng.standard_normal((n_nodes, k))))
    nodal = cp.asarray(rng.standard_normal((n_nodes, k, 3)).astype(np.float32))
    es = [cp.empty((n_tet, 3), dtype=cp.float32) for _ in range(k)]
    magns = [cp.empty(n_tet, dtype=cp.float32) for _ in range(k)]
    reconstruct_e_nodal_block(v_block, dev["tet_nodes"], dev["g"], nodal, es, magns, stream)

    magn_only = [cp.full(n_tet, cp.nan, dtype=cp.float32) for _ in range(k)]
    reconstruct_e_nodal_block(v_block, dev["tet_nodes"], dev["g"], nodal, [], magn_only, stream)
    e_only = [cp.full((n_tet, 3), cp.nan, dtype=cp.float32) for _ in range(k)]
    reconstruct_e_nodal_block(v_block, dev["tet_nodes"], dev["g"], nodal, e_only, [], stream)
    for c in range(k):
        np.testing.assert_array_equal(cp.asnumpy(magn_only[c]), cp.asnumpy(magns[c]))
        np.testing.assert_array_equal(cp.asnumpy(e_only[c]), cp.asnumpy(es[c]))


def _p1_grad_reference(v, tet_nodes, g):
    """Σᵢ v_i g_i taken as Σ_{i≥1} (v_i − v_0) g_i, which P1 gradients summing to zero allow.

    The kernels use this form, and comparing against the direct sum would charge them the
    |v| |g| ε that the fp32 g's rounding leaves in it.
    """
    vt = v[tet_nodes]
    return np.einsum("ei,eik->ek", vt[:, 1:] - vt[:, :1], g[:, 1:].astype(np.float64))


def _node_weight_reference(mesh_arrays, values, roi, alpha, direction):
    """¼ Σ_{e∋n} w_e with w_e = (−neg_vc[e]) · Σᵢ values[tet_nodes[e,i]]·g[e,i,:] − α_e ê."""
    grad = _p1_grad_reference(values, mesh_arrays["tet_nodes"], mesh_arrays["g"])
    w_e = -mesh_arrays["neg_vc"].astype(np.float64)[:, None] * grad
    w_e[roi] -= np.asarray(alpha)[:, None] * np.asarray(direction)[None, :]
    expected = np.zeros((_sizes(mesh_arrays)[1], 3))
    np.add.at(expected, mesh_arrays["tet_nodes"].ravel(), np.repeat(w_e, 4, axis=0))
    return 0.25 * expected


def test_node_weight_matches_numpy(cp, refined_cube_subject, dev, mesh_arrays, stream):
    """The adjoint's nodal weights, over the sorted ROI and weights a reciprocity build passes."""
    from cunibs.solver import node_weight

    target = refined_cube_subject.roi([50.0, 50.0, 50.0], radius_mm=25.0)
    order = cp.argsort(target.elem_idx)
    roi = cp.ascontiguousarray(target.elem_idx[order], dtype=cp.int32)
    alpha = cp.ascontiguousarray(target.weights[order], dtype=cp.float64)
    direction = (0.6, -0.8, 0.0)

    node_w = cp.empty((_sizes(mesh_arrays)[1], 3), dtype=cp.float64)
    node_weight(
        dev["v"], dev["tet_nodes"], dev["g"], dev["neg_vc"], dev["ptr"], dev["idx"], roi, alpha,
        list(direction), node_w, stream,
    )  # fmt: skip
    expected = _node_weight_reference(
        mesh_arrays, mesh_arrays["v"], cp.asnumpy(roi), cp.asnumpy(alpha), direction
    )
    np.testing.assert_allclose(
        cp.asnumpy(node_w), expected, rtol=1e-9, atol=1e-12 * np.abs(expected).max()
    )


@pytest.mark.parametrize("planar", [False, True])
def test_dadt_block_matches_analytic_dipoles(cp, planar):
    """dA/dt against the closed form, for every placement of a block.

    Moments sharing one direction take the four-accumulator path, so both paths are checked.
    """
    from cunibs.fem import coil_dadt_block

    rng = np.random.default_rng(7)
    s = rng.uniform(-0.05, 0.05, size=(16, 3))
    if planar:
        m = rng.standard_normal((16, 1)) * np.array([0.3, -0.4, 0.866])
    else:
        m = rng.standard_normal((16, 3))
    r_mm = rng.uniform(100.0, 200.0, size=(40, 3))  # kept well away from the sources
    didt = 1e6
    angles = (0.0, 0.7, 2.1)
    tf = np.zeros((len(angles), 4, 4))
    for i, a in enumerate(angles):
        tf[i, :3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        tf[i, :3, 3] = [5.0 * i, -3.0, 2.0]
        tf[i, 3, 3] = 1.0

    got = cp.asnumpy(coil_dadt_block(s, m, tf, didt, cp.asarray(r_mm)))
    for i in range(len(angles)):
        si = s @ tf[i, :3, :3].T + tf[i, :3, 3] * 1e-3
        mi = m @ tf[i, :3, :3].T
        diff = r_mm[:, None, :] * 1e-3 - si[None, :, :]
        dist3 = np.linalg.norm(diff, axis=2)[:, :, None] ** 3
        ref = didt * 1e-7 * (np.cross(mi[None, :, :], diff) / dist3).sum(axis=1)
        assert np.linalg.norm(got[:, i] - ref) / np.linalg.norm(ref) <= 1e-5


@pytest.mark.realmesh
def test_native_aggregation_is_a_valid_partition(cp, patch_subject):
    """Every level must map fine rows onto [0, n_coarse) with no empty aggregate.

    An empty aggregate would give P a zero column, making the coarse Galerkin operator
    singular and the dense coarse inverse meaningless.
    """
    from cunibs.fem.solve import aggregation_levels

    a = patch_subject.context.solver.matrix()
    levels, _ = aggregation_levels(a.indptr, a.indices, a.data.astype(cp.float32))
    assert levels, "the patch should coarsen at least once"

    for i, level in enumerate(levels):
        agg = cp.asnumpy(level.aggregates)
        assert agg.min() >= 0, f"level {i} has a negative aggregate id"
        assert agg.max() < level.n_coarse, f"level {i} exceeds the declared coarse size"
        assert np.unique(agg).size == level.n_coarse, f"level {i} has an empty aggregate"


def test_a_launch_names_the_most_rows_its_grid_takes(cp, stream):
    """Transforms and frames ride a grid axis the device caps at 65535 blocks."""
    from cunibs.fem import coil_dadt_block
    from cunibs.solver import casing_clearance

    k = 65536
    one = np.ones((1, 3))
    frames = cp.broadcast_to(cp.eye(4, dtype=cp.float64), (k, 4, 4)).copy()
    with pytest.raises(ValueError, match="at most 65535 transforms"):
        coil_dadt_block(one, one, frames, 1e6, cp.asarray(one))
    tri = cp.zeros((1, 3, 3), dtype=cp.float32)
    with pytest.raises(ValueError, match="at most 65535 frames"):
        casing_clearance(
            frames,
            tri,
            tri,
            cp.zeros((1, 3), dtype=cp.float32),
            cp.zeros(2, dtype=cp.int32),
            cp.zeros(1, dtype=cp.int32),
            cp.zeros((1, 4), dtype=cp.float32),
            [0.0, 0.0, 0.0],
            1.0,
            [1, 1, 1],
            1.0,
            None,
            cp.empty((k, 1, 4), dtype=cp.float32),
            stream,
        )


def test_native_call_ignores_an_error_left_by_a_failed_allocation(
    cp, cube_subject, synthetic_coil, cube_pose
):
    """A failed allocation sets the last CUDA error, which is not the next launch's failure.

    A sweep that runs out of memory retries narrower straight after the failed allocation.
    """
    with pytest.raises(MemoryError):
        cp.empty(1 << 46, dtype=cp.uint8)
    pose = cube_pose([50.0, 50.0, 100.0], [50.0, 100.0, 100.0])
    assert cube_subject.simulate(synthetic_coil, pose).peak_magnE() > 0


def _fan_mesh(n_fan):
    """A centre node joined to a ring of ``n_fan`` triangles, so its valence is ``n_fan``.

    An analytic sphere mesh fills its core with exactly this fan, which is why the shape has to
    work rather than merely not crash. The centre's segment is four candidates per incident
    tetrahedron.
    """
    angle = np.linspace(0.0, 2.0 * np.pi, n_fan + 1)[:-1]
    ring = np.stack([np.cos(angle), np.sin(angle), np.zeros(n_fan)], axis=1)
    nodes = np.vstack([[0.0, 0.0, 0.0], ring, [0.0, 0.0, 1.0]])
    apex = len(nodes) - 1
    tets = [[0, apex, 1 + i, 1 + ((i + 1) % n_fan)] for i in range(n_fan)]
    return nodes, np.array(tets, dtype=np.int32)


def _expected_pattern(n_nodes, tets):
    """The same CSR by a different route: every (corner, corner) pair of every tetrahedron.

    Written without a per-node scan of the mesh so the widest fixtures below stay quick: the
    obvious ``tets[np.any(tets == n)]`` loop is quadratic and dominates their runtime.
    """
    owner = np.repeat(tets, 4, axis=1).reshape(-1)
    other = np.tile(tets, (1, 4)).reshape(-1)
    pairs = np.unique(owner.astype(np.int64) * n_nodes + other)
    rows, cols = np.divmod(pairs, n_nodes)
    counts = np.bincount(rows, minlength=n_nodes)
    return np.concatenate([[0], np.cumsum(counts)]), cols.astype(np.int32)


def _assert_pattern_matches_numpy(cp, nodes, tets):
    """Build the stiffness pattern on the device and return the mesh's widest segment."""
    from cunibs.fem.assembly import build_node2corner, stiffness_pattern

    d_tets = cp.asarray(tets)
    ptr, idx = build_node2corner(d_tets, len(nodes))
    a = stiffness_pattern(d_tets, len(nodes), ptr, idx)
    want_ptr, want_idx = _expected_pattern(len(nodes), tets)
    np.testing.assert_array_equal(cp.asnumpy(a.indptr), want_ptr)
    np.testing.assert_array_equal(cp.asnumpy(a.indices), want_idx)
    return int(cp.diff(ptr).max()) * 4


# The patch mesh's widest segment is 280 candidates, so only these fans reach the wider classes.
# 400 is 1600 candidates, past the common pad but still sorted in shared memory. 20480 is the centre
# of the finest analytic sphere: its 81920 candidates outgrow the shared memory of any GPU's block,
# so it takes the global-memory class whatever the pads are.
_FAN_SIZES = [400, 20480]


@pytest.mark.parametrize("n_fan", _FAN_SIZES)
def test_pattern_builds_segments_of_any_width(cp, n_fan):
    """Node valence is not capped: a segment of any width builds the row a numpy scan gives."""
    nodes, tets = _fan_mesh(n_fan)
    assert _assert_pattern_matches_numpy(cp, nodes, tets) == 4 * n_fan


def test_patch_csr_builds_a_wide_segment(cp):
    """The patch gather reaches the same sort through a different gather, so it needs its own
    segments past the shared-memory class.

    On a fan every patch is wide: the centre's first ring is the whole mesh, and every ring node's
    ring is too small to keep and grows through the centre's and the apex's.
    """
    from cunibs.fem.assembly import build_node2corner, incident_node_csr
    from cunibs.solver import count_patch_csr, fill_patch_csr

    nodes, tets = _fan_mesh(5000)
    d_tets = cp.asarray(tets)
    r1_ptr, r1_idx = incident_node_csr(d_tets, *build_node2corner(d_tets, len(nodes)))
    # A one-tissue mesh has one slot per node, so each first-ring entry is its own node's slot.
    neighbour = r1_idx
    min_nodes = 16

    stream = cp.cuda.get_current_stream().ptr
    out_ptr = cp.empty(len(nodes) + 1, dtype=cp.int32)
    nnz = count_patch_csr(r1_ptr, r1_idx, neighbour, min_nodes, out_ptr, stream)
    out_idx = cp.empty(nnz, dtype=cp.int32)
    fill_patch_csr(r1_ptr, r1_idx, neighbour, min_nodes, out_ptr, out_idx, stream)

    ptr, idx = cp.asnumpy(r1_ptr), cp.asnumpy(r1_idx)
    rings = [idx[ptr[s] : ptr[s + 1]] for s in range(len(nodes))]
    expected = [
        ring if ring.size >= min_nodes else np.unique(np.concatenate([rings[n] for n in ring]))
        for ring in rings
    ]
    assert min(e.size for e in expected) > 5000
    np.testing.assert_array_equal(
        cp.asnumpy(out_ptr), np.concatenate([[0], np.cumsum([e.size for e in expected])])
    )
    np.testing.assert_array_equal(cp.asnumpy(out_idx), np.concatenate(expected))


def _smoothed_skin_normals(nodes_mm, tris, *, rounds=2):
    """NumPy transcription of skin.cu.

    Area-weighted face normals are summed at each node and gathered back per face, ``rounds``
    times; the node vectors are then normalised and each triangle takes its three, normalised.
    """
    local, faces = np.unique(tris, return_inverse=True)
    faces = faces.reshape(-1, 3)
    coords = nodes_mm[local]

    side_a = coords[faces[:, 1]] - coords[faces[:, 0]]
    side_b = coords[faces[:, 2]] - coords[faces[:, 0]]
    normals = np.cross(side_a, side_b)

    node_vec = np.zeros((local.shape[0], 3))
    for _ in range(rounds):
        for i in range(3):
            node_vec[:, i] = np.bincount(
                faces.reshape(-1), np.repeat(normals[:, i], 3), local.shape[0]
            )
        normals = np.sum(node_vec[faces], axis=1)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
    node_vec /= np.linalg.norm(node_vec, axis=1)[:, None]

    tri = np.sum(node_vec[faces], axis=1)
    return tri / np.linalg.norm(tri, axis=1)[:, None]


@pytest.mark.realmesh
def test_skin_normals_match_a_numpy_transcription(patch_mesh, patch_skin_normals):
    """The whole smoothing chain against a transcription of it, on a real surface.

    Not bitwise: the kernel sums each node's faces in node2corner order and ``bincount`` sums them
    in triangle order, which lands a third of the components one ulp apart. The tolerance is a few
    ulp, tight enough that a wrong corner, weighting, or round count is nowhere near it: one
    smoothing round instead of two moves this surface by more than 1e-3.
    """
    expected = _smoothed_skin_normals(patch_mesh.nodes_mm, patch_mesh.skin_tris)
    np.testing.assert_allclose(patch_skin_normals, expected, rtol=1e-13, atol=1e-15)

    one_round = _smoothed_skin_normals(patch_mesh.nodes_mm, patch_mesh.skin_tris, rounds=1)
    assert np.abs(one_round - expected).max() > 1e-3


def test_skin_normals_on_an_empty_surface(cube_mesh):
    """A mesh with no skin triangles builds with no normals rather than launching anything."""
    from cunibs.fem import build_context
    from cunibs.mesh import HeadMesh

    skinless = HeadMesh(
        cube_mesh.nodes_mm,
        cube_mesh.tet_nodes,
        cube_mesh.tet_tags,
        np.empty((0, 3), dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )
    assert build_context(skinless).skin_tri_normals.shape == (0, 3)


def test_tet_lowest_node_matches_a_numpy_gather(cp, refined_cube_mesh):
    """The Morton sort key: the smallest permuted node index over a tetrahedron's four nodes."""
    from cunibs.solver import tet_lowest_node

    tets = refined_cube_mesh.tet_nodes
    inverse = np.random.default_rng(3).permutation(refined_cube_mesh.n_nodes).astype(np.int32)

    lowest = cp.empty(tets.shape[0], dtype=cp.int32)
    tet_lowest_node(
        cp.asarray(inverse), cp.asarray(tets), lowest, cp.cuda.get_current_stream().ptr
    )
    np.testing.assert_array_equal(cp.asnumpy(lowest), inverse[tets].min(axis=1))


@pytest.mark.parametrize("tolerance", [float("nan"), -1e-6])
def test_solve_grounded_rejects_a_tolerance_it_cannot_stop_on(cp, cube_subject, tolerance):
    from cunibs.fem import solve_grounded

    solver = cube_subject.context.solver
    with pytest.raises(ValueError, match="tolerance must be"):
        solve_grounded(solver, cp.zeros(solver.n), tolerance=tolerance)
