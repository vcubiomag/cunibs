"""Patch-recovery post-processing: the operator and its invariants.

The oracle for ``"spr_global"`` is a NumPy transcription of SimNIBS's ``elm_data2node_data``,
written in its absolute-coordinate basis rather than the centred-and-scaled one the kernel uses.
The two are the same fit under an affine change of basis, so agreeing to fp32 roundoff is what
shows the reparameterisation is sound.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _numpy_spr(nodes, tets, tags, values, slot_node, slot_tag, on_boundary):
    """SimNIBS's recovery at each slot, transcribed: a linear fit over the slot's patch, or their
    volume average on the boundary.

    With ``slot_tag`` None a slot is a node, and every incident tetrahedron is in its patch. For
    the tissue-restricted path, which SimNIBS reaches by cropping to one tag before recovering, the
    patch is the slot's own tissue's tetrahedra alone.
    """
    bary = nodes[tets].mean(axis=1)
    vol = np.abs(np.linalg.det(nodes[tets][:, 1:] - nodes[tets][:, :1])) / 6.0
    incident: list[list[int]] = [[] for _ in nodes]
    for e, tet in enumerate(tets):
        for node in tet:
            incident[node].append(e)

    out = np.zeros((slot_node.size, 3))
    for s, node in enumerate(slot_node):
        patch = np.array(incident[node])
        if slot_tag is not None:
            patch = patch[tags[patch] == slot_tag[s]]
        if on_boundary[s] or patch.size < 4:
            out[s] = (values[patch] * vol[patch, None]).sum(0) / vol[patch].sum()
            continue
        design = np.hstack([np.ones((patch.size, 1)), bary[patch]])
        coef = np.linalg.solve(design.T @ design, design.T @ values[patch])
        out[s] = np.hstack([[1.0], nodes[node]]) @ coef
    return out


def _evaluate(cp, ctx, op, *, v=None, dadt=None):
    """One column's field under ``op``, at the slots and in the elements. With no potential the raw
    field an SPR operator recovers from is minus each element's mean nodal ``dadt``."""
    from cunibs.fem import evaluate_field

    n = ctx.n_nodes
    v = np.zeros(n) if v is None else v
    dadt = np.zeros((n, 3)) if dadt is None else dadt
    out = evaluate_field(
        ctx,
        cp.asarray(v, dtype=cp.float64).reshape(n, 1),
        cp.asarray(dadt, dtype=cp.float32).reshape(n, 1, 3),
        op,
    )
    return cp.asnumpy(out.E_slots[0]), cp.asnumpy(out.E[0])


@pytest.fixture(scope="module")
def cube_op(refined_cube_mesh):
    from cunibs.fem import build_context, ensure_recovery

    ctx = build_context(refined_cube_mesh)
    return ctx, ensure_recovery(ctx, "spr_global")


def test_outer_boundary_matches_a_face_count(cp, refined_cube_mesh, boundary_faces):
    """The boundary set is a set, so it must be exact rather than merely well-ordered."""
    from cunibs.fem import build_context, outer_boundary_nodes

    ctx = build_context(refined_cube_mesh)
    mesh = ctx.mesh
    got = cp.asnumpy(outer_boundary_nodes(ctx))
    expected = np.zeros(mesh.n_nodes, dtype=bool)
    expected[np.unique(boundary_faces(mesh.tet_nodes))] = True
    np.testing.assert_array_equal(got, expected)
    assert 0 < expected.sum() < mesh.n_nodes, "fixture must have both kinds of node"


def test_recovery_reproduces_a_linear_field(cp, cube_op):
    """A linear field is in the fit space, so an interior patch must return it exactly.

    Checked at the nodes and again after sampling back at the barycentres. Boundary nodes take a
    volume-weighted average, which is deliberately not linear-exact, so the element check is
    restricted to tetrahedra all of whose corners are interior.
    """
    from cunibs.fem import outer_boundary_nodes

    ctx, op = cube_op
    nodes, tets = ctx.mesh.nodes_mm, ctx.mesh.tet_nodes
    rng = np.random.default_rng(0)
    offset, slope = rng.normal(size=3), rng.normal(size=(3, 3))
    exact = offset + nodes @ slope.T
    at_bary = exact[tets].mean(axis=1)
    atol = 1e-5 * np.abs(at_bary).max()

    slots, elements = _evaluate(cp, ctx, op, dadt=-exact)
    interior = ~cp.asnumpy(outer_boundary_nodes(ctx))
    inner_tet = interior[tets].all(axis=1)
    assert interior.sum() and inner_tet.sum()
    np.testing.assert_allclose(slots[interior], exact[interior], atol=atol)
    np.testing.assert_allclose(elements[inner_tet], at_bary[inner_tet], atol=atol)


def test_operator_build_is_bit_reproducible(cp, refined_cube_mesh):
    from cunibs.fem import build_context, ensure_recovery

    first = cp.asnumpy(ensure_recovery(build_context(refined_cube_mesh), "spr_global").w)
    for _ in range(2):
        again = cp.asnumpy(ensure_recovery(build_context(refined_cube_mesh), "spr_global").w)
        np.testing.assert_array_equal(first, again)


def test_unknown_mode_and_nodal_without_recovery_are_rejected(
    refined_cube_subject, figure8_coil, cube_pose
):
    placement = cube_pose([50.0, 50.0, 130.0], [50.0, 100.0, 130.0])
    with pytest.raises(ValueError, match="Unknown recovery"):
        refined_cube_subject.simulate(figure8_coil, placement, 1e6, recovery="nope")
    with pytest.raises(ValueError, match="Unknown recovery"):
        refined_cube_subject.simulate(figure8_coil, placement, 1e6, recovery="spr-tissue")
    with pytest.raises(ValueError, match="nodal=True needs a recovery"):
        refined_cube_subject.simulate(figure8_coil, placement, 1e6, nodal=True, recovery="raw")


def test_tier2_rejects_a_mode_name(refined_cube_mesh):
    """The FEM layer takes the built operator, so a mode string is a type error, not a build."""
    from cunibs.fem import build_context, solve_placements_block

    ctx = build_context(refined_cube_mesh)
    dipole = [[0.0, 0.0, 0.5]], [[0.0, 0.0, 1.0]]
    with pytest.raises(TypeError, match="ensure_recovery"):
        solve_placements_block(
            ctx,
            *dipole,
            np.eye(4)[None],
            1e6,
            recovery="harmonic",  # ty:ignore[invalid-argument-type]
        )


def _gray_matter_nodes(mesh):
    touched = np.zeros(mesh.n_nodes, dtype=bool)
    touched[mesh.tet_nodes[mesh.tet_tags == 2]] = True
    return touched


@pytest.mark.realmesh
def test_nodal_field_masks_to_the_region(patch_subject, d70_coil, patch_placement):
    result = patch_subject.simulate(
        d70_coil, patch_placement, 1e6, magnitude=True, nodal=True, recovery="spr_global"
    )
    everywhere = result.nodal_field("all")
    gray = result.nodal_field("gray_matter")
    assert not np.isnan(everywhere).any()
    touched = _gray_matter_nodes(patch_subject.mesh)
    assert touched.any() and not touched.all()
    assert np.isnan(gray[~touched]).all()
    np.testing.assert_array_equal(gray[touched], everywhere[touched])


@pytest.mark.realmesh
@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue", "harmonic"])
def test_nodal_field_is_per_node_for_every_mode(patch_subject, d70_coil, patch_placement, mode):
    """The tissue-slot modes carry more slots than nodes; nodal_field still answers per node."""
    n_nodes = patch_subject.mesh.n_nodes
    result = patch_subject.simulate(
        d70_coil, patch_placement, 1e6, magnitude=True, nodal=True, recovery=mode
    )
    if mode != "spr_global":
        assert result.E_slots.shape[0] > n_nodes
    gray = result.nodal_field("gray_matter")
    assert gray.shape == (n_nodes, 3)
    np.testing.assert_array_equal(~np.isnan(gray[:, 0]), _gray_matter_nodes(patch_subject.mesh))


@pytest.mark.realmesh
def test_nodal_field_keeps_the_jump_across_a_tissue_boundary(
    patch_subject, d70_coil, patch_placement
):
    """A tissue-restricted mode is two-valued at a boundary, and each side reads its own slot."""
    result = patch_subject.simulate(
        d70_coil, patch_placement, 1e6, magnitude=True, nodal=True, recovery="harmonic"
    )
    gray = result.nodal_field("gray_matter")
    csf = result.nodal_field("csf")
    both = ~np.isnan(gray[:, 0]) & ~np.isnan(csf[:, 0])
    assert both.any(), "no node carries both a gray-matter and a CSF slot"
    # Two-valued at the jump: were the slots collapsed to one value per node these would match.
    assert not np.allclose(gray[both], csf[both])

    # And each side really is its own slot's value.
    from cunibs.metrics import region_tag

    pick = result.slot_tag == region_tag("gray_matter")
    np.testing.assert_array_equal(gray[result.slot_node[pick]], result.E_slots[pick])


@pytest.mark.realmesh
def test_nodal_field_rejects_all_for_two_valued_modes(patch_subject, d70_coil, patch_placement):
    """'all' has no single value at a boundary node, so it is refused rather than guessed."""
    result = patch_subject.simulate(
        d70_coil, patch_placement, 1e6, magnitude=True, nodal=True, recovery="harmonic"
    )
    with pytest.raises(ValueError, match="one value per tissue"):
        result.nodal_field("all")
    # The default region is gray matter, so the common call needs no argument.
    np.testing.assert_array_equal(result.nodal_field(), result.nodal_field("gray_matter"))


@pytest.mark.realmesh
@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue", "harmonic"])
def test_recovered_field_is_reproducible_and_block_width_invariant(
    patch_subject, d70_coil, patch_top_mm, mode, block_width
):
    """Eight placements that differ, since a width past the sweep's length changes no chunk."""
    from cunibs.placement import scalp_normal_poses

    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    handles = patch_top_mm + 50.0 * np.stack(
        [np.cos(angles), np.sin(angles), 0 * angles], axis=1
    )
    sites = scalp_normal_poses(patch_subject, [patch_top_mm] * len(handles), handles)

    def magn(k):
        with block_width(k):
            return [
                r.magnE
                for r in patch_subject.iter_simulate(
                    d70_coil, sites, 1e6, magnitude=True, recovery=mode
                )
            ]

    reference = magn(8)
    assert not np.array_equal(reference[0], reference[1])
    for width in (8, 5, 3, 2, 1):
        for i, (a, b) in enumerate(zip(magn(width), reference, strict=True)):
            np.testing.assert_array_equal(a, b, err_msg=f"width={width}, placement {i}")


@pytest.mark.realmesh
def test_uq_moments_and_per_draw_arrays_describe_the_recovered_field(
    fresh_subject, patch_mesh, d70_coil, patch_placement
):
    """Every statistic in the UQ loop has to read one field, not a mix of two."""
    from cunibs import ConductivityUQConfig, uq

    subject = fresh_subject(patch_mesh)
    config = ConductivityUQConfig(uq.Prior({2: uq.Uniform(0.25, 0.30)}), n_samples=8)
    kw = {"moments": True, "percentiles": (100,)}
    raw = subject.simulate_conductivity_uq(
        d70_coil, patch_placement, config, 1e6, recovery="raw", **kw
    )
    spr = subject.simulate_conductivity_uq(
        d70_coil, patch_placement, config, 1e6, recovery="spr_global", **kw
    )
    assert raw.recovery == "raw"
    assert spr.recovery == "spr_global"
    # The moment field and the per-draw peaks are separate reductions over the same array, so
    # if only one had been switched they would disagree about which field they describe.
    assert spr.mean_field["peak_magnE"] < raw.mean_field["peak_magnE"]
    assert spr.samples["p100"].max() < raw.samples["p100"].max()
    np.testing.assert_allclose(
        spr.mean_field["peak_magnE"], spr.samples["p100"].mean(), rtol=0.15
    )


def test_tissue_slots_split_each_node_by_tissue(cp, two_tissue_cube_mesh):
    """A (node, tissue) CSR is the node CSR with each segment split, so it must agree on both."""
    from cunibs.fem.recovery import tissue_slots

    tets = cp.asarray(two_tissue_cube_mesh.tet_nodes)
    tags = cp.asarray(two_tissue_cube_mesh.tet_tags)
    n_nodes = two_tissue_cube_mesh.n_nodes
    ptr, idx, element_slots, slot_node, slot_tag = map(cp.asnumpy, tissue_slots(tets, tags))
    host_tets, host_tags = two_tissue_cube_mesh.tet_nodes, two_tissue_cube_mesh.tet_tags

    assert ptr[0] == 0 and ptr[-1] == idx.size == host_tets.size
    np.testing.assert_array_equal(np.sort(idx), np.arange(host_tets.size))
    for slot in range(slot_node.size):
        corners = idx[ptr[slot] : ptr[slot + 1]]
        assert corners.size > 0
        # Every corner of a slot names the same node and the same tissue.
        np.testing.assert_array_equal(host_tets.reshape(-1)[corners], slot_node[slot])
        np.testing.assert_array_equal(host_tags[corners >> 2], slot_tag[slot])
        np.testing.assert_array_equal(element_slots.reshape(-1)[corners], slot)
    # This mesh gives every node both tissues at the interface, so it must split somewhere.
    assert slot_node.size > n_nodes


def test_spr_tissue_equals_spr_on_a_single_tissue_mesh(cp, refined_cube_mesh):
    """One tissue means the restriction is vacuous, which pins the two slot constructions."""
    from cunibs.fem import build_context, ensure_recovery

    ctx = build_context(refined_cube_mesh)
    dadt = np.random.default_rng(4).normal(size=(ctx.n_nodes, 3))
    plain, tissue = (
        _evaluate(cp, ctx, ensure_recovery(ctx, mode), dadt=dadt)
        for mode in ("spr_global", "spr_tissue")
    )
    for a, b in zip(plain, tissue, strict=True):
        np.testing.assert_array_equal(a, b)


def _boundary_slots(boundary_faces, tets, tags, slot_node, slot_tag, n_nodes):
    """Whether each slot is on the boundary of its volume: its tissue's, cropped from the mesh as
    SimNIBS does and counted face by face, or the whole mesh's where ``slot_tag`` is None."""
    on_boundary = np.zeros(slot_node.size, dtype=bool)
    for tag in [None] if slot_tag is None else np.unique(tags):
        crop = tets if tag is None else tets[tags == tag]
        nodes = np.zeros(n_nodes, dtype=bool)
        nodes[np.unique(boundary_faces(crop))] = True
        own = slice(None) if tag is None else slot_tag == tag
        on_boundary[own] = nodes[slot_node[own]]
    return on_boundary


def _slots_on_host(cp, op):
    return [None if a is None else cp.asnumpy(a) for a in (op.slot_node, op.slot_tag)]


def _check_averaged_slots(cp, boundary_faces, ctx, mode):
    """An SPR slot is averaged exactly where it is on its volume's boundary.

    That is the rule SimNIBS shares. The kernel also averages a patch whose weights miss the fit's
    moments or have a Lebesgue constant above 8, tests SimNIBS has no counterpart for, and no patch
    here may meet one: that slot would report an average where SimNIBS reports a fit.
    """
    from cunibs.fem import ensure_recovery

    op = ensure_recovery(ctx, mode)
    slot_node, slot_tag = _slots_on_host(cp, op)
    # ctx.mesh, not the fixture: build_context renumbers, and that ordering is what op indexes.
    expected = _boundary_slots(
        boundary_faces,
        ctx.mesh.tet_nodes,
        ctx.mesh.tet_tags,
        slot_node,
        slot_tag,
        ctx.n_nodes,
    )
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(cp.asnumpy(op.status), expected)


@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue"])
def test_spr_averages_the_boundary_slots_alone(cp, two_region_mesh, boundary_faces, mode):
    from cunibs.fem import build_context

    _check_averaged_slots(cp, boundary_faces, build_context(two_region_mesh), mode)


@pytest.mark.realmesh
@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue"])
def test_spr_averages_the_boundary_slots_alone_on_a_head(
    cp, patch_subject, boundary_faces, mode
):
    """Real anatomy is where thin structures and a non-manifold interface would show up."""
    _check_averaged_slots(cp, boundary_faces, patch_subject.context, mode)


@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue"])
def test_spr_matches_a_numpy_transcription_of_simnibs(
    cp, two_region_mesh, boundary_faces, mode
):
    """The oracle fits in absolute coordinates, and takes its boundary from a count of faces."""
    from cunibs.fem import build_context, ensure_recovery

    ctx = build_context(two_region_mesh)
    op = ensure_recovery(ctx, mode)
    tets, tags = ctx.mesh.tet_nodes, ctx.mesh.tet_tags
    dadt = np.random.default_rng(11).normal(size=(ctx.n_nodes, 3)).astype(np.float32)

    got, _ = _evaluate(cp, ctx, op, dadt=dadt)
    slot_node, slot_tag = _slots_on_host(cp, op)
    expected = _numpy_spr(
        ctx.mesh.nodes_mm,
        tets,
        tags,
        -dadt[tets].mean(axis=1, dtype=np.float64),
        slot_node,
        slot_tag,
        _boundary_slots(boundary_faces, tets, tags, slot_node, slot_tag, ctx.n_nodes),
    )
    np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.realmesh
def test_spr_tissue_preserves_the_jump_that_spr_smears(
    patch_subject, d70_coil, patch_placement
):
    """Restricting a patch to one tissue is the whole point, so it must change the answer.

    Measured where it should: on tetrahedra that touch a tissue interface. Away from one the two
    modes see the same patch and should agree closely.
    """
    kw = {"magnitude": True, "vectors": True}
    plain = patch_subject.simulate(d70_coil, patch_placement, 1e6, recovery="spr_global", **kw)
    tissue = patch_subject.simulate(d70_coil, patch_placement, 1e6, recovery="spr_tissue", **kw)

    tets = patch_subject.mesh.tet_nodes
    tags = patch_subject.mesh.tet_tags
    mixed_node = np.zeros(patch_subject.mesh.n_nodes, dtype=bool)
    seen = np.full(patch_subject.mesh.n_nodes, -1, dtype=np.int64)
    for tet, tag in zip(tets, tags, strict=True):
        for node in tet:
            if seen[node] == -1:
                seen[node] = tag
            elif seen[node] != tag:
                mixed_node[node] = True
    at_interface = mixed_node[tets].any(axis=1)
    assert at_interface.any() and not at_interface.all()

    def rel(mask):
        a, b = plain.magnE[mask], tissue.magnE[mask]
        return float(np.abs(a - b).max() / np.abs(b).max())

    assert rel(at_interface) > 10 * rel(~at_interface)


@pytest.fixture(scope="module")
def harmonic_op(refined_cube_mesh):
    from cunibs.fem import build_context, ensure_recovery

    ctx = build_context(refined_cube_mesh)
    return ctx, ensure_recovery(ctx, "harmonic")


def test_harmonic_reproduces_its_own_fit_space(cp, harmonic_op):
    """Constant, linear and *harmonic* quadratic potentials must all come back exactly.

    The harmonic quadratic is the load-bearing one: it is in the 9-term space precisely because
    Laplace's equation holds inside a tissue, so exactness there is what the constraint buys.
    """
    ctx, op = harmonic_op
    nodes = ctx.mesh.nodes_mm

    at_nodes, _ = _evaluate(cp, ctx, op, v=np.full(ctx.n_nodes, 3.7))
    # Relative to what the same operator returns for a potential that does vary: an absolute
    # bound would just be tracking the weights' 1/m scale.
    reference, _ = _evaluate(cp, ctx, op, v=nodes[:, 0])
    assert np.abs(at_nodes).max() < 1e-4 * np.abs(reference).max()

    # Coordinates are millimetres but E is V/m, so a potential rising by ``slope`` per mm has
    # a gradient of ``1000 * slope`` per metre. Asserting in physical units is what catches a
    # weight operator built in the wrong length unit; a per-mm reference would cancel it.
    rng = np.random.default_rng(0)
    slope = rng.normal(size=3)
    at_nodes, _ = _evaluate(cp, ctx, op, v=nodes @ slope)
    expected = np.broadcast_to(-slope * 1e3, at_nodes.shape)
    np.testing.assert_allclose(at_nodes, expected, rtol=1e-4)

    # x^2 - y^2 + 2xz + 0.5yz: harmonic, since the three second derivatives sum to zero.
    x, y, z = nodes.T
    potential = x**2 - y**2 + 2 * x * z + 0.5 * y * z
    gradient = np.stack([2 * x + 2 * z, -2 * y + 0.5 * z, 2 * x + 0.5 * y], axis=1) * 1e3
    at_nodes, _ = _evaluate(cp, ctx, op, v=potential)
    assert np.abs(at_nodes + gradient).max() / np.abs(gradient).max() < 1e-5


def test_harmonic_constraint_is_actually_active(cp, harmonic_op):
    """A non-harmonic quadratic must NOT be reproduced, or the basis is the unconstrained one.

    Without this the exactness test above would pass just as well for a plain 10-term quadratic
    fit, which is a measurably worse recovery at interfaces.
    """
    ctx, op = harmonic_op
    nodes = ctx.mesh.nodes_mm
    exact = np.zeros_like(nodes)
    exact[:, 0] = 2 * nodes[:, 0] * 1e3
    at_nodes, _ = _evaluate(cp, ctx, op, v=nodes[:, 0] ** 2)
    assert np.abs(at_nodes + exact).max() / np.abs(exact).max() > 1e-3


def test_harmonic_adds_dadt_exactly_at_the_nodes(cp, harmonic_op):
    """The raw path averages dA/dt onto elements; this one keeps the nodal value it was given."""
    ctx, op = harmonic_op
    rng = np.random.default_rng(1)
    dadt = rng.normal(size=(ctx.n_nodes, 3)).astype(np.float32)
    at_nodes, _ = _evaluate(cp, ctx, op, dadt=dadt)
    np.testing.assert_array_equal(at_nodes, -dadt)

    # Both terms at once, at a comparable magnitude. E = -grad(v) - dA/dt only comes out right
    # if the two are in the same units, which a test with either term zeroed cannot see.
    slope = rng.normal(size=3)
    at_nodes, _ = _evaluate(cp, ctx, op, v=ctx.mesh.nodes_mm @ slope, dadt=dadt)
    np.testing.assert_allclose(at_nodes, -slope * 1e3 - dadt, rtol=1e-4)


def test_harmonic_patch_ladder_covers_every_slot(cp, harmonic_op):
    """Growing to the next ring keeps every slot's fit determined, the cube's corners included.

    A corner tetrahedron's node starts from a first ring of 4 nodes, far short of the 9 terms of
    the quadratic rung.
    """
    _, op = harmonic_op
    assert np.diff(cp.asnumpy(op.ptr)).min() > 9
    assert int(op.status.max()) == 1


@pytest.mark.parametrize("mode", ["raw", "spr_global", "harmonic"])
@pytest.mark.parametrize("shared", [False, True])
def test_a_block_matches_one_column_at_a_time(cp, refined_cube_mesh, mode, shared):
    """Each column reads its own potential and dA/dt, or the one field every column shares."""
    from cunibs.fem import build_context, ensure_recovery, evaluate_field

    ctx = build_context(refined_cube_mesh)
    op = None if mode == "raw" else ensure_recovery(ctx, mode)
    k = 3
    rng = np.random.default_rng(14)
    v = cp.asarray(rng.standard_normal((ctx.n_nodes, k)))
    dadt = cp.asarray(rng.standard_normal((ctx.n_nodes, 1 if shared else k, 3)), cp.float32)

    block = evaluate_field(ctx, v, dadt, op)
    for c in range(k):
        own = 0 if shared else c
        alone = evaluate_field(
            ctx,
            cp.ascontiguousarray(v[:, c : c + 1]),
            cp.ascontiguousarray(dadt[:, own : own + 1]),
            op,
        )
        for name, got, want in zip(alone._fields, block, alone, strict=True):
            assert len(got) == (0 if mode == "raw" and name == "E_slots" else k)
            for a, b in zip(got[c : c + 1], want, strict=True):
                np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b), err_msg=name)


def test_the_magnitudes_are_the_same_without_the_vectors(cp, harmonic_op):
    from cunibs.fem import evaluate_field

    ctx, op = harmonic_op
    rng = np.random.default_rng(3)
    v = cp.asarray(rng.standard_normal((ctx.n_nodes, 2)))
    dadt = cp.asarray(rng.standard_normal((ctx.n_nodes, 1, 3)), cp.float32)
    for operator in (None, op):
        whole = evaluate_field(ctx, v, dadt, operator)
        given = [cp.zeros(ctx.mesh.n_tets, dtype=cp.float32) for _ in range(2)]
        bare = evaluate_field(ctx, v, dadt, operator, vectors=False, magnE=given)
        assert bare.E == [] and bare.magnE is given
        for a, b in zip(given, whole.magnE, strict=True):
            np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b))


def test_recovery_refuses_what_does_not_match_the_mesh(cp, harmonic_op, two_region_mesh):
    """The patches index nodes and elements, and nothing on the device bounds them."""
    from cunibs.fem import build_context, ensure_recovery, evaluate_field

    ctx, op = harmonic_op
    n = ctx.n_nodes
    dadt = cp.zeros((n, 1, 3), dtype=cp.float32)
    with pytest.raises(ValueError, match=f"one row for each of the mesh's {n} nodes"):
        evaluate_field(ctx, cp.zeros((n - 1, 1)), dadt, op)
    with pytest.raises(ValueError, match="dadt must be"):
        evaluate_field(ctx, cp.zeros((n, 1)), dadt[1:], op)
    with pytest.raises(ValueError, match="dadt must be"):
        evaluate_field(ctx, cp.zeros((n, 1)), cp.zeros((n, 2, 3), dtype=cp.float32), op)
    other = build_context(two_region_mesh)
    with pytest.raises(ValueError, match="same context"):
        evaluate_field(other, cp.zeros((other.n_nodes, 1)), dadt, op)
    with pytest.raises(ValueError, match="no recovery operator"):
        ensure_recovery(ctx, "raw")
    with pytest.raises(ValueError, match="holds no element"):
        ensure_recovery(ctx, "harmonic", {9})


# x(4z^2 - x^2 - y^2) is one of the seven degree-3 solid harmonics: f_xx + f_yy + f_zz =
# -6x - 2x + 8x = 0. It is outside the 9-term quadratic space, so it separates the two rungs.
def _cubic_potential(nodes):
    x, y, z = nodes.T
    potential = x * (4 * z**2 - x**2 - y**2)
    gradient = np.stack([4 * z**2 - 3 * x**2 - y**2, -2 * x * y, 8 * x * z], axis=1)
    return potential, gradient * 1e3


def test_the_cubic_rung_reproduces_a_cubic_and_the_quadratic_one_does_not(cp, harmonic_op):
    """Each rung is the basis it claims to be.

    Both halves are needed. Exactness alone would hold just as well if the degree-3 terms were
    never used, since a mesh-wide error is dominated by whichever rung is in the majority.
    """
    ctx, op = harmonic_op
    potential, gradient = _cubic_potential(ctx.mesh.nodes_mm)
    at_nodes, _ = _evaluate(cp, ctx, op, v=potential)
    err = np.abs(at_nodes + gradient).max(axis=1) / np.abs(gradient).max()

    status = cp.asnumpy(op.status)
    on_cubic, on_quadratic = status == 0, status == 1
    assert on_cubic.mean() > 0.5, "the cubic rung has to reach most slots to be worth testing"
    assert on_quadratic.any(), "this mesh should leave some slots below the cubic rung"

    assert err[on_cubic].max() < 1e-4
    assert err[on_quadratic].max() > 1e-3


def test_harmonic_weights_cannot_amplify(cp, harmonic_op):
    """h * max_c sum_m |w[m, c]| is bounded, so the fit cannot turn rounding into field error.

    The gradient weights carry a length unit, so unlike the SPR ones they are only bounded once
    scaled by the patch's own radius. A pivot test alone does not catch a merely very flat patch:
    it passes and returns weights of order 1e10.
    """
    ctx, op = harmonic_op
    ptr, idx = cp.asnumpy(op.ptr), cp.asnumpy(op.idx)
    w, slot_node = cp.asnumpy(op.w), cp.asnumpy(op.slot_node)
    nodes_m = cp.asnumpy(ctx.nodes_mm) * 1e-3

    owner = np.repeat(np.arange(op.n_slots), np.diff(ptr))
    offset = np.abs(nodes_m[idx] - nodes_m[slot_node[owner]]).max(axis=1)
    radius = np.maximum.reduceat(offset, ptr[:-1])
    amplification = radius * np.add.reduceat(np.abs(w), ptr[:-1], axis=0).max(axis=1)
    assert amplification.max() <= 50.0, f"max amplification = {amplification.max()}"


def test_a_coplanar_patch_determines_no_gradient(cp):
    """Every rung fails on a patch with no thickness, and the slot is left with zero weights.

    Driven straight at the kernel, because no mesh in the suite has such a patch. Zero weights are
    what leave E = -dA/dt there rather than a NaN.
    """
    from cunibs.solver import hpr_weights

    nodes = cp.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=cp.float64,
    )
    pptr = cp.asarray([0, 6], dtype=cp.int32)
    pidx = cp.arange(6, dtype=cp.int32)
    # Poisoned rather than zeroed, so the assertion sees the kernel's writes and not the
    # allocation's.
    w = cp.full((6, 3), cp.nan, dtype=cp.float32)
    status = cp.empty(1, dtype=cp.int8)
    slot_node = cp.zeros(1, dtype=cp.int32)
    hpr_weights(nodes, pptr, pidx, slot_node, w, status, cp.cuda.get_current_stream().ptr)

    assert int(status[0]) == 3
    np.testing.assert_array_equal(cp.asnumpy(w), np.zeros((6, 3), dtype=np.float32))


_SIGMA = {2: 0.275, 3: 1.654}  # gray matter, CSF, from the table cuNIBS solves with
# 1/mm. The exact solution varies over ~1/k = 50 mm, so at the fixture's 10 mm cells the
# mesh resolves it (h/lambda = 0.2). Coarser than about 0.4 and plain discretisation error
# swamps the recovery being compared, which makes the comparison meaningless rather than
# merely noisy.
_K = 0.02


def _exact_two_region(points, region, z0):
    """v = e^{kz} cos kx below, matched above so v and sigma dv/dz are continuous.

    Both branches are harmonic, and dv/dz jumps by sigma_lo / sigma_hi across the plane, which
    is exactly the structure of E at a tissue boundary.
    """
    ratio = _SIGMA[2] / _SIGMA[3]
    a2 = (1.0 + ratio) / 2.0
    b2 = np.exp(2 * _K * z0) * (1.0 - ratio) / 2.0
    x, z = points[..., 0], points[..., 2]
    if region == 2:
        f, fz = np.exp(_K * z), _K * np.exp(_K * z)
    else:
        f = a2 * np.exp(_K * z) + b2 * np.exp(-_K * z)
        fz = _K * (a2 * np.exp(_K * z) - b2 * np.exp(-_K * z))
    return f * np.cos(_K * x), fz


def _exact_grad(points, region, z0):
    """The exact gradient in V/m. Points are in mm, so the per-mm derivative scales by 1e3."""
    f, fz = _exact_two_region(points, region, z0)
    grad = np.zeros(points.shape)
    grad[..., 0] = -_K * (f / np.cos(_K * points[..., 0])) * np.sin(_K * points[..., 0])
    grad[..., 2] = fz * np.cos(_K * points[..., 0])
    return grad * 1e3


def _p1_solve(nodes, tets, tags, z0):
    """Solve the two-region problem on the host, with Dirichlet data from the exact solution."""
    n = nodes.shape[0]
    sigma = np.where(tags == 2, _SIGMA[2], _SIGMA[3])
    edges = nodes[tets][:, 1:] - nodes[tets][:, :1]
    vol = np.abs(np.linalg.det(edges)) / 6.0
    basis = np.hstack([-np.ones((3, 1)), np.eye(3)])
    grad = np.transpose(
        np.linalg.solve(edges, np.broadcast_to(basis, (tets.shape[0], 3, 4))), (0, 2, 1)
    )
    local = (vol * sigma)[:, None, None] * np.einsum("eik,ejk->eij", grad, grad)
    stiffness = np.zeros((n, n))
    np.add.at(stiffness, (tets[:, :, None], tets[:, None, :]), local)

    on_boundary = np.zeros(n, dtype=bool)
    for value in (0.0, 100.0):
        for axis in range(3):
            on_boundary |= np.isclose(nodes[:, axis], value)
    exact = np.where(
        nodes[:, 2] < z0,
        _exact_two_region(nodes, 2, z0)[0],
        _exact_two_region(nodes, 3, z0)[0],
    )
    v = exact.copy()
    free = ~on_boundary
    v[free] = np.linalg.solve(
        stiffness[np.ix_(free, free)],
        -stiffness[np.ix_(free, on_boundary)] @ exact[on_boundary],
    )
    return v


@pytest.mark.slow
def test_harmonic_beats_spr_across_a_conductivity_jump(cp, two_region_mesh, two_region_z0):
    """Global SPR cannot represent a two-valued field; the tissue-restricted modes can.

    Every mode is scored on the same (node, tissue) slot set against the one-sided exact
    gradient, which is the only apples-to-apples comparison: SimNIBS's global patch produces one
    value per node, so at an interface it reports the same number for both tissues and can at
    best land between the two truths.
    """
    from cunibs.fem import build_context, ensure_recovery, outer_boundary_nodes

    z0 = two_region_z0
    ctx = build_context(two_region_mesh)
    mesh = ctx.mesh
    nodes, tets, tags = mesh.nodes_mm, mesh.tet_nodes.astype(np.int64), mesh.tet_tags
    v = _p1_solve(nodes, tets, tags, z0)
    slot_node, slot_tag = _slots_on_host(cp, ensure_recovery(ctx, "spr_tissue"))
    exact = np.zeros((slot_node.shape[0], 3))
    for tag in (2, 3):
        sel = slot_tag == tag
        exact[sel] = -_exact_grad(nodes[slot_node[sel]], tag, z0)

    # Score away from the outer surface, where every mode applies the same volume-weighted
    # average and a rule they share would dominate a comparison about the rules they do not.
    # Interface slots stay in: spr_tissue averages there too, but over one tissue alone, and how
    # that one-sided average compares to a global fit and a harmonic one is the question.
    on_surface = cp.asnumpy(outer_boundary_nodes(ctx))
    interior = ~on_surface[slot_node]
    at_interface = interior & np.isclose(nodes[slot_node][:, 2], z0)
    assert interior.sum() > 100
    assert at_interface.sum() > 50

    def rms(recovered_at_slot, where):
        scale = np.sqrt(np.mean(np.sum(exact[where] ** 2, axis=1)))
        residual = recovered_at_slot[where] - exact[where]
        return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))) / scale)

    # dA/dt is zero in this manufactured problem.
    recovered = {
        mode: _evaluate(cp, ctx, ensure_recovery(ctx, mode), v=v)[0]
        for mode in ("spr_global", "spr_tissue", "harmonic")
    }
    recovered["spr_global"] = recovered["spr_global"][slot_node]
    errors = {mode: rms(e, interior) for mode, e in recovered.items()}
    # Again over the interface slots alone, where the modes actually differ.
    interface = {mode: rms(e, at_interface) for mode, e in recovered.items()}

    assert errors["spr_tissue"] < errors["spr_global"], errors
    assert errors["harmonic"] < errors["spr_tissue"], errors
    assert errors["harmonic"] < 0.25 * errors["spr_global"], errors
    # A single value per node cannot represent a two-valued field, so global SPR is not merely
    # less accurate at the interface, it is wrong there by a margin the mesh cannot reduce.
    assert interface["harmonic"] < 0.1 * interface["spr_global"], interface
    assert interface["spr_tissue"] < 0.5 * interface["spr_global"], interface


@pytest.mark.realmesh
@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue", "harmonic"])
def test_uq_matches_the_deterministic_field_for_every_mode(
    fresh_subject, patch_mesh, d70_coil, patch_placement, mode
):
    """A one-draw ensemble at nominal conductivity is the deterministic solve, recovery included.

    This is what catches a mode wired into the deterministic path but not the UQ one: the
    harmonic operator consumes the nodal potential rather than the per-element field, so it
    needs its own branch in the sampling loop.
    """
    from cunibs import uq
    from cunibs.fem.assembly import TISSUE_CONDUCTIVITY

    subject = fresh_subject(patch_mesh)
    draws = uq.ConductivityDraws({2: [TISSUE_CONDUCTIVITY[2]]})
    result = subject.simulate_conductivity_uq(
        d70_coil, patch_placement, draws, 1e6, moments=True, recovery=mode
    )
    deterministic = subject.simulate(
        d70_coil, patch_placement, 1e6, magnitude=True, recovery=mode
    )
    assert result.recovery == mode
    np.testing.assert_allclose(
        result.mean_magnE,
        deterministic.magnE,
        rtol=2e-3,
        atol=1e-4 * deterministic.peak_magnE(),
    )


@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue"])
def test_patch_weights_cannot_amplify(cp, refined_cube_mesh, mode):
    """sum|w| per patch is bounded, so a recovery smooths its input rather than magnifying it.

    The weights sum to one, so sum|w| is the patch's Lebesgue constant and bounds how far the
    recovered value can travel outside the range of its inputs. A pivot test alone does not catch
    a merely very flat patch: it passes and returns weights of order thousands.
    """
    from cunibs.fem import build_context, ensure_recovery

    op = ensure_recovery(build_context(refined_cube_mesh), mode)
    w, ptr = cp.asnumpy(op.w), cp.asnumpy(op.ptr)
    lebesgue = np.add.reduceat(np.abs(w), ptr[:-1])
    assert lebesgue.max() <= 8.0 + 1e-4, f"max sum|w| = {lebesgue.max()}"


@pytest.mark.realmesh
@pytest.mark.parametrize("mode", ["spr_global", "spr_tissue", "harmonic"])
def test_recovery_lowers_the_raw_peak(patch_subject, d70_coil, patch_placement, mode):
    """The raw peak is set by a sliver element, and recovery exists to suppress it."""
    raw = patch_subject.simulate(d70_coil, patch_placement, 1e6, magnitude=True, recovery="raw")
    recovered = patch_subject.simulate(
        d70_coil, patch_placement, 1e6, magnitude=True, recovery=mode
    )
    assert raw.recovery == "raw"
    assert recovered.recovery == mode
    assert recovered.peak_magnE() < raw.peak_magnE()


@pytest.mark.realmesh
def test_a_summary_only_run_recovers_only_the_tissues_it_reads(
    cp, fresh_subject, patch_mesh, d70_coil, patch_placement
):
    """An operator of gray matter alone gives gray matter what the whole mesh's does."""
    subject = fresh_subject(patch_mesh)
    summary_only = subject.simulate(d70_coil, patch_placement)
    assert set(subject.context.recovery) == {("harmonic", frozenset({2}))}
    full_volume = subject.simulate(d70_coil, patch_placement, magnitude=True)
    assert set(subject.context.recovery) == {("harmonic", frozenset({2})), ("harmonic", None)}
    for key, value in summary_only.summary.items():
        np.testing.assert_equal(value, full_volume.summary[key], err_msg=key)

    part, whole = (
        {name: cp.asnumpy(getattr(op, name)) for name in ("slot_node", "status", "idx", "w")}
        for op in subject.context.recovery.values()
    )
    op = subject.context.recovery["harmonic", None]
    slots = cp.asnumpy(op.slot_tag) == 2
    entries = np.repeat(slots, np.diff(cp.asnumpy(op.ptr)))
    for name, of_gray in (
        ("slot_node", slots),
        ("status", slots),
        ("idx", entries),
        ("w", entries),
    ):
        np.testing.assert_array_equal(part[name], whole[name][of_gray], err_msg=name)
