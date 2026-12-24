"""Coil placement: the scalp projection, the coil-to-head frame, and the dA/dt N-body.

The frame convention under test (``fem/placement.py``) is columns ``[x | y | z | c]`` with
``y`` along the handle, ``z`` pointing inward (``-normal``), ``x = y × z``, and ``c`` offset
from the projected scalp point by ``distance_mm`` along the outward normal.

The scalp projection is validated against a NumPy transcription of the same Ericson
closest-point-on-triangle ladder in fp64; the N-body against the closed-form dipole vector
potential.
"""

from __future__ import annotations

import numpy as np
import pytest

from cunibs.fem.placement import compute_coil_transform, compute_coil_transforms

pytestmark = pytest.mark.gpu

MU0_OVER_4PI = 1e-7

# The scalp is searched in fp32: what a point on it and a normal of it can be off by.
POINT_MM = 5e-5
NORMAL = 5e-7


def closest_on_tri(p, a, b, c):
    """Ericson's closest point on a triangle, the reference for the kernel's branch ladder."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    cp_ = p - c
    d5, d6 = ab @ cp_, ac @ cp_
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denom = 1.0 / (va + vb + vc)
    return a + (vb * denom) * ab + (vc * denom) * ac


def project_to_skin(mesh, point):
    """Nearest point on the skin surface, ties broken by lowest triangle index."""
    tris = mesh.nodes_mm[mesh.skin_tris]
    best_d2, best_tri, best_q = np.inf, -1, None
    for j, (a, b, c) in enumerate(tris):
        q = closest_on_tri(np.asarray(point, float), a, b, c)
        d2 = float((q - point) @ (q - point))
        if d2 < best_d2:
            best_d2, best_tri, best_q = d2, j, q
    return best_q, best_tri


def dadt_reference(positions_m, moments, transform, didt, targets_mm):
    """A(r) = (μ₀/4π) Σⱼ mⱼ × (r − sⱼ)/|r − sⱼ|³, times dI/dt, all in float64."""
    rot, trans = transform[:3, :3], transform[:3, 3]
    s = (np.asarray(positions_m) * 1e3 @ rot.T + trans) * 1e-3
    m = np.asarray(moments) @ rot.T
    r = np.asarray(targets_mm, dtype=np.float64) * 1e-3
    diff = r[:, None, :] - s[None, :, :]
    dist3 = np.linalg.norm(diff, axis=2)[:, :, None] ** 3
    return didt * MU0_OVER_4PI * (np.cross(m[None, :, :], diff) / dist3).sum(axis=1)


def rel_l2(got, ref) -> float:
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def test_transform_columns_follow_the_documented_convention(
    cube_subject, cube_mesh, cube_skin_normals
):
    """[x | y | z | c] with y = in-plane handle, z = −normal, x = y × z, c = proj + d·normal.

    The reference normal is read back from the mesh rather than assumed: skin normals are
    smoothed across the whole closed surface, so even a cube's face normals are not axis
    aligned.
    """
    center, handle, dist = np.array([50.0, 50.0, 120.0]), np.array([50.0, 150.0, 100.0]), 4.0
    tf = compute_coil_transform(cube_subject.context, center, handle, dist)

    proj, tri = project_to_skin(cube_mesh, center)
    normal = cube_skin_normals[tri]

    x, y, z, c = tf[:3, 0], tf[:3, 1], tf[:3, 2], tf[:3, 3]
    np.testing.assert_allclose(z, -normal, atol=NORMAL)
    np.testing.assert_allclose(c, proj + dist * normal, atol=POINT_MM)

    expected_y = handle - proj
    expected_y -= z * (expected_y @ z)
    expected_y /= np.linalg.norm(expected_y)
    np.testing.assert_allclose(y, expected_y, atol=2 * NORMAL)
    np.testing.assert_allclose(x, np.cross(y, z), atol=1e-12)


@pytest.mark.parametrize(
    ("centers", "handles", "dists", "match"),
    [
        ([50.0, 50.0, 120.0, 4.0], None, [4.0], "centers_mm must be"),
        (
            [[50.0, 50.0, 120.0]] * 2,
            [[50.0, 150.0, 100.0]],
            [4.0, 4.0],
            "handles_mm must match",
        ),
        ([[50.0, 50.0, 120.0]] * 2, None, [4.0], "distances_mm must be"),
    ],
)
def test_transforms_reject_mismatched_shapes(cube_subject, centers, handles, dists, match):
    """There is one handle and one distance per centre, or one distance for all of them."""
    with pytest.raises(ValueError, match=match):
        compute_coil_transforms(cube_subject.context, centers, handles, dists)


def test_transforms_broadcast_one_distance(cube_subject):
    ctx = cube_subject.context
    centers = np.array([[50.0, 50.0, 120.0], [40.0, 60.0, 120.0]])
    one = compute_coil_transforms(ctx, centers, None, 4.0)
    each = compute_coil_transforms(ctx, centers, None, [4.0, 4.0])
    np.testing.assert_array_equal(one, each)


def test_transform_rejects_a_handle_along_the_normal(
    cube_subject, cube_mesh, cube_skin_normals
):
    """A handle straight above the projected centre leaves the in-plane axis undefined.

    Placement cannot catch this one: the degeneracy is against the scalp projection of
    center_mm, not against center_mm itself.
    """
    ctx = cube_subject.context
    center = np.array([50.0, 50.0, 120.0])
    proj, tri = project_to_skin(cube_mesh, center)
    normal = cube_skin_normals[tri]

    with pytest.raises(ValueError, match="Degenerate coil placement"):
        compute_coil_transform(ctx, center, proj + 10.0 * normal, 4.0)


def test_transform_rejects_a_handle_on_the_projected_centre(cube_subject, cube_mesh):
    center = np.array([50.0, 50.0, 120.0])
    proj, _ = project_to_skin(cube_mesh, center)
    with pytest.raises(ValueError, match="Degenerate coil placement"):
        compute_coil_transform(cube_subject.context, center, proj, 4.0)


def test_transform_batch_names_the_degenerate_placement(
    cube_subject, cube_mesh, cube_skin_normals
):
    ctx = cube_subject.context
    center = np.array([50.0, 50.0, 120.0])
    proj, tri = project_to_skin(cube_mesh, center)
    normal = cube_skin_normals[tri]

    centers = np.stack([center, center])
    handles = np.stack([np.array([50.0, 150.0, 100.0]), proj + 10.0 * normal])
    with pytest.raises(ValueError, match=r"index 1 of 2"):
        compute_coil_transforms(ctx, centers, handles, np.array([4.0, 4.0]))


def test_near_degenerate_handle_is_rejected_before_it_becomes_noise(
    cube_subject, cube_mesh, cube_skin_normals
):
    """The tolerance has to catch handles that are merely *nearly* along the normal.

    At 1e-5 rad off the normal the in-plane component is rounding error, so the resulting rotation
    is arbitrary even though nothing is exactly zero.
    """
    ctx = cube_subject.context
    center = np.array([50.0, 50.0, 120.0])
    proj, tri = project_to_skin(cube_mesh, center)
    normal = cube_skin_normals[tri]
    tangent = np.cross(normal, [1.0, 0.0, 0.0])
    tangent /= np.linalg.norm(tangent)

    with pytest.raises(ValueError, match="Degenerate coil placement"):
        compute_coil_transform(ctx, center, proj + 10.0 * (normal + 1e-5 * tangent), 4.0)

    # One well clear of the threshold still resolves, and follows the tangent it was given.
    tf = compute_coil_transform(ctx, center, proj + 10.0 * (normal + 1e-2 * tangent), 4.0)
    np.testing.assert_allclose(tf[:3, 1], tangent, atol=1e-3)


def test_transform_without_a_handle_is_orthonormal(cube_subject):
    """The no-handle path still has to produce a usable frame, not a poisoned one."""
    ctx = cube_subject.context
    centers = np.array([[50.0, 50.0, 120.0], [30.0, 70.0, 120.0]])
    tf = compute_coil_transforms(ctx, centers, None, np.array([4.0, 4.0]))

    for i in range(2):
        r = tf[i, :3, :3]
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-12)
        # The translation and inward normal must match the handled path exactly.
        withhandle = compute_coil_transform(ctx, centers[i], centers[i] + [0, 50, 0], 4.0)
        np.testing.assert_allclose(tf[i, :3, 3], withhandle[:3, 3], atol=1e-12)
        np.testing.assert_allclose(tf[i, :3, 2], withhandle[:3, 2], atol=1e-12)


def test_transform_distance_offsets_along_the_outward_normal(
    cube_subject, cube_mesh, cube_skin_normals
):
    """distance_mm slides the origin along the outward normal and rotates nothing."""
    ctx = cube_subject.context
    center = np.array([50.0, 50.0, 120.0])
    near = compute_coil_transform(ctx, center, [50, 150, 100], 0.0)
    far = compute_coil_transform(ctx, center, [50, 150, 100], 10.0)

    proj, tri = project_to_skin(cube_mesh, center)
    normal = cube_skin_normals[tri]
    np.testing.assert_allclose(near[:3, 3], proj, atol=POINT_MM)
    np.testing.assert_allclose(far[:3, 3] - near[:3, 3], 10.0 * normal, atol=10.0 * NORMAL)
    np.testing.assert_allclose(near[:3, :3], far[:3, :3], atol=1e-14)


@pytest.mark.parametrize(
    "center",
    [
        [50.0, 50.0, 130.0],  # above a face interior
        [50.0, 130.0, 130.0],  # nearest point on an edge
        [130.0, 130.0, 130.0],  # nearest point at a vertex
        [10.0, 90.0, 140.0],  # off-centre, still above the top face
    ],
    ids=["face", "edge", "vertex", "offcentre"],
)
def test_transform_projection_matches_numpy_closest_point(
    cube_subject, cube_mesh, center, cube_skin_normals
):
    """Every branch of the closest-point ladder, against an independent NumPy transcription."""
    tf = compute_coil_transform(cube_subject.context, center, np.add(center, [0, 50, 0]), 4.0)
    expected_q, tri = project_to_skin(cube_mesh, np.asarray(center, float))
    normal = cube_skin_normals[tri]
    np.testing.assert_allclose(tf[:3, 3] - 4.0 * normal, expected_q, atol=POINT_MM)
    np.testing.assert_allclose(tf[:3, 2], -normal, atol=NORMAL)


def test_transforms_batched_equals_serial(cube_subject):
    ctx = cube_subject.context
    centers = np.array(
        [[50, 50, 120], [30, 70, 120], [70, 30, 120], [10, 10, 120], [90, 90, 120]]
    )
    handles = centers + np.array([0.0, 50.0, 0.0])
    dists = np.array([4.0, 1.0, 8.0, 0.0, 12.0])

    batched = compute_coil_transforms(ctx, centers, handles, dists)
    for i in range(len(centers)):
        one = compute_coil_transform(ctx, centers[i], handles[i], float(dists[i]))
        np.testing.assert_array_equal(batched[i], one, err_msg=f"placement {i}")


@pytest.mark.realmesh
def test_transform_from_inside_the_head_projects_outward(patch_subject, patch_mesh):
    """A centre buried in gray matter still projects onto the real, non-convex scalp."""
    gm = patch_mesh.tet_barycenters_mm[patch_mesh.tet_tags == 2]
    inside = gm[np.argmin(gm[:, 2])]
    tf = compute_coil_transform(patch_subject.context, inside, inside + [0, 50, 0], 4.0)

    r = tf[:3, :3]
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
    proj = tf[:3, 3] + 4.0 * tf[:3, 2]  # z is the inward normal, so this undoes the offset
    expected, _ = project_to_skin(patch_mesh, inside)
    np.testing.assert_allclose(proj, expected, atol=POINT_MM)


@pytest.mark.realmesh
def test_transform_curved_scalp_offset(patch_subject, patch_mesh, patch_skin_normals):
    """Across 20 real scalp sites the standoff is exactly distance_mm along that triangle's normal.

    Each centre is a skin triangle's centroid, so it projects onto itself and the normal is that
    triangle's own. The normals here come from the loaded mesh, whose triangles the reordering
    leaves in file order.
    """
    centroids = patch_mesh.nodes_mm[patch_mesh.skin_tris].mean(axis=1)
    triangles = np.arange(len(centroids))[:: max(len(centroids) // 20, 1)][:20]
    centers = centroids[triangles]
    tfs = compute_coil_transforms(
        patch_subject.context,
        centers,
        centers + [0.0, 50.0, 0.0],
        np.full(len(centers), 4.0),
    )
    normals = patch_skin_normals[triangles]
    np.testing.assert_allclose(tfs[:, :3, 3], centers + 4.0 * normals, atol=POINT_MM)
    np.testing.assert_allclose(tfs[:, :3, 2], -normals, atol=NORMAL)
    for tf in tfs:
        np.testing.assert_allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-12)


@pytest.mark.realmesh
def test_dadt_matches_analytic_on_real_nodes(cp, patch_subject, patch_placement, d70_coil):
    """8.4k real nodes and a 3000-dipole coil: the fp64-centre / fp32-N-body split at scale."""
    from cunibs.fem.placement import coil_dadt_at_nodes

    ctx = patch_subject.context
    tf = patch_placement.matrix
    got = cp.asnumpy(
        coil_dadt_at_nodes(d70_coil.positions_m, d70_coil.moments, tf, 1e6, ctx.nodes_mm)
    )
    ref = dadt_reference(
        d70_coil.positions_m, d70_coil.moments, tf, 1e6, cp.asnumpy(ctx.nodes_mm)
    )
    assert rel_l2(got.astype(np.float64), ref) <= 1e-5


@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("bad", ["center", "handle", "distance"])
def test_a_non_finite_placement_input_is_rejected(cp, cube_subject, bad, on_device):
    """A NaN centre is nearest to no triangle at all, so it is refused by name."""
    centers = np.array([[50.0, 50.0, 120.0]])
    handles = centers + np.array([0.0, 50.0, 0.0])
    dists = np.array([4.0])
    {"center": centers, "handle": handles, "distance": dists}[bad][0, ...] = np.nan
    to = cp.asarray if on_device else np.asarray
    with pytest.raises(ValueError, match="must be finite"):
        compute_coil_transforms(cube_subject.context, to(centers), to(handles), to(dists))


def test_coil_dadt_at_nodes_refuses_several_transforms(cube_subject, synthetic_coil):
    from cunibs.fem.placement import coil_dadt_at_nodes

    with pytest.raises(ValueError, match="one transform"):
        coil_dadt_at_nodes(
            synthetic_coil.positions_m,
            synthetic_coil.moments,
            np.eye(4)[None].repeat(2, axis=0),
            1e6,
            cube_subject.context.nodes_mm,
        )
