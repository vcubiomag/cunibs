"""The placement API: sites resting on the scalp, posed coils and their clearance, and targeting.

Geometry is checked on a sphere scalp, where the rest and the clearances have closed forms or a
brute force to compare against; the Subject methods on the cube and the reference head.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from cunibs import CoilIntersectsHeadWarning, CoilPose, Placement

# The radius of conftest's sphere scalp.
R_MM = 90.0


# Fiducials of a head centred on the origin, facing +y with its left at -x (RAS).
FIDUCIALS = {
    "Nz": np.array([0.0, R_MM, 0.0]),
    "Iz": np.array([0.0, -R_MM, 0.0]),
    "LPA": np.array([-R_MM, 0.0, 0.0]),
    "RPA": np.array([R_MM, 0.0, 0.0]),
}


def _site_on_sphere(azimuth_deg: float, polar_deg: float) -> np.ndarray:
    """A point on the sphere: polar angle from +z, azimuth from +x toward +y."""
    a, p = math.radians(azimuth_deg), math.radians(polar_deg)
    return R_MM * np.array([math.sin(p) * math.cos(a), math.sin(p) * math.sin(a), math.cos(p)])


def _place(ctx, coil, *sites, fiducials=FIDUCIALS):
    from cunibs.placement.rest import place_sites

    poses, rests = place_sites(ctx, coil, sites, {}, fiducials)
    return poses, rests


def _brute_rest(cp, rest, theta: float, max_tilt_deg: float = 20.0) -> float:
    """The lowest seat over a 0.1 degree grid of tilts within the cap."""
    from cunibs.placement.rest import _seats

    cmap, clusters = rest
    g = math.radians(0.1)
    m = math.ceil(math.radians(max_tilt_deg) / g)
    axis = np.arange(-m, m + 1) * g
    a, b = np.meshgrid(axis, axis, indexing="ij")
    keep = np.hypot(a, b) <= math.radians(max_tilt_deg)
    ab = cp.asarray(np.stack([a[keep], b[keep]], 1))
    _, seat, flags = _seats(cmap, clusters, theta, ab)
    assert int(flags.max()) == 0
    return float(seat.min())


@pytest.mark.gpu
@pytest.mark.parametrize("coil_name", ["MagStim_D70", "MagStim_DCC"])
def test_a_rest_is_the_lowest_seat_and_clears_the_scalp(cp, sphere, coil_name):
    """The rest is no higher than a dense brute force over the tilt cap, and its casing clears
    the scalp by the clearance after certification."""
    from cunibs import Coil
    from cunibs.placement.contact import contact_clusters, contact_frames
    from cunibs.placement.rest import axis_map

    coil = Coil.load(coil_name)
    sites = [
        Placement(_site_on_sphere(az, polar), 45.0)
        for az, polar in ((180.0, 40.0), (60.0, 10.0), (-30.0, 55.0))
    ]
    poses, rests = _place(sphere, coil, *sites)
    clusters = contact_clusters(coil)
    for pose, rest in zip(poses, rests, strict=True):
        assert pose.clearance_mm >= 4.0 - 1e-3
        assert pose.tilt_deg <= 20.0 + 1e-9
        cmap = axis_map(sphere, rest.press, clusters, 4.0)
        _, seat, _ = contact_frames(cmap, clusters, cp.asarray(rest.params[None]))
        brute = _brute_rest(cp, (cmap, clusters), float(rest.params[2]))
        assert float(seat[0]) <= brute + 1e-3
        # The certificate moves a seated pose by micrometres.
        assert np.linalg.norm(pose.center_mm - rest.frame[:3, 3]) < 0.05


@pytest.mark.gpu
def test_a_flat_coil_rests_untilted_at_the_pole_of_a_sphere(sphere):
    """By symmetry a figure-8 coil over the pole sits along the normal, with its lowest casing
    point the clearance above the sphere."""
    from cunibs import Coil

    coil = Coil.load("MagStim_D70")
    (pose,), _ = _place(sphere, coil, Placement([0.0, 0.0, R_MM], 0.0))
    assert pose.tilt_deg < 0.5
    np.testing.assert_allclose(pose.rotation[:, 2], [0.0, 0.0, -1.0], atol=1e-2)
    assert pose.clearance_mm == pytest.approx(4.0, abs=0.02)


@pytest.mark.gpu
def test_handle_angles_follow_the_clinical_convention(sphere):
    """0 points the handle posteriorly along the midline, 180 anteriorly, and positive angles turn
    it away from the midline toward the site's own side, so 45 is posterolateral on both
    hemispheres."""
    from cunibs import Coil

    coil = Coil.load("MagStim_D70")
    vertex = [0.0, 0.0, R_MM]
    left = _site_on_sphere(180.0, 40.0)
    right = _site_on_sphere(0.0, 40.0)
    poses, _ = _place(
        sphere,
        coil,
        Placement(vertex, 0.0, max_tilt_deg=0.0),
        Placement(vertex, 180.0, max_tilt_deg=0.0),
        Placement(left, 45.0, max_tilt_deg=0.0),
        Placement(right, 45.0, max_tilt_deg=0.0),
        Placement(left, -45.0, max_tilt_deg=0.0),
    )
    handle = [p.rotation[:, 1] for p in poses]
    np.testing.assert_allclose(handle[0], [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(handle[1], [0.0, 1.0, 0.0], atol=1e-6)
    for h, side in ((handle[2], -1.0), (handle[3], 1.0), (handle[4], 1.0)):
        assert h[1] == pytest.approx(-math.sqrt(0.5), abs=1e-6)
        assert np.sign(h[0]) == side
    np.testing.assert_allclose(handle[2] * [-1.0, 1.0, 1.0], handle[3], atol=1e-6)


@pytest.mark.parametrize("tilt_left", [-0.02, 0.02])
@pytest.mark.parametrize("tilt_right", [-0.02, 0.02])
def test_lateral_handles_mirror_above_the_ears(tilt_left, tilt_right):
    """Above an ear the scalp faces along the axis between the preauricular points, whichever way
    its normal leans off it, and a lateral handle points down the side of the head on both
    sides."""
    from cunibs.placement.contact import PressFrame
    from cunibs.placement.rest import handle_axis

    def handle(side, tilt):
        origin = np.array([side * R_MM, 0.0, 30.0])
        n0 = np.array([side, 0.0, tilt]) / math.hypot(1.0, tilt)
        t1 = np.array([0.0, 1.0, 0.0])
        frame = PressFrame(origin, t1, np.cross(n0, t1), n0)
        return handle_axis(frame, Placement(origin, 90.0), FIDUCIALS)

    left, right = handle(-1.0, tilt_left), handle(1.0, tilt_right)
    assert left[2] < -0.99 and right[2] < -0.99
    np.testing.assert_allclose(left[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(right[1], 0.0, atol=1e-12)


@pytest.mark.gpu
def test_a_midline_point_takes_only_midline_handles(sphere):
    """A point within 5 mm of the midsagittal plane has no lateral side."""
    from cunibs import Coil

    near = _site_on_sphere(0.0, 2.0)
    with pytest.raises(ValueError, match="CoilPose"):
        _place(sphere, Coil.load("MagStim_D70"), Placement(near, 30.0))


@pytest.mark.gpu
def test_handle_deg_without_fiducials_raises(sphere):
    from cunibs import Coil

    with pytest.raises(ValueError, match="fiducials"):
        _place(sphere, Coil.load("MagStim_D70"), Placement([0, 0, R_MM], 45.0), fiducials={})


def _pose_at(height: float, tilt_deg: float = 0.0) -> CoilPose:
    """The coil above the pole at ``height`` from the centre, its z axis tilted about x."""
    t = math.radians(tilt_deg)
    m = np.eye(4)
    rot = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]]
    )
    m[:3, :3] = rot @ np.diag([1.0, -1.0, -1.0])
    m[2, 3] = height
    return CoilPose(m)


@pytest.mark.gpu
def test_a_point_coil_clearance_is_its_distance_to_the_sphere(sphere):
    """A coil without a casing is measured at its dipoles: one dipole at the origin is the
    origin's distance to the polyhedral sphere, inside or out."""
    from cunibs import Coil
    from cunibs.placement.clearance import pose_clearances

    coil = Coil(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))
    poses = [_pose_at(R_MM + 5.0), _pose_at(R_MM + 0.5), _pose_at(R_MM - 3.0), _pose_at(0.0)]
    clear = pose_clearances(sphere, coil, np.stack([p.matrix for p in poses]))
    # The polyhedron lies inside the sphere by at most its chord sag.
    assert clear[0] == pytest.approx(5.0, abs=0.05)
    assert clear[1] == pytest.approx(0.5, abs=0.05)
    assert clear[2] == pytest.approx(-3.0, abs=0.05)
    assert clear[3] == pytest.approx(-R_MM, abs=0.05)


@pytest.mark.gpu
def test_seating_moves_a_pose_along_its_own_axis(sphere):
    from cunibs import Coil
    from cunibs.placement.clearance import pose_clearances, seat_poses

    coil = Coil.load("MagStim_D70")
    poses = [_pose_at(R_MM - 2.0, 10.0), _pose_at(R_MM + 30.0, -5.0)]
    seated = seat_poses(sphere, coil, poses, 4.0)
    for before, after in zip(poses, seated, strict=True):
        np.testing.assert_array_equal(after.rotation, before.rotation)
        moved = after.center_mm - before.center_mm
        assert np.linalg.norm(np.cross(moved, before.rotation[:, 2])) < 0.05
        assert after.clearance_mm == pytest.approx(4.0, abs=0.02)
    again = pose_clearances(sphere, coil, np.stack([p.matrix for p in seated]))
    np.testing.assert_allclose(again, [p.clearance_mm for p in seated], atol=1e-6)


@pytest.mark.gpu
def test_only_poses_on_or_in_the_scalp_warn(sphere):
    from cunibs import Coil
    from cunibs.placement.clearance import warn_if_intersecting

    coil = Coil.load("MagStim_D70")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_intersecting(sphere, coil, [_pose_at(R_MM + 10.0)])
    with pytest.warns(
        CoilIntersectsHeadWarning, match=r"1 of 2 coil poses.*pose 1 has scalp 4.00 mm above"
    ):
        warn_if_intersecting(sphere, coil, [_pose_at(R_MM + 10.0), _pose_at(R_MM - 5.0)])


@pytest.mark.gpu
def test_a_placement_needs_landmarks_the_subject_has(cube_mesh, synthetic_coil):
    from cunibs import Subject

    with Subject(cube_mesh) as bare:
        with pytest.raises(ValueError, match="fiducials"):
            bare.place(synthetic_coil, Placement([60, 50, 100], 45.0))
        with pytest.raises(ValueError, match="no EEG positions"):
            bare.place(synthetic_coil, Placement("C3", 45.0))


@pytest.mark.gpu
def test_a_subject_places_at_its_own_labels(cube_mesh, synthetic_coil):
    from cunibs import Subject

    subject = Subject(
        cube_mesh,
        electrodes={"top": [50.0, 50.0, 100.0]},
        fiducials={"LPA": [0.0, 50.0, 50.0], "RPA": [100.0, 50.0, 50.0]},
    )
    try:
        assert set(subject.electrodes) == {"top"}
        by_label = subject.place(synthetic_coil, Placement("top", 0.0))
        by_point = subject.place(synthetic_coil, Placement([50.0, 50.0, 100.0], 0.0))
        assert by_label == by_point
        assert by_label.site == Placement("top", 0.0)
        with pytest.raises(ValueError, match="not one of this subject's electrodes"):
            subject.place(synthetic_coil, Placement("C3", 0.0))
    finally:
        subject.free()


@pytest.mark.gpu
def test_simulate_checks_given_poses_and_trusts_placed_ones(cube_subject, synthetic_coil):
    site = Placement([50.0, 50.0, 100.0], 180.0)
    placed = cube_subject.place(synthetic_coil, site)
    sunk = placed.matrix.copy()
    sunk[2, 3] -= 10.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_site = cube_subject.simulate(synthetic_coil, site)
        from_pose = cube_subject.simulate(synthetic_coil, placed)
        lifted = placed.matrix.copy()
        lifted[2, 3] += 1.0
        cube_subject.simulate(synthetic_coil, CoilPose(lifted))
    assert from_site.pose == placed and from_site.placement == site
    assert from_site.peak_magnE() == from_pose.peak_magnE()
    with pytest.warns(CoilIntersectsHeadWarning, match="enters the head") as record:
        cube_subject.simulate(synthetic_coil, CoilPose(sunk))
    assert record[0].filename == __file__
    assert cube_subject.clearance(synthetic_coil, CoilPose(sunk)) < 0.0


@pytest.mark.gpu
@pytest.mark.parametrize("clearance", [4.0, 0.0])
def test_seat_reports_the_clearance_of_a_coil_the_map_seats_far_out(
    refined_cube_subject, cube_pose, clearance
):
    """A bent coil over a cube rests on the map of its sharp edges, further out than the
    certificate's reach, and still carries the distance it ends at."""
    from cunibs import Coil

    coil = Coil.load("MagStim_DCC")
    start = cube_pose([50.0, 50.0, 100.0], [50.0, 100.0, 100.0], 30.0)
    seated = refined_cube_subject.seat(coil, start, clearance)
    assert seated.clearance_mm >= clearance - 1e-3
    assert seated.clearance_mm == pytest.approx(
        refined_cube_subject.clearance(coil, seated), abs=1e-5
    )


@pytest.mark.gpu
def test_a_placed_pose_is_trusted_only_on_the_head_it_was_placed_on(
    cube_subject, cube_mesh, synthetic_coil
):
    """The same matrix can clear one head and enter another."""
    from cunibs import HeadMesh, Subject

    placed = cube_subject.place(synthetic_coil, Placement([50.0, 50.0, 100.0], 180.0))
    taller = HeadMesh(
        cube_mesh.nodes_mm * [1.0, 1.0, 1.2],
        cube_mesh.tet_nodes,
        cube_mesh.tet_tags,
        cube_mesh.surf_tris,
        cube_mesh.surf_tags,
    )
    with Subject(taller) as other, pytest.warns(CoilIntersectsHeadWarning):
        other.simulate(synthetic_coil, placed)


@pytest.mark.gpu
def test_a_placed_pose_and_its_result_survive_pickling(cube_subject, synthetic_coil):
    """A worker process has to be able to hand back what it simulated."""
    import copy
    import pickle

    site = Placement([50.0, 50.0, 100.0], 180.0)
    result = cube_subject.simulate(synthetic_coil, site)
    unpickled = pickle.loads(pickle.dumps(result))  # noqa: S301
    for restored in (unpickled.pose, copy.deepcopy(result.pose)):
        assert restored == result.pose
        assert (restored.clearance_mm, restored.tilt_deg, restored.site) == (
            result.pose.clearance_mm,
            result.pose.tilt_deg,
            site,
        )
        assert not restored.matrix.flags.writeable
        # The certificate stays with the original, so the copy is checked again.
        assert not restored._placed_for(synthetic_coil, cube_subject.context)
    assert result.pose._placed_for(synthetic_coil, cube_subject.context)


@pytest.mark.gpu
def test_a_mesh_without_a_scalp_solves_a_given_pose(cube_mesh, synthetic_coil, cube_pose):
    """Only placing a coil needs a scalp; a pose given as a matrix has nothing to rest on."""
    from cunibs import HeadMesh, Subject

    bare = HeadMesh(
        cube_mesh.nodes_mm,
        cube_mesh.tet_nodes,
        cube_mesh.tet_tags,
        np.zeros((0, 3), dtype=np.int32),
        np.zeros(0, dtype=np.int32),
    )
    pose = cube_pose([50.0, 50.0, 100.0], [50.0, 100.0, 100.0])
    with Subject(bare) as subject:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert subject.simulate(synthetic_coil, pose).peak_magnE() > 0.0
        with pytest.raises(ValueError, match="no scalp surface"):
            subject.clearance(synthetic_coil, pose)


@pytest.mark.gpu
@pytest.mark.reference
def test_reference_head_places_at_its_cap(reference_mesh_path):
    """The head's own cap places C3, a 45 degree handle points back and left, and the rests of a
    flat and a bent coil clear the scalp."""
    from cunibs import Coil, Subject

    with Subject.from_mesh(reference_mesh_path) as subject:
        assert "C3" in subject.electrodes and {"LPA", "RPA"} <= set(subject.fiducials)
        for name in ("MagVenture_C-B70", "MagStim_DCC"):
            coil = Coil.load(name)
            pose = subject.place(coil, Placement("C3", 45.0))
            handle = pose.rotation[:, 1]
            assert handle[0] < 0.0 and handle[1] < 0.0
            assert pose.clearance_mm >= 4.0 - 1e-3
            assert subject.clearance(coil, pose) == pytest.approx(pose.clearance_mm, abs=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"radius_mm": 0.0}, "radius_mm"),
        ({"radius_mm": -5.0}, "radius_mm"),
        ({"radius_mm": float("nan")}, "radius_mm"),
        ({"max_radius_mm": 0.0}, "radius_mm"),
        ({"max_tilt_deg": -5.0}, "max_tilt_deg"),
        ({"max_tilt_deg": 120.0}, "max_tilt_deg"),
        ({"clearance_mm": -1.0}, "clearance_mm"),
        ({"didt": float("nan")}, "didt"),
    ],
)
def test_target_rejects_options_no_search_can_use(cube_subject, synthetic_coil, options, match):
    """A window of no width would otherwise grow by half of nothing until memory ran out."""
    with pytest.raises(ValueError, match=match):
        cube_subject.target(synthetic_coil, [50.0, 50.0, 80.0], **options)


@pytest.mark.gpu
def test_placement_methods_name_the_type_they_take(cube_subject, synthetic_coil):
    from cunibs import Target

    site = Placement([50.0, 50.0, 100.0], 0.0)
    pose = cube_subject.place(synthetic_coil, site)
    with pytest.raises(TypeError, match=r"place\(\) takes a Placement"):
        cube_subject.place(synthetic_coil, pose)
    with pytest.raises(TypeError, match=r"seat\(\) takes a CoilPose"):
        cube_subject.seat(synthetic_coil, site)
    with pytest.raises(TypeError, match=r"clearance\(\) takes a CoilPose"):
        cube_subject.clearance(synthetic_coil, pose.matrix)
    with pytest.raises(TypeError, match=r"Subject\.roi"):
        cube_subject.simulate(
            synthetic_coil, pose, record_rois={"t": Target([50.0, 50.0, 80.0])}
        )


@pytest.mark.gpu
def test_target_rejects_a_coil_whose_dipoles_lie_on_its_axis(cube_subject):
    from cunibs import Coil

    with pytest.raises(ValueError, match="on its axis"):
        cube_subject.target(Coil(np.zeros((1, 3)), [[0.0, 0.0, 1.0]]), [50.0, 50.0, 80.0])


@pytest.mark.gpu
@pytest.mark.reference
@pytest.mark.slow
def test_target_returns_the_search_pose(reference_mesh_path):
    from cunibs import Coil, Subject, Target
    from cunibs.head import project_to_scalp

    coil = Coil.load("MagVenture_C-B70")
    with Subject.from_mesh(reference_mesh_path) as subject:
        proj, inward = project_to_scalp(subject, subject.electrodes["C3"])
        plan = subject.target(coil, Target(proj[0] + 20.0 * inward[0], radius_mm=10.0))
        assert plan.pose.clearance_mm >= 4.0 - 1e-3
        assert plan.pose.tilt_deg <= 20.0 + 1e-6
        np.testing.assert_array_equal(plan.pose.matrix, plan.search.pose)
        assert plan.objective == plan.search.objective
        assert plan.objective == pytest.approx(float(np.linalg.norm(plan.E)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forward = subject.simulate(coil, plan.pose, recovery="raw")
        assert forward.pose == plan.pose
