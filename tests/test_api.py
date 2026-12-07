"""Public API contracts: return shapes, dispatch rules, and every documented error path."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import cunibs
from cunibs import CoilPose, Placement, metrics
from cunibs.adm import Target
from cunibs.simulation import FieldResult


def _field_result(**overrides) -> FieldResult:
    rng = np.random.default_rng(0)
    m, n = 12, 8
    magnE = rng.random(m) + 0.1
    vols = rng.random(m) + 0.1
    tet_tags = np.array([2] * 8 + [3] * 4, dtype=np.int32)
    barycenters_mm = rng.standard_normal((m, 3))
    kwargs = {
        "summary": metrics.compute_metrics(
            magnE, vols, barycenters_mm, tet_tags, region="gray_matter"
        ),
        "magnE": magnE,
        "E": rng.standard_normal((m, 3)),
        "v": rng.standard_normal(n),
        "placement": Placement("C3", 45.0),
        "pose": CoilPose(np.eye(4)),
        "coil_name": "synthetic",
        "didt": 1e6,
        "vols": vols,
        "tet_tags": tet_tags,
        "barycenters_mm": barycenters_mm,
    }
    return FieldResult(**{**kwargs, **overrides})


def test_all_exports_importable():
    assert cunibs.__all__
    for name in cunibs.__all__:
        assert hasattr(cunibs, name), name
    assert isinstance(cunibs.__version__, str) and cunibs.__version__


def test_placement_does_not_alias_its_inputs():
    center = np.array([1.0, 2.0, 3.0])
    p = Placement(center, 45.0)
    center += 10.0
    np.testing.assert_array_equal(p.center, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("bad", [[1, 2], [1, 2, 3, 4], [[1, 2], [3, 4]], []])
def test_placement_rejects_non_3vector(bad):
    with pytest.raises(ValueError):
        Placement(bad, 45.0)


def test_placement_takes_an_angle_not_a_point():
    """A handle point would otherwise read as nonsense degrees."""
    with pytest.raises(TypeError, match="CoilPose"):
        Placement([1, 2, 3], [4, 5, 6])  # ty:ignore[invalid-argument-type]


@pytest.mark.parametrize("label", ["Cz", "FCz", "Fpz", "Oz"])
def test_a_midline_label_takes_only_midline_handles(label):
    """A midline site has no lateral side, so only posterior and anterior handles are defined."""
    for angle in (0.0, 180.0, -180.0, 360.0):
        assert Placement(label, angle).handle_deg == angle
    with pytest.raises(ValueError, match="CoilPose"):
        Placement(label, 45.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_placement_rejects_non_finite_values(bad):
    with pytest.raises(ValueError, match="must be"):
        Placement([bad, 0, 0], 45.0)
    with pytest.raises(ValueError, match="must be"):
        Placement("C3", bad)
    with pytest.raises(ValueError, match="must be"):
        Placement("C3", 45.0, clearance_mm=bad)
    with pytest.raises(ValueError, match="must lie in"):
        Placement("C3", 45.0, max_tilt_deg=bad)


@pytest.mark.parametrize(("kw", "value"), [("clearance_mm", -1.0), ("max_tilt_deg", 90.0)])
def test_placement_rejects_out_of_range_options(kw, value):
    with pytest.raises(ValueError):
        Placement("C3", 45.0, **{kw: value})


def test_placement_accepts_any_shape_holding_three_values():
    p = Placement(np.array([[1.0], [2.0], [3.0]]), 45.0)
    np.testing.assert_array_equal(p.center, [1, 2, 3])


def test_placement_is_frozen_and_float64():
    p = Placement((1, 2, 3), 45)
    assert p.center.dtype == np.float64
    assert p.center.flags.c_contiguous
    assert p.handle_deg == 45.0 and isinstance(p.handle_deg, float)
    assert p.clearance_mm == 4.0 and p.max_tilt_deg == 20.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.clearance_mm = 9.0  # ty:ignore[invalid-assignment]


def _pose(t=(1.0, 2.0, 3.0)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = t
    return m


def test_coil_pose_keeps_a_read_only_copy_of_its_matrix():
    m = _pose()
    pose = CoilPose(m)
    m[0, 3] = 99.0
    np.testing.assert_array_equal(pose.center_mm, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="read-only"):
        pose.matrix[0, 3] = 5.0
    assert pose.clearance_mm is None and pose.tilt_deg is None and pose.site is None
    np.testing.assert_array_equal(np.asarray(pose), _pose())


@pytest.mark.parametrize("decimals", [4, 5, 6])
def test_coil_pose_takes_a_rotation_written_to_a_few_decimals(decimals):
    """A text export of a pose holds its rotation to a few digits; the pose is the nearest one."""
    rng = np.random.default_rng(decimals)
    for _ in range(200):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        m = np.eye(4)
        m[:3, :3] = np.round(q * np.sign(np.linalg.det(q)), decimals)
        m[:3, 3] = rng.standard_normal(3) * 50.0
        pose = CoilPose(m)
        rot = pose.rotation
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(rot, m[:3, :3], atol=2.0 * 10.0**-decimals)
        np.testing.assert_array_equal(pose.center_mm, m[:3, 3])


def test_coil_pose_keeps_a_rotation_orthonormal_to_fp32_bit_for_bit():
    """The device places poses in fp32, and their clearance was measured at them."""
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))
    m = np.eye(4)
    m[:3, :3] = (q * np.sign(np.linalg.det(q))).astype(np.float32)
    np.testing.assert_array_equal(CoilPose(m).matrix, m)


@pytest.mark.parametrize(
    "bad",
    [
        np.eye(3),
        np.diag([1.0, 1.0, -1.0, 1.0]),
        np.diag([2.0, 1.0, 1.0, 1.0]),
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1.0]]),
        np.full((4, 4), np.nan),
    ],
    ids=["3x3", "reflection", "scaled", "last-row", "nan"],
)
def test_coil_pose_rejects_what_is_not_a_rigid_pose(bad):
    with pytest.raises(ValueError, match="coil pose"):
        CoilPose(bad)


def test_coil_poses_compare_and_hash_by_matrix():
    a, b = CoilPose(_pose()), CoilPose(_pose())
    assert a == b and hash(a) == hash(b)
    assert a != CoilPose(_pose((1.0, 2.0, 4.0)))
    assert a != "a pose"


def test_precomputed_summary_answers_the_default_region_without_arrays():
    """The device-side summary is what makes a bare result useful; no magnE needed."""
    r = _field_result(magnE=None, E=None, v=None, vols=None, tet_tags=None, barycenters_mm=None)
    assert r.peak_magnE() == r.summary["peak_magnE"]
    assert r.focality(0.5) == r.summary["focality_m3"]["0.5"]
    np.testing.assert_array_equal(r.peak_location_mm(), r.summary["peak_location_mm"])
    np.testing.assert_array_equal(r.center_of_gravity_mm(), r.summary["center_of_gravity_mm"])


@pytest.mark.parametrize("region", ["csf", "all"])  # the tissues _field_result() contains
def test_non_default_region_needs_the_magnitude(region):
    bare = _field_result(magnE=None, vols=None, tet_tags=None, barycenters_mm=None)
    with pytest.raises(ValueError, match="magnitude=True"):
        bare.peak_magnE(region)
    # With magnE retained the same call is computed on demand.
    full = _field_result()
    mask = metrics.region_mask(full.tet_tags, region)
    assert full.peak_magnE(region) == full.magnE[mask].max()


def test_non_default_focality_fraction_needs_the_magnitude():
    bare = _field_result(magnE=None, vols=None, tet_tags=None, barycenters_mm=None)
    assert bare.focality(0.5) == bare.summary["focality_m3"]["0.5"]  # precomputed
    with pytest.raises(ValueError, match="magnitude=True"):
        bare.focality(0.3)


@pytest.mark.parametrize("frac", [0.25, 0.5, 0.9])
def test_field_result_focality_matches_metrics(frac):
    r = _field_result()
    mask = metrics.region_mask(r.tet_tags, "gray_matter")
    assert r.focality(frac) == pytest.approx(metrics.focality(r.magnE, r.vols, mask, frac))


def test_field_result_peak_matches_metrics():
    r = _field_result()
    mask = metrics.region_mask(r.tet_tags, "csf")
    assert r.peak_magnE("csf") == r.magnE[mask].max()
    np.testing.assert_array_equal(
        r.peak_location_mm("csf"), r.barycenters_mm[mask][np.argmax(r.magnE[mask])]
    )


def test_summary_for_is_cached_per_region():
    r = _field_result()
    assert r.summary_for("gray_matter") is r.summary  # the precomputed one, not recomputed
    assert r.summary_for("csf") is r.summary_for("csf")


def test_field_result_unknown_region_raises():
    r = _field_result()
    with pytest.raises(ValueError, match="Unknown region"):
        r.peak_magnE("bone")  # ty:ignore[invalid-argument-type]


@pytest.mark.gpu
def test_iter_simulate_empty_sequence_yields_nothing(cube_subject, synthetic_coil):
    assert list(cube_subject.iter_simulate(synthetic_coil, [])) == []


@pytest.mark.gpu
def test_simulate_matches_iter_simulate_of_one(cube_subject, synthetic_coil):
    pl = Placement([50, 50, 100], 180.0)
    single = cube_subject.simulate(synthetic_coil, pl)
    (streamed,) = cube_subject.iter_simulate(synthetic_coil, [pl])
    assert isinstance(single, FieldResult) and isinstance(streamed, FieldResult)
    assert single.peak_magnE() == streamed.peak_magnE()


@pytest.mark.gpu
def test_simulate_rejects_a_sequence(cube_subject, synthetic_coil):
    """The eager N-result list is the OOM footgun; sequences must go through the generator."""
    pl = Placement([50, 50, 100], 180.0)
    for placements in ([pl], (pl,), []):
        with pytest.raises(TypeError, match="iter_simulate"):
            cube_subject.simulate(synthetic_coil, placements)


@pytest.mark.gpu
def test_iter_simulate_validates_eagerly(cube_subject, synthetic_coil):
    """Bad arguments raise at the call, not at the first next().

    Both generators are thin validating wrappers around an inner generator function, so a
    caller sees the error where they made the mistake rather than at the consumption site.
    Note there is no next() below.
    """
    pl = Placement([50, 50, 100], 180.0)
    cfg = cunibs.ConductivityUQConfig(n_samples=2, seed=0)

    # A bare Placement: list(placements) alone would say only 'not iterable'.
    with pytest.raises(TypeError, match="sequence of placements"):
        cube_subject.iter_simulate(synthetic_coil, pl)
    with pytest.raises(TypeError, match="sequence of placements"):
        cube_subject.iter_simulate_conductivity_uq(synthetic_coil, pl, cfg)


@pytest.mark.gpu
def test_simulate_conductivity_uq_rejects_a_sequence(cube_subject, synthetic_coil):
    cfg = cunibs.ConductivityUQConfig(n_samples=2, seed=0)
    pl = Placement([50, 50, 100], 180.0)
    with pytest.raises(TypeError, match="iter_simulate_conductivity_uq"):
        cube_subject.simulate_conductivity_uq(synthetic_coil, [pl], cfg)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (([float("nan"), 0.0, 0.0],), {}),
        (([float("inf"), 0.0, 0.0],), {}),
        (([0.0, 0.0, 0.0],), {"radius_mm": -1.0}),
        (([0.0, 0.0, 0.0],), {"radius_mm": float("nan")}),
        (([0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]), {}),
        (([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), {}),
    ],
)
def test_target_rejects_what_would_select_an_arbitrary_element(args, kwargs):
    with pytest.raises(ValueError, match="must be"):
        Target(*args, **kwargs)


def test_placements_compare_and_hash_by_value():
    a = Placement([1.0, 2.0, 3.0], 45.0)
    same = Placement((1, 2, 3), 45, clearance_mm=4.0)
    assert a == same and hash(a) == hash(same)
    assert a != Placement([1.0, 2.0, 3.0], 45.0, clearance_mm=5.0)
    assert a != "a placement"
    assert len({a, same}) == 1
    assert Placement("C3", 45) == Placement("C3", 45.0)
    assert Placement("C3", 45) != Placement("C4", 45)


def test_placement_arrays_cannot_drift_from_its_hash():
    a = Placement([1.0, 2.0, 3.0], 45.0)
    with pytest.raises(ValueError, match="read-only"):
        a.center[0] = 5.0


def test_field_results_compare_by_identity():
    a, b = _field_result(), _field_result()
    assert a != b
    assert [a].count(a) == 1
