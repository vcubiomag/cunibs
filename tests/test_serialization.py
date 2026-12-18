from __future__ import annotations

import dataclasses

import h5py
import numpy as np
import pytest

from cunibs import CoilPose, HeadMesh, Placement, metrics
from cunibs.simulation import FieldResult
from cunibs.uq import ConductivityUQResult


def _make_uq_result(*, with_rois: bool) -> ConductivityUQResult:
    rng = np.random.default_rng(1)
    m, n = 6, 4
    mean = rng.random(m) + 0.5
    std = rng.random(m) * 0.1
    vols = rng.random(m) + 0.1
    tags = np.array([2, 2, 2, 3, 3, 3], dtype=np.int32)
    bary = rng.standard_normal((m, 3))
    return ConductivityUQResult(
        mean_magnE=mean,
        std_magnE=std,
        cov_magnE=std / mean,
        mean_field=metrics.compute_metrics(mean, vols, bary, tags),
        n_samples=n,
        perturbed_tags=(2, 3),
        sigma_samples=rng.random((n, 2)) + 0.5,
        config=None,
        vols=vols,
        tet_tags=tags,
        barycenters_mm=bary,
        placement=Placement([1, 2, 3], 45.0, clearance_mm=7.5),
        pose=CoilPose._placed(
            np.eye(4), 7.5, 2.0, Placement([1, 2, 3], 45.0, clearance_mm=7.5)
        ),
        coil_name="synthetic",
        didt=1e6,
        percentile_samples={"p99.9": rng.random(n) + 1.0},
        focality_samples=rng.random(n),
        center_of_gravity_samples=rng.standard_normal((n, 3)),
        roi_samples={"m1": rng.random(n), "sma": rng.random(n)} if with_rois else {},
    )


def _make_result() -> FieldResult:
    rng = np.random.default_rng(2)
    m, n = 6, 4
    magnE = rng.random(m) + 0.5
    vols = rng.random(m) + 0.1
    tet_tags = np.array([2, 2, 2, 3, 3, 3], dtype=np.int32)
    barycenters_mm = rng.standard_normal((m, 3))
    return FieldResult(
        summary=metrics.compute_metrics(
            magnE, vols, barycenters_mm, tet_tags, region="gray_matter"
        ),
        magnE=magnE,
        E=rng.standard_normal((m, 3)),
        v=rng.standard_normal(n),
        placement=Placement([1, 2, 3], 45.0),
        pose=CoilPose(np.eye(4)),
        coil_name="synthetic",
        didt=1.5e6,
        vols=vols,
        tet_tags=tet_tags,
        barycenters_mm=barycenters_mm,
    )


def test_fieldresult_hdf5_roundtrip(tmp_path):
    r = _make_result()
    path = tmp_path / "result.h5"
    r.save(path)
    loaded = FieldResult.load(path)

    for name in ("E", "magnE", "v", "transform", "vols", "tet_tags", "barycenters_mm"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)
    assert loaded.coil_name == "synthetic"
    assert loaded.didt == 1.5e6
    assert loaded.placement == r.placement
    assert loaded.pose == r.pose and loaded.pose.clearance_mm is None
    assert loaded.provenance is None and loaded.iterations is None and loaded.roi_means == {}


def _make_nodal_result() -> FieldResult:
    """A tissue-slot result: 4 nodes, one of which carries both a gray-matter and a CSF slot."""
    r = _make_result()
    return dataclasses.replace(
        r,
        recovery="harmonic",
        n_nodes=4,
        E_slots=np.arange(15, dtype=np.float32).reshape(5, 3),
        slot_node=np.array([0, 1, 1, 2, 3], dtype=np.int32),
        slot_tag=np.array([2, 2, 3, 3, 2], dtype=np.int32),
    )


def test_nodal_fields_survive_roundtrip(tmp_path):
    r = _make_nodal_result()
    path = tmp_path / "nodal.h5"
    r.save(path)
    loaded = FieldResult.load(path)

    for name in ("E_slots", "slot_node", "slot_tag"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)
    assert loaded.recovery == "harmonic"
    assert loaded.n_nodes == 4
    # The whole point of carrying the slot maps: the field survives as a per-node answer.
    np.testing.assert_array_equal(
        loaded.nodal_field("gray_matter"), r.nodal_field("gray_matter")
    )


def test_nodal_field_resolves_each_tissue_to_its_own_slot():
    """Node 1 has a slot in each tissue, so the two regions must disagree there."""
    r = _make_nodal_result()
    gray = r.nodal_field("gray_matter")
    csf = r.nodal_field("csf")
    assert gray.shape == (4, 3)
    np.testing.assert_array_equal(gray[1], r.E_slots[1])
    np.testing.assert_array_equal(csf[1], r.E_slots[2])
    # Node 0 is gray only, so CSF cannot reach it.
    assert np.isnan(csf[0]).all()
    assert not np.isnan(gray[0]).any()


def test_a_node_slot_field_resolves_a_region_after_a_roundtrip(tmp_path):
    """With slots on plain nodes, the region comes from the connectivity the file carries."""
    r = dataclasses.replace(
        _make_result(),
        recovery="spr_global",
        n_nodes=4,
        E_slots=np.arange(12, dtype=np.float32).reshape(4, 3),
        slot_node=np.arange(4, dtype=np.int32),
        tet_nodes=np.array([[0, 1, 2, 1]] * 3 + [[1, 2, 3, 1]] * 3, dtype=np.int32),
    )
    path = tmp_path / "nodal.h5"
    r.save(path)
    gray = FieldResult.load(path).nodal_field("gray_matter")
    np.testing.assert_array_equal(gray[:3], r.E_slots[:3])
    assert np.isnan(gray[3]).all()


def _assert_same_metrics(got, want):
    assert got.keys() == want.keys()
    for key, value in want.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[key], value, err_msg=key)
        else:
            assert got[key] == value, key


def test_metrics_survive_roundtrip(tmp_path):
    r = _make_result()
    path = tmp_path / "result.h5"
    r.save(path)
    _assert_same_metrics(FieldResult.load(path).summary, r.summary)


@pytest.mark.parametrize(
    "request_",
    [
        Placement("C3", 45.0, clearance_mm=7.5, max_tilt_deg=10.0),
        Placement([1, 2, 3], -30.0),
        CoilPose(np.eye(4)),
    ],
    ids=["label", "point", "pose"],
)
def test_placement_request_roundtrips(tmp_path, request_):
    pose = request_ if isinstance(request_, CoilPose) else CoilPose(np.eye(4))
    r = dataclasses.replace(_make_result(), placement=request_, pose=pose)
    path = tmp_path / "result.h5"
    r.save(path)
    assert FieldResult.load(path).placement == request_


def test_a_placed_pose_keeps_its_clearance_and_tilt(tmp_path):
    site = Placement("C3", 45.0)
    pose = CoilPose._placed(np.eye(4), 4.0005, 3.25, site)
    r = dataclasses.replace(_make_result(), placement=site, pose=pose)
    path = tmp_path / "result.h5"
    r.save(path)
    loaded = FieldResult.load(path).pose
    assert loaded == pose
    assert (loaded.clearance_mm, loaded.tilt_deg, loaded.site) == (4.0005, 3.25, site)


def test_field_result_datasets_are_gzipped(tmp_path):
    path = tmp_path / "result.h5"
    _make_result().save(path)
    with h5py.File(path, "r") as f:
        for name in ("E", "magnE", "v", "vols", "tet_tags", "barycenters_mm"):
            assert f[name].compression == "gzip", name


@pytest.mark.parametrize(
    ("make", "cls"),
    [
        (_make_result, FieldResult),
        (lambda: _make_uq_result(with_rois=True), ConductivityUQResult),
    ],
    ids=["field", "uq"],
)
def test_a_file_of_another_format_version_is_refused_by_name(tmp_path, make, cls):
    path = tmp_path / "result.h5"
    make().save(path)
    with h5py.File(path, "r+") as f:
        f.attrs["format_version"] = 99
    with pytest.raises(ValueError, match=r"format version 99 is not readable.*reads version 1"):
        cls.load(path)


def test_a_file_of_another_kind_is_refused_by_name(tmp_path, cube_mesh):
    _make_result().save(tmp_path / "field.h5")
    _make_uq_result(with_rois=False).save(tmp_path / "uq.h5")
    cube_mesh.save(tmp_path / "mesh.h5")
    with pytest.raises(
        ValueError, match=r"not a cuNIBS conductivity UQ result file \(it holds a f"
    ):
        ConductivityUQResult.load(tmp_path / "field.h5")
    with pytest.raises(ValueError, match="not a cuNIBS field result file"):
        FieldResult.load(tmp_path / "uq.h5")
    with pytest.raises(ValueError, match="not a cuNIBS field result file"):
        FieldResult.load(tmp_path / "mesh.h5")
    with pytest.raises(ValueError, match="not a cuNIBS mesh file"):
        HeadMesh.load(tmp_path / "field.h5")


def test_uq_result_roundtrip_without_record_rois(tmp_path):
    r = _make_uq_result(with_rois=False)
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path)
    for name in ("mean_magnE", "std_magnE", "cov_magnE", "vols", "tet_tags", "sigma_samples"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)
    assert loaded.n_samples == r.n_samples
    assert loaded.perturbed_tags == (2, 3)
    assert loaded.roi_samples == {}
    # Per-draw arrays are not tied to record_rois; they survive a round trip regardless.
    for name in ("focality_samples", "center_of_gravity_samples"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)
    np.testing.assert_array_equal(
        loaded.percentile_samples["p99.9"], r.percentile_samples["p99.9"]
    )
    assert loaded.placement == r.placement
    assert loaded.pose == r.pose
    assert (loaded.pose.clearance_mm, loaded.pose.tilt_deg) == (7.5, 2.0)
    assert (loaded.coil_name, loaded.didt, loaded.recovery) == (r.coil_name, r.didt, r.recovery)


def test_uq_result_roundtrip_with_record_rois(tmp_path):
    r = _make_uq_result(with_rois=True)
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path)
    assert set(loaded.roi_samples) == {"m1", "sma"}
    for key, value in r.roi_samples.items():
        np.testing.assert_array_equal(loaded.roi_samples[key], value)
    for name in ("focality_samples", "center_of_gravity_samples"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)
    np.testing.assert_array_equal(
        loaded.percentile_samples["p99.9"], r.percentile_samples["p99.9"]
    )


def test_roi_names_with_a_slash_survive_a_roundtrip(tmp_path):
    """HDF5 reads a slash in a dataset's name as a group, so ROI names are stored as data."""
    path = tmp_path / "result.h5"
    field = dataclasses.replace(_make_result(), roi_means={"m1/left": 0.5, "": 0.25})
    field.save(path)
    assert list(FieldResult.load(path).roi_means.items()) == list(field.roi_means.items())

    samples = {"m1/left": np.arange(4.0), "m1/right": np.arange(4.0) + 1.0, "./sma": np.ones(4)}
    uq = dataclasses.replace(_make_uq_result(with_rois=False), roi_samples=samples)
    uq.save(path)
    loaded = ConductivityUQResult.load(path).roi_samples
    assert list(loaded) == list(samples)
    for name, values in samples.items():
        np.testing.assert_array_equal(loaded[name], values, err_msg=name)


@pytest.mark.parametrize(
    ("r", "kept", "dropped"),
    [
        (_make_result(), "magnE", ("E", "v")),
        (
            _make_uq_result(with_rois=False),
            "sigma_samples",
            ("mean_magnE", "std_magnE", "cov_magnE"),
        ),
    ],
    ids=["field", "uq"],
)
def test_unretained_arrays_are_absent_from_the_file(tmp_path, r, kept, dropped):
    cls = type(r)
    r = dataclasses.replace(r, **dict.fromkeys(dropped))
    path = tmp_path / "partial.h5"
    r.save(path)
    with h5py.File(path, "r") as f:
        assert kept in f
        for name in dropped:
            assert name not in f, name
    loaded = cls.load(path)
    np.testing.assert_array_equal(getattr(loaded, kept), getattr(r, kept))
    for name in dropped:
        assert getattr(loaded, name) is None, name


def test_uq_mean_field_from_loaded_result(tmp_path):
    r = _make_uq_result(with_rois=True)
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path)
    _assert_same_metrics(loaded.mean_field, r.mean_field)


@pytest.mark.gpu
def test_each_result_of_a_sweep_owns_its_provenance(cube_subject, synthetic_coil, cube_pose):
    """A note added to one result must not appear in the others' files."""
    poses = [cube_pose([50.0, 50.0, 100.0], [50.0, 100.0, 100.0], d) for d in (4.0, 5.0)]
    a, b = cube_subject.iter_simulate(synthetic_coil, poses)
    a.provenance["note"] = "first"
    assert "note" not in b.provenance


@pytest.mark.gpu
@pytest.mark.realmesh
def test_provenance_ties_a_saved_result_to_its_inputs(
    patch_subject, patch_mesh, d70_coil, patch_placement, tmp_path
):
    """A saved result has to say what produced it, or it cannot be tied to a head model.

    The attribute names follow the openPMD base standard, which is the established convention for
    a simulation code stamping HDF5.
    """
    result = patch_subject.simulate(d70_coil, patch_placement)
    path = tmp_path / "prov.h5"
    result.save(path)

    with h5py.File(path, "r") as h5f:
        attrs = dict(h5f["provenance"].attrs)
    assert attrs["software"] == "cuNIBS"
    for key in ("softwareVersion", "date", "mesh_content_hash", "solver_tolerance"):
        assert key in attrs, key
    # The identity is the loaded mesh's, not the Morton reordering the context holds.
    assert attrs["mesh_content_hash"] == patch_mesh.content_hash
    assert attrs["mesh_n_nodes"] == patch_mesh.n_nodes
    assert attrs["mesh_n_tets"] == patch_mesh.n_tets
    assert attrs["coil_n_dipoles"] == d70_coil.n_dipoles

    loaded = FieldResult.load(path)
    assert loaded.provenance == {k: v for k, v in result.provenance.items() if v is not None}
    assert loaded.iterations == result.iterations > 0
    assert loaded.relative_residual == result.relative_residual


def test_field_result_with_a_missing_group_is_reported_as_corrupt(tmp_path):
    path = tmp_path / "result.h5"
    _make_result().save(path)
    with h5py.File(path, "r+") as f:
        del f["summary"]["focality_m3"]
    with pytest.raises(ValueError, match="corrupt"):
        FieldResult.load(path)


def test_field_result_whose_arrays_disagree_is_reported_as_corrupt(tmp_path):
    path = tmp_path / "result.h5"
    _make_result().save(path)
    with h5py.File(path, "r+") as f:
        data = f["vols"][:-1]
        del f["vols"]
        f["vols"] = data
    with pytest.raises(ValueError, match="datasets differ in length"):
        FieldResult.load(path)
