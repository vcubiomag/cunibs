from __future__ import annotations

import dataclasses

import h5py
import numpy as np
import pytest

from cunibs import CoilPose, Placement, metrics
from cunibs.simulation import FieldResult
from cunibs.uq import ConductivityUQResult


def _make_uq_result(*, with_rois: bool) -> ConductivityUQResult:
    rng = np.random.default_rng(1)
    m, n = 6, 4
    mean = rng.random(m) + 0.5
    std = rng.random(m) * 0.1
    r = ConductivityUQResult(
        mean_magnE=mean,
        std_magnE=std,
        cov_magnE=std / mean,
        n_samples=n,
        perturbed_tags=(2, 3),
        sigma_samples=rng.random((n, 2)) + 0.5,
        vols=rng.random(m) + 0.1,
        tet_tags=np.array([2, 2, 2, 3, 3, 3], dtype=np.int32),
        barycenters_mm=rng.standard_normal((m, 3)),
        placement=Placement([1, 2, 3], 45.0, clearance_mm=7.5),
        coil_name="synthetic",
        didt=1e6,
        peak_samples=rng.random(n) + 1.0,
        focality_samples=rng.random(n),
        peak_location_samples=rng.standard_normal((n, 3)),
        roi_samples={"m1": rng.random(n), "sma": rng.random(n)} if with_rois else {},
    )
    # Subject attaches this on the device; a hand-built result reduces on the host.
    return dataclasses.replace(r, summary=r.compute_summary())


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
        transform=np.eye(4),
        placement=Placement([1, 2, 3], 45.0),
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
    assert loaded.pose == CoilPose(r.transform) and loaded.pose.clearance_mm is None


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


def test_recovery_defaults_to_raw_for_a_file_without_the_attribute(tmp_path):
    """A file with no recovery attribute holds a raw field, whatever the current default is."""
    r = _make_result()
    path = tmp_path / "old.h5"
    r.save(path)
    with h5py.File(path, "r+") as h5f:
        del h5f.attrs["recovery"]
    assert FieldResult.load(path).recovery == "raw"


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
    r = dataclasses.replace(_make_result(), placement=request_)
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
        assert f.attrs["format_version"] == 1


def test_field_result_format_version_mismatch_raises(tmp_path):
    path = tmp_path / "result.h5"
    _make_result().save(path)
    with h5py.File(path, "r+") as f:
        f.attrs["format_version"] = 99
    with pytest.raises(ValueError, match=r"99.*expected 1"):
        FieldResult.load(path)


def test_field_result_missing_format_version_raises(tmp_path):
    """Files written before the version attribute existed read back as version 0."""
    path = tmp_path / "result.h5"
    _make_result().save(path)
    with h5py.File(path, "r+") as f:
        del f.attrs["format_version"]
    with pytest.raises(ValueError, match="version 0"):
        FieldResult.load(path)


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
    for name in ("peak_samples", "focality_samples", "peak_location_samples"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)
    assert loaded.placement == r.placement


def test_uq_result_roundtrip_with_record_rois(tmp_path):
    r = _make_uq_result(with_rois=True)
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path)
    assert set(loaded.roi_samples) == {"m1", "sma"}
    for key, value in r.roi_samples.items():
        np.testing.assert_array_equal(loaded.roi_samples[key], value)
    for name in ("peak_samples", "focality_samples", "peak_location_samples"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(r, name), err_msg=name)


def test_roi_names_with_a_slash_survive_a_roundtrip(tmp_path):
    """HDF5 reads a slash as a group, which must not cost the ROI its name or its data."""
    path = tmp_path / "result.h5"
    field = dataclasses.replace(_make_result(), roi_means={"m1/left": 0.5, "sma": 0.25})
    field.save(path)
    assert FieldResult.load(path).roi_means == field.roi_means

    samples = {"m1/left": np.arange(4.0), "m1/right": np.arange(4.0) + 1.0, "sma": np.ones(4)}
    uq = dataclasses.replace(_make_uq_result(with_rois=False), roi_samples=samples)
    uq.save(path)
    loaded = ConductivityUQResult.load(path).roi_samples
    assert set(loaded) == set(samples)
    for name, values in samples.items():
        np.testing.assert_array_equal(loaded[name], values, err_msg=name)


def test_uq_result_format_version_mismatch_raises(tmp_path):
    """The UQ format version is tracked independently of the FieldResult one."""
    path = tmp_path / "uq.h5"
    _make_uq_result(with_rois=False).save(path)
    with h5py.File(path, "r+") as f:
        f.attrs["format_version"] = 2
    with pytest.raises(ValueError, match="version 2 is not readable"):
        ConductivityUQResult.load(path)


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


def test_uq_result_needs_a_summary_to_save(tmp_path):
    r = dataclasses.replace(_make_uq_result(with_rois=False), summary=None)
    with pytest.raises(ValueError, match="compute_summary"):
        r.save(tmp_path / "uq.h5")


def test_uq_summary_from_loaded_result(tmp_path):
    r = _make_uq_result(with_rois=True)
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path)
    _assert_same_metrics(loaded.summary.mean_field, r.summary.mean_field)
    assert loaded.summary.max_local_cov == r.summary.max_local_cov


@pytest.mark.realmesh
def test_provenance_ties_a_saved_result_to_its_inputs(
    patch_subject, patch_mesh, d70_coil, patch_placement, tmp_path
):
    """A saved result has to say what produced it, or it cannot be tied to a head model.

    The attribute names follow the openPMD base standard, which is the established convention for
    a simulation code stamping HDF5, and they sit at the root beside the inputs already written
    there rather than in a group of their own.
    """
    result = patch_subject.simulate(d70_coil, patch_placement)
    path = tmp_path / "prov.h5"
    result.save(path)

    with h5py.File(path, "r") as h5f:
        attrs = dict(h5f.attrs)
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


@pytest.mark.realmesh
def test_a_file_without_provenance_still_loads(
    patch_subject, d70_coil, patch_placement, tmp_path
):
    """A file that carries no provenance attributes stays readable, reporting None."""
    path = tmp_path / "old.h5"
    patch_subject.simulate(d70_coil, patch_placement).save(path)
    with h5py.File(path, "a") as h5f:
        for key in list(h5f.attrs):
            if key not in (
                "format_version",
                "recovery",
                "coil_name",
                "didt",
            ):
                del h5f.attrs[key]

    loaded = FieldResult.load(path)
    assert loaded.provenance is None
    assert loaded.iterations is None and loaded.relative_residual is None
    assert loaded.coil_name and loaded.summary["peak_magnE"] > 0.0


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
    with pytest.raises(ValueError, match="dataset lengths differ"):
        FieldResult.load(path)
