from __future__ import annotations

import dataclasses

import h5py
import numpy as np
import pytest

from cunibs import CoilPose, FieldResult, HeadMesh, Placement, metrics
from cunibs.uq import (
    SATURNINO_2019,
    ConductivityDraws,
    ConductivityUQConfig,
    ConductivityUQResult,
)


def _elements(m=6) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(m)
    return {
        "vols": rng.random(m) + 0.1,
        "tet_tags": np.repeat([2, 3], [3, m - 3]).astype(np.int32),
        "barycenters_mm": rng.standard_normal((m, 3)),
    }


def _summary(magnE, elements) -> dict[metrics.Region, metrics.FieldMetrics]:
    at = elements["vols"], elements["barycenters_mm"], elements["tet_tags"]
    return {"gray_matter": metrics.compute_metrics(magnE, *at)}


def _make_uq_result(config=None) -> ConductivityUQResult:
    rng = np.random.default_rng(1)
    n, elements = 4, _elements()
    mean = rng.random(6) + 0.5
    site = Placement([1, 2, 3], 45.0, clearance_mm=7.5)
    return ConductivityUQResult(
        placement=site,
        pose=CoilPose._placed(np.eye(4), 7.5, 2.0, site),
        coil_name="synthetic",
        didt=1e6,
        recovery="harmonic",
        summaries=_summary(mean, elements),
        arrays={
            **elements,
            "mean_magnE": mean,
            "std_magnE": rng.random(6) * 0.1,
            "sobol_first": rng.random((2, 6)),
            "sobol_total": rng.random((2, 6)),
        },
        provenance={"software": "cuNIBS", "mesh_n_nodes": 8, "solver_tolerance": 1e-5},
        draws=ConductivityDraws({2: rng.random(n) + 0.5, 3: rng.random(n) + 0.5}, config),
        samples={
            "p99.9": rng.random(n) + 1.0,
            "focality": rng.random(n),
            "center_of_gravity": rng.standard_normal((n, 3)),
            "m1": rng.random(n),
        },
    )


def _make_result(**overrides) -> FieldResult:
    rng = np.random.default_rng(2)
    magnE, elements = rng.random(6) + 0.5, _elements()
    kwargs = {
        "placement": Placement([1, 2, 3], 45.0),
        "pose": CoilPose(np.eye(4)),
        "coil_name": "synthetic",
        "didt": 1.5e6,
        "recovery": "raw",
        "summaries": _summary(magnE, elements),
        "arrays": {
            **elements,
            "magnE": magnE,
            "E": rng.standard_normal((6, 3)),
            "v": rng.standard_normal(4),
        },
        "provenance": {"software": "cuNIBS", "mesh_n_nodes": 4, "solver_tolerance": 1e-5},
        "iterations": 9,
        "relative_residual": 4e-6,
        "n_nodes": 4,
        "roi_means": {"m1": 0.5},
    }
    return FieldResult(**{**kwargs, **overrides})


def _assert_same(got, want, name="result"):
    """Equality through nested mappings and arrays, in value and type."""
    assert type(got) is type(want), name
    if isinstance(want, dict):
        assert got.keys() == want.keys(), name
        for key, value in want.items():
            _assert_same(got[key], value, f"{name}[{key!r}]")
    elif isinstance(want, np.ndarray):
        assert got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)
    else:
        assert got == want, name


@pytest.mark.parametrize("make", [_make_result, _make_uq_result], ids=["field", "uq"])
def test_a_result_round_trips(tmp_path, make):
    r = make()
    r.save(tmp_path / "result.h5")
    loaded = type(r).load(tmp_path / "result.h5")
    for f in dataclasses.fields(r):
        if f.name != "draws":
            _assert_same(getattr(loaded, f.name), getattr(r, f.name), f.name)
    pose = loaded.pose
    assert (pose.clearance_mm, pose.tilt_deg) == (r.pose.clearance_mm, r.pose.tilt_deg)


@pytest.mark.parametrize("config", [None, ConductivityUQConfig(SATURNINO_2019, 4, 7)])
def test_the_draws_of_a_result_round_trip(tmp_path, config):
    r = _make_uq_result(config)
    r.save(tmp_path / "uq.h5")
    loaded = ConductivityUQResult.load(tmp_path / "uq.h5").draws
    assert loaded.tags == r.draws.tags == (2, 3)
    np.testing.assert_array_equal(loaded.sigma, r.draws.sigma)
    assert loaded.config == config


def test_a_field_an_older_file_lacks_is_reported_as_corrupt(tmp_path):
    path = tmp_path / "result.h5"
    _make_result().save(path)
    with h5py.File(path, "r+") as f:
        del f.attrs["iterations"]
    with pytest.raises(ValueError, match=r"corrupt field result file: .*iterations"):
        FieldResult.load(path)


def _nodal(**arrays) -> dict[str, np.ndarray]:
    return {**_make_result().arrays, **arrays}


def _make_nodal_result() -> FieldResult:
    """A tissue-slot result: 4 nodes, one of which carries both a gray-matter and a CSF slot."""
    return _make_result(
        recovery="harmonic",
        arrays=_nodal(
            E_slots=np.arange(15, dtype=np.float32).reshape(5, 3),
            slot_node=np.array([0, 1, 1, 2, 3], dtype=np.int32),
            slot_tag=np.array([2, 2, 3, 3, 2], dtype=np.int32),
        ),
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
    with pytest.raises(ValueError, match="one value per tissue"):
        r.nodal_field("all")


def test_a_node_slot_field_resolves_a_region_from_the_connectivity():
    r = _make_result(
        recovery="spr_global",
        arrays=_nodal(
            E_slots=np.arange(12, dtype=np.float32).reshape(4, 3),
            slot_node=np.arange(4, dtype=np.int32),
            tet_nodes=np.array([[0, 1, 2, 1]] * 3 + [[1, 2, 3, 1]] * 3, dtype=np.int32),
        ),
    )
    gray = r.nodal_field("gray_matter")
    np.testing.assert_array_equal(gray[:3], r.E_slots[:3])
    assert np.isnan(gray[3]).all()
    np.testing.assert_array_equal(r.nodal_field("all"), r.E_slots)


@pytest.mark.parametrize(
    "request_",
    [
        Placement("C3", 45.0, clearance_mm=7.5, max_tilt_deg=10.0),
        Placement([1, 2, 3], -30.0),
        CoilPose._placed(np.eye(4), 4.0005, 3.25, Placement("C3", 45.0)),
    ],
    ids=["label", "point", "pose"],
)
def test_the_request_and_its_pose_round_trip(tmp_path, request_):
    pose = request_ if isinstance(request_, CoilPose) else CoilPose(np.eye(4))
    path = tmp_path / "result.h5"
    _make_result(placement=request_, pose=pose).save(path)
    loaded = FieldResult.load(path)
    assert loaded.placement == request_ and loaded.pose == pose
    assert (loaded.pose.clearance_mm, loaded.pose.tilt_deg, loaded.pose.site) == (
        pose.clearance_mm,
        pose.tilt_deg,
        pose.site,
    )


@pytest.mark.parametrize("make", [_make_result, _make_uq_result], ids=["field", "uq"])
def test_a_file_of_another_format_version_is_refused_by_name(tmp_path, make):
    path = tmp_path / "result.h5"
    make().save(path)
    with h5py.File(path, "r+") as f:
        f.attrs["format_version"] = 99
    with pytest.raises(ValueError, match=r"format version 99 is not readable.*reads version 2"):
        type(make()).load(path)


def test_a_file_of_another_kind_is_refused_by_name(tmp_path, cube_mesh):
    _make_result().save(tmp_path / "field.h5")
    _make_uq_result().save(tmp_path / "uq.h5")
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


def test_names_with_a_slash_survive_a_round_trip(tmp_path):
    """HDF5 reads a slash in a name as a path."""
    path = tmp_path / "result.h5"
    means = {"m1/left": 0.5, "50%2F": 0.25}
    _make_result(roi_means=means).save(path)
    assert FieldResult.load(path).roi_means == means

    samples = {"m1/left": np.arange(4.0), "m1/right": np.arange(4.0) + 1.0, "./sma": np.ones(4)}
    dataclasses.replace(_make_uq_result(), samples=samples).save(path)
    _assert_same(ConductivityUQResult.load(path).samples, samples)


@pytest.mark.parametrize(
    ("make", "name", "flag"),
    [
        (_make_result, "magnE", "magnitude=True"),
        (_make_result, "E_slots", "nodal=True"),
        (_make_uq_result, "cov_magnE", "moments=True"),
        (_make_uq_result, "sobol_maps", "sobol_maps=True"),
    ],
)
def test_an_array_the_run_did_not_keep_names_the_flag_that_keeps_it(make, name, flag):
    r = dataclasses.replace(make(), arrays={})
    assert not hasattr(r, name)
    with pytest.raises(AttributeError, match=flag):
        getattr(r, name)


def test_metrics_of_a_loaded_result(tmp_path):
    """Gray matter needs no kept array, and another region is summarised from the map."""
    r = _make_uq_result()
    r.save(tmp_path / "uq.h5")
    loaded = ConductivityUQResult.load(tmp_path / "uq.h5")
    csf = loaded.arrays["tet_tags"] == 3
    assert loaded.mean_field_metrics("csf")["peak_magnE"] == r.mean_magnE[csf].max()

    lean = _make_result(arrays={})
    lean.save(tmp_path / "field.h5")
    loaded = FieldResult.load(tmp_path / "field.h5")
    _assert_same(loaded.summary, lean.summary)
    with pytest.raises(AttributeError, match="magnitude=True"):
        loaded.summary_for("csf")
    with pytest.raises(ValueError, match="holds no gray matter"):
        _ = _make_result(summaries={}).summary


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
    assert loaded.provenance == result.provenance
    assert loaded.iterations == result.iterations > 0
    assert loaded.relative_residual == result.relative_residual
