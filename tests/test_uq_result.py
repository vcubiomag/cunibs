"""Host-side conductivity-UQ result logic: describe, Sobol indices, mean-field metrics, files.

These paths are NumPy, so a ``ConductivityUQResult`` is built directly instead of running a Monte
Carlo. Tests that draw from a config need the device for the inverse CDF.
"""

from __future__ import annotations

import dataclasses
import math

import h5py
import numpy as np
import pytest

from cunibs import Placement, metrics, uq
from cunibs.uq import ConductivityUQResult


def _result(sigma, outputs=None, config=None, gray_matter=True) -> ConductivityUQResult:
    sigma = np.asarray(sigma, dtype=np.float64)
    n, p = sigma.shape
    rng = np.random.default_rng(0)
    m = 6
    mean = rng.random(m) + 0.5
    std = rng.random(m) * 0.1
    tags = np.array([2, 2, 2, 3, 3, 3], dtype=np.int32)
    vols = np.full(m, 0.5)
    bary = rng.standard_normal((m, 3))
    return ConductivityUQResult(
        mean_magnE=mean,
        std_magnE=std,
        cov_magnE=std / mean,
        mean_field=metrics.compute_metrics(mean, vols, bary, tags) if gray_matter else None,
        n_samples=n,
        perturbed_tags=tuple(range(1, p + 1)),
        sigma_samples=sigma,
        config=config,
        vols=vols,
        tet_tags=tags,
        barycenters_mm=bary,
        placement=Placement([1, 2, 3], 45.0),
        coil_name="synthetic",
        didt=1e6,
        percentile_samples={"p99.9": rng.random(n) + 1.0} if gray_matter else {},
        focality_samples=rng.random(n) + 1.0 if gray_matter else None,
        center_of_gravity_samples=rng.standard_normal((n, 3)) if gray_matter else None,
        roi_samples={} if outputs is None else outputs,
    )


def _uniform_draws(n, p, seed=0):
    return np.random.default_rng(seed).uniform(0.1, 0.5, size=(n, p))


_RANDOM = uq.ConductivityUQConfig(n_samples=4)


def test_describe_reports_the_spread_and_its_monte_carlo_error():
    y = np.random.default_rng(1).normal(2.0, 0.1, 4000)
    d = _result(_uniform_draws(4000, 1), {"m1": y}).describe("m1")
    assert d.n == 4000 and d.unit == "V/m"
    assert d.mean == pytest.approx(y.mean())
    assert d.std == pytest.approx(y.std(ddof=1))
    assert d.cov == pytest.approx(d.std / d.mean)
    assert d.mean_se == pytest.approx(d.std / math.sqrt(4000))
    # For a normal output the delta-method error of the SD is sigma / sqrt(2n).
    assert d.std_se == pytest.approx(0.1 / math.sqrt(2 * 4000), rel=0.1)
    np.testing.assert_allclose(d.quantiles, np.quantile(y, [0.025, 0.5, 0.975]))
    assert "m1 over 4000 draws" in str(d)


def test_describe_center_of_gravity_is_the_distance_from_the_mean_centre():
    r = _result(_uniform_draws(64, 1))
    cog = r.center_of_gravity_samples
    distance = np.linalg.norm(cog - cog.mean(axis=0), axis=1)
    d = r.describe("center_of_gravity")
    assert d.unit == "mm" and d.mean == pytest.approx(distance.mean())


def test_describe_unknown_output_lists_what_is_available():
    r = _result(_uniform_draws(16, 2), {"m1": np.ones(16)})
    with pytest.raises(ValueError, match=r"\['p99.9', 'focality', 'center_of_gravity', 'm1'\]"):
        r.describe("nope")
    bare = _result(_uniform_draws(16, 2), {"m1": np.ones(16)}, gray_matter=False)
    with pytest.raises(ValueError, match=r"\['m1'\]"):
        bare.describe("focality")


def test_given_data_sobol_finds_the_driving_tissue():
    sigma = _uniform_draws(4000, 3, seed=2)
    r = _result(sigma, {"m1": sigma[:, 0] ** 3}, config=_RANDOM)
    s = r.sobol("m1")
    assert s[1].first == pytest.approx(1.0, abs=0.02)
    assert s[2].first < 0.01 and s[3].first < 0.01
    assert all(v.total is None for v in s.values())


def test_given_data_sobol_splits_an_additive_output_by_variance():
    """y = 2 x1 + x2 over equal-variance inputs: first-order indices 4/5 and 1/5."""
    sigma = _uniform_draws(20000, 2, seed=3)
    r = _result(sigma, {"m1": 2 * sigma[:, 0] + sigma[:, 1]}, config=_RANDOM)
    s = r.sobol("m1")
    assert s[1].first == pytest.approx(0.8, abs=0.02)
    assert s[2].first == pytest.approx(0.2, abs=0.02)


def test_sobol_of_a_constant_output_is_zero():
    r = _result(_uniform_draws(64, 2), {"m1": np.full(64, 3.0)}, config=_RANDOM)
    assert r.sobol("m1") == {1: uq.SobolIndex(0.0, None), 2: uq.SobolIndex(0.0, None)}


def test_sobol_refuses_draws_supplied_directly():
    r = _result(_uniform_draws(64, 2), {"m1": np.ones(64)})
    with pytest.raises(ValueError, match="supplied directly"):
        r.sobol("m1")


@pytest.mark.parametrize("n_bins", [1, 33])
def test_given_data_sobol_needs_two_draws_in_each_of_two_bins(n_bins):
    r = _result(_uniform_draws(64, 1), {"m1": np.arange(64.0)}, config=_RANDOM)
    with pytest.raises(ValueError, match="n_bins"):
        r.sobol("m1", n_bins=n_bins)


def _ishigami(sigma):
    x = (sigma - 1.5) * 2.0 * np.pi
    return (
        10.0
        + np.sin(x[:, 0])
        + 7.0 * np.sin(x[:, 1]) ** 2
        + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])
    )


# Analytic indices of the Ishigami function with a = 7, b = 0.1 on [-pi, pi]^3.
_V = 49 / 8 + 0.1 * np.pi**4 / 5 + 0.01 * np.pi**8 / 18 + 0.5
_V1 = 0.5 * (1 + 0.1 * np.pi**4 / 5) ** 2
_V13 = 0.01 * np.pi**8 * (1 / 18 - 1 / 50)
_ISHIGAMI_FIRST = (_V1 / _V, 49 / 8 / _V, 0.0)
_ISHIGAMI_TOTAL = ((_V1 + _V13) / _V, 49 / 8 / _V, _V13 / _V)


def _ishigami_result(design, n):
    prior = uq.Prior({t: uq.Uniform(1.0, 2.0) for t in (1, 2, 3)})
    config = uq.ConductivityUQConfig(prior, n_samples=n, seed=3, design=design)
    draws = config.draw([1, 2, 3])
    return _result(draws.sigma, {"y": _ishigami(draws.sigma)}, config=config)


@pytest.mark.gpu
def test_given_data_sobol_matches_the_ishigami_indices():
    s = _ishigami_result("random", 20000).sobol("y")
    np.testing.assert_allclose([v.first for v in s.values()], _ISHIGAMI_FIRST, atol=0.02)


@pytest.mark.gpu
def test_saltelli_sobol_matches_the_ishigami_indices():
    s = _ishigami_result("saltelli", 8192).sobol("y")
    np.testing.assert_allclose([v.first for v in s.values()], _ISHIGAMI_FIRST, atol=0.03)
    np.testing.assert_allclose([v.total for v in s.values()], _ISHIGAMI_TOTAL, atol=0.03)


@pytest.mark.gpu
def test_saltelli_describe_uses_only_the_independent_blocks():
    r = _ishigami_result("saltelli", 64)
    assert r.n_samples == 64 * 5
    assert r.describe("y").n == 128
    with pytest.raises(ValueError, match="n_bins"):
        r.sobol("y", n_bins=4)


def test_mean_field_metrics_reads_gray_matter_without_the_moments():
    r = _result(_uniform_draws(16, 2))
    bare = dataclasses.replace(r, mean_magnE=None, std_magnE=None, cov_magnE=None)
    assert bare.mean_field_metrics() is r.mean_field
    with pytest.raises(ValueError, match="moments=True"):
        bare.mean_field_metrics("csf")


def test_mean_field_metrics_of_another_region_summarises_the_mean_map():
    r = _result(_uniform_draws(16, 2))
    m = r.mean_field_metrics("csf")
    mask = metrics.region_mask(r.tet_tags, "csf")
    assert m["peak_magnE"] == r.mean_magnE[mask].max()


@pytest.mark.gpu
def test_a_result_round_trips_with_its_config(tmp_path):
    config = uq.ConductivityUQConfig(
        uq.SATURNINO_2019.replace(csf=uq.Uniform(0.8, 1.8)), n_samples=8, seed=4
    )
    draws = config.draw([1, 2, 3, 5, 7, 8])
    samples = np.arange(8.0)
    r = _result(draws.sigma, {"m1/hand": samples, "dlpfc": samples + 1.0}, config=config)
    r.save(tmp_path / "uq.h5")
    loaded = ConductivityUQResult.load(tmp_path / "uq.h5")
    assert loaded.config == config
    assert set(loaded.roi_samples) == {"m1/hand", "dlpfc"}
    np.testing.assert_array_equal(loaded.roi_samples["m1/hand"], samples)
    np.testing.assert_array_equal(
        loaded.percentile_samples["p99.9"], r.percentile_samples["p99.9"]
    )
    np.testing.assert_array_equal(loaded.center_of_gravity_samples, r.center_of_gravity_samples)
    assert loaded.mean_field["peak_magnE"] == r.mean_field["peak_magnE"]


def test_a_result_from_supplied_draws_round_trips_without_a_config(tmp_path):
    r = _result(_uniform_draws(8, 2), gray_matter=False)
    r.save(tmp_path / "uq.h5")
    loaded = ConductivityUQResult.load(tmp_path / "uq.h5")
    assert loaded.config is None and loaded.mean_field is None
    assert loaded.focality_samples is None and loaded.percentile_samples == {}


@pytest.mark.parametrize("name", ["/abs", "a/", ".", "a//b", "", "focality", "p99.9", "p50"])
def test_an_roi_name_a_file_would_move_or_that_shadows_an_output_is_rejected(tmp_path, name):
    r = _result(_uniform_draws(8, 2), {name: np.arange(8.0)})
    with pytest.raises(ValueError, match="ROI name"):
        r.save(tmp_path / "uq.h5")


def test_a_result_with_short_per_draw_samples_is_reported_as_corrupt(tmp_path):
    r = _result(_uniform_draws(8, 2))
    r.save(tmp_path / "uq.h5")
    with h5py.File(tmp_path / "uq.h5", "r+") as f:
        data = f["focality_samples"][:-1]
        del f["focality_samples"]
        f["focality_samples"] = data
    with pytest.raises(ValueError, match=r"corrupt|8 draws"):
        ConductivityUQResult.load(tmp_path / "uq.h5")
