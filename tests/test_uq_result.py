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

from cunibs import CoilPose, Placement, metrics, uq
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
        pose=CoilPose(np.eye(4)),
        coil_name="synthetic",
        didt=1e6,
        percentile_samples={"p99.9": rng.random(n) + 1.0} if gray_matter else {},
        focality_samples=rng.random(n) + 1.0 if gray_matter else None,
        center_of_gravity_samples=rng.standard_normal((n, 3)) if gray_matter else None,
        roi_samples={} if outputs is None else outputs,
    )


def _uniform_draws(n, p, seed=0):
    return np.random.default_rng(seed).uniform(0.1, 0.5, size=(n, p))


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


def _config(p, family=uq.Uniform, lo=0.1, hi=0.5):
    return uq.ConductivityUQConfig(uq.Prior({t: family(lo, hi) for t in range(1, p + 1)}))


def _standard(sigma, lo=0.1, hi=0.5):
    """The draws mapped to [-1, 1] over the prior's range."""
    return 2.0 * (sigma - lo) / (hi - lo) - 1.0


def test_sobol_finds_the_driving_tissue():
    sigma = _uniform_draws(400, 3, seed=2)
    r = _result(sigma, {"m1": sigma[:, 0] ** 3}, config=_config(3))
    s = r.sobol("m1")
    assert s[1].first == pytest.approx(1.0, abs=1e-9)
    assert s[1].total == pytest.approx(1.0, abs=1e-9)
    assert s[2].total < 1e-9 and s[3].total < 1e-9
    assert s.interactions == pytest.approx(0.0, abs=1e-9)
    assert s.r2 == pytest.approx(1.0, abs=1e-9)


def test_sobol_splits_main_effects_and_interactions_by_variance():
    """y = x1 + x2^2 + x1 x3 over uniform inputs on [-1, 1]: the three terms are orthogonal,
    with variances 1/3, 4/45 and 1/9."""
    sigma = _uniform_draws(400, 3, seed=3)
    x = _standard(sigma)
    r = _result(sigma, {"m1": x[:, 0] + x[:, 1] ** 2 + x[:, 0] * x[:, 2]}, config=_config(3))
    s = r.sobol("m1")
    np.testing.assert_allclose([s[t].first for t in (1, 2, 3)], [15 / 24, 4 / 24, 0], atol=1e-9)
    np.testing.assert_allclose(
        [s[t].total for t in (1, 2, 3)], [20 / 24, 4 / 24, 5 / 24], atol=1e-9
    )
    assert s.interactions == pytest.approx(5 / 24, abs=1e-9)
    # An output inside the expansion is refitted exactly on every resample.
    assert s[1].first_interval == pytest.approx((15 / 24, 15 / 24), abs=1e-6)
    assert s.interactions_interval == pytest.approx((5 / 24, 5 / 24), abs=1e-6)


def test_the_map_expansion_keeps_main_effects_and_pairwise_products():
    """The same y = x1 + x2^2 + x1 x3 lies in the map expansion, whose coefficients are a fixed
    weighting of the draws' outputs."""
    from cunibs.uq.sobol import map_expansion

    sigma = _uniform_draws(400, 3, seed=3)
    x = _standard(sigma)
    expansion = map_expansion(_config(3).prior, (1, 2, 3), sigma)
    orders = expansion.orders
    # The constant, three terms a tissue, and one product a pair.
    assert len(orders) == 1 + 3 * 3 + 3
    assert orders.sum(axis=1).max() == 3
    assert orders[(orders > 0).sum(axis=1) == 2].max() == 1
    power = (expansion.weights @ (x[:, 0] + x[:, 1] ** 2 + x[:, 0] * x[:, 2]))[1:] ** 2
    first = expansion.first_order[1:].T @ power / power.sum()
    total = expansion.involved[1:].T @ power / power.sum()
    np.testing.assert_allclose(first, [15 / 24, 4 / 24, 0], atol=1e-9)
    np.testing.assert_allclose(total, [20 / 24, 4 / 24, 5 / 24], atol=1e-9)

    with pytest.raises(ValueError, match="at least 39 draws, got 38"):
        map_expansion(_config(3).prior, (1, 2, 3), sigma[:38])


def test_sobol_weighs_the_polynomials_by_a_beta_prior():
    """y = x1 + x1 x2 over beta(3, 3) inputs on [-1, 1], whose variance is 1/7."""
    sigma = 0.1 + 0.4 * np.random.default_rng(4).beta(3.0, 3.0, size=(400, 2))
    x = _standard(sigma)
    r = _result(sigma, {"m1": x[:, 0] + x[:, 0] * x[:, 1]}, config=_config(2, uq.Beta))
    s = r.sobol("m1")
    assert s[1].first == pytest.approx(7 / 8, abs=1e-9)
    assert s[2].first == pytest.approx(0.0, abs=1e-9)
    assert s[2].total == pytest.approx(1 / 8, abs=1e-9)


@pytest.mark.parametrize(("a", "b"), [(0.3, 0.4), (0.5, 0.5), (0.2, 3.0)])
def test_the_polynomials_of_a_u_shaped_beta_prior_are_orthonormal(a, b):
    """Shapes with a + b <= 1 are valid priors: the arcsine law is beta(1/2, 1/2)."""
    from cunibs.uq.sobol import _jacobi

    # Each polynomial's coefficients in u = (1 + x) / 2, which is beta(a, b), whose moments are
    # closed form.
    u = np.linspace(0.0, 1.0, 6)
    coef = np.linalg.solve(
        np.vander(u, increasing=True), _jacobi(2.0 * u - 1.0, 5, b - 1.0, a - 1.0).T
    )
    moment = np.cumprod([1.0] + [(a + r) / (a + b + r) for r in range(10)])
    gram = coef.T @ moment[np.add.outer(np.arange(6), np.arange(6))] @ coef
    np.testing.assert_allclose(gram, np.eye(6), atol=1e-9)


def test_fit_sobol_bootstraps_at_the_fewest_draws_it_accepts():
    """Six draws resampled with replacement can be one draw six times, which fits no slope."""
    prior = _config(1).prior
    for seed in (1, 29, 36):
        sigma = _uniform_draws(6, 1, seed=seed)
        fit = uq.fit_sobol(prior, (1,), sigma, sigma[:, 0] ** 2, seed=seed)
        assert np.isfinite(fit.total_replicates).all()
        assert ((fit.total_replicates >= 0.0) & (fit.total_replicates <= 1.0 + 1e-12)).all()


def test_fit_sobol_refuses_what_it_cannot_fit():
    prior, sigma = _config(2).prior, _uniform_draws(64, 2)
    y = sigma[:, 0].copy()
    y[3] = np.nan
    with pytest.raises(
        ValueError, match=r"Output columns \[0\] hold values that are not finite"
    ):
        uq.fit_sobol(prior, (1, 2), sigma, y)
    with pytest.raises(ValueError, match="sigma holds 2 tissues' draws, tags names 1"):
        uq.fit_sobol(prior, (1,), sigma, sigma[:, 0])


def test_sobol_intervals_bracket_a_noisy_output():
    sigma = _uniform_draws(400, 2, seed=5)
    x = _standard(sigma)
    noise = np.random.default_rng(6).normal(0.0, 0.2, 400)
    s = _result(sigma, {"m1": x[:, 0] + 0.5 * x[:, 1] + noise}, config=_config(2)).sobol("m1")
    for index in s.values():
        lo, hi = index.first_interval
        assert lo < index.first < hi
    assert s.r2 < 0.99


def test_sobol_takes_the_degree_the_draws_support():
    """A quartic in two tissues has 15 terms, so it needs 45 draws to be fitted."""
    quartic = {n: _uniform_draws(n, 2, seed=7) for n in (40, 200)}
    few, many = (
        _result(sigma, {"m1": _standard(sigma)[:, 0] ** 4}, config=_config(2)).sobol("m1")
        for sigma in quartic.values()
    )
    assert few.degree <= 3 and few.r2 < 0.999
    assert many.degree >= 4 and many.r2 == pytest.approx(1.0, abs=1e-9)


def test_sobol_of_a_constant_output_is_zero():
    s = _result(_uniform_draws(64, 2), {"m1": np.full(64, 3.0)}, config=_config(2)).sobol("m1")
    zero = uq.SobolIndex(0.0, 0.0, (0.0, 0.0), (0.0, 0.0))
    assert dict(s) == {1: zero, 2: zero}


def test_sobol_refuses_draws_supplied_directly():
    r = _result(_uniform_draws(64, 2), {"m1": np.ones(64)})
    with pytest.raises(ValueError, match="supplied directly"):
        r.sobol("m1")


def test_sobol_needs_enough_draws_for_a_linear_expansion():
    r = _result(_uniform_draws(8, 2), {"m1": np.arange(8.0)}, config=_config(2))
    with pytest.raises(ValueError, match="at least 9 draws"):
        r.sobol("m1")


def test_sobol_prints_each_tissue_by_name():
    sigma = _uniform_draws(64, 2)
    s = _result(sigma, {"m1": sigma[:, 0]}, config=_config(2)).sobol("m1")
    assert "white matter" in str(s) and "interactions" in str(s)
    assert s["white_matter"] is s[1]
    assert "csf" not in s


def test_fit_sobol_resamples_every_output_alike():
    sigma = _uniform_draws(200, 2, seed=8)
    x = _standard(sigma)
    noise = np.random.default_rng(9).normal(0.0, 0.1, (200, 2))
    y = np.stack([x[:, 0] + noise[:, 0], x[:, 0] * x[:, 1] + noise[:, 1]], axis=1)
    prior = _config(2).prior
    both = uq.fit_sobol(prior, (1, 2), sigma, y, n_bootstrap=20)
    alone = uq.fit_sobol(prior, (1, 2), sigma, y[:, 1], n_bootstrap=20)
    assert both.first.shape == (2, 2) and both.first_replicates.shape == (20, 2, 2)
    np.testing.assert_allclose(both.total_replicates[:, :, 1], alone.total_replicates[:, :, 0])
    assert both.interactions[0] < 0.05
    assert both.interactions[1] > 0.9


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
    assert list(loaded.roi_samples) == ["m1/hand", "dlpfc"]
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


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["focality", "center_of_gravity", "p99.9", "p50"])
def test_an_roi_name_that_shadows_an_output_is_rejected(
    two_tissue_subject, synthetic_coil, name
):
    roi = two_tissue_subject.roi([50.0, 50.0, 80.0], radius_mm=30.0, region="all")
    with pytest.raises(ValueError, match="ROI name"):
        two_tissue_subject.simulate_conductivity_uq(
            synthetic_coil, CoilPose(np.eye(4)), record_rois={name: roi}
        )


def test_a_result_with_short_per_draw_samples_is_reported_as_corrupt(tmp_path):
    r = _result(_uniform_draws(8, 2))
    r.save(tmp_path / "uq.h5")
    with h5py.File(tmp_path / "uq.h5", "r+") as f:
        data = f["focality_samples"][:-1]
        del f["focality_samples"]
        f["focality_samples"] = data
    with pytest.raises(ValueError, match="8 draws"):
        ConductivityUQResult.load(tmp_path / "uq.h5")
