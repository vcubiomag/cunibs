"""Conductivity priors, configurations and draws: validation, tissue selection, the sampler."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cunibs import uq

MESH = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


def _beta33_cdf(x):
    return 10 * x**3 - 15 * x**4 + 6 * x**5


def test_saturnino_2019_is_table_1_as_published():
    expected = {
        1: (0.1, 0.4),
        2: (0.1, 0.6),
        3: (1.2, 1.8),
        5: (0.2, 0.5),
        7: (0.003, 0.012),
        8: (0.015, 0.040),
    }
    assert {t: (d.lo, d.hi) for t, d in uq.SATURNINO_2019.items()} == expected
    assert all(
        isinstance(d, uq.Beta) and (d.a, d.b) == (3.0, 3.0) for d in uq.SATURNINO_2019.values()
    )


def test_distribution_moments_are_the_closed_forms():
    u = uq.Uniform(0.2, 0.8)
    assert u.mean == pytest.approx(0.5) and u.std == pytest.approx(0.6 / math.sqrt(12))
    b = uq.Beta(0.1, 0.4)
    assert b.mean == pytest.approx(0.25) and b.std == pytest.approx(0.3 / math.sqrt(28))
    skew = uq.Beta(1.0, 2.0, a=2.0, b=6.0)
    assert skew.mean == pytest.approx(1.25)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: uq.Uniform(0.5, 0.2), "0 < lo < hi"),
        (lambda: uq.Uniform(0.0, 0.2), "0 < lo < hi"),
        (lambda: uq.Beta(0.1, math.inf), "0 < lo < hi"),
        (lambda: uq.Beta(0.1, 0.4, a=0.0), "shapes"),
        (lambda: uq.Prior({}), "at least one"),
        (lambda: uq.Prior({"gray_matter": 0.2}), "uq.Beta or uq.Uniform"),
        (
            lambda: uq.Prior({2: uq.Uniform(0.1, 0.2), "gray_matter": uq.Uniform(0.1, 0.2)}),
            "twice",
        ),
        (lambda: uq.Prior({99: uq.Uniform(0.1, 0.2)}), "no built-in conductivity"),
        (lambda: uq.SATURNINO_2019.only("blood"), "does not hold"),
        (lambda: uq.ConductivityUQConfig(n_samples=0), "n_samples"),
        (lambda: uq.ConductivityUQConfig(seed=-1), "seed"),
        (lambda: uq.ConductivityUQConfig(design="lhs"), "design"),
        (lambda: uq.ConductivityUQConfig(n_samples=1, design="saltelli"), "n_samples >= 2"),
        (lambda: uq.ConductivityUQConfig({"gray_matter": uq.Uniform(0.1, 0.2)}), "uq.Prior"),
    ],
)
def test_invalid_inputs_raise(make, match):
    with pytest.raises((ValueError, TypeError), match=match):
        make()


def test_labels_and_tags_name_the_same_tissue():
    by_label = uq.Prior({"gray_matter": uq.Uniform(0.1, 0.2)})
    assert by_label == uq.Prior({2: uq.Uniform(0.1, 0.2)})
    assert list(by_label) == [2]


def test_replace_sets_or_adds_tissues_and_only_restricts():
    wider = uq.SATURNINO_2019.replace(csf=uq.Uniform(0.8, 1.8), blood=uq.Uniform(0.4, 0.8))
    assert wider[3] == uq.Uniform(0.8, 1.8) and wider[9] == uq.Uniform(0.4, 0.8)
    assert wider[2] == uq.SATURNINO_2019[2]
    assert list(uq.SATURNINO_2019.only("white_matter", "gray_matter")) == [1, 2]


def test_a_prior_describes_itself_in_si_units():
    text = str(uq.Prior({"csf": uq.Beta(1.2, 1.8), "scalp": uq.Uniform(0.2, 1.0)}))
    assert text == "CSF beta(3, 3) on 1.2 to 1.8 S/m; scalp uniform on 0.2 to 1 S/m"


def test_equal_configs_hash_alike():
    a = uq.ConductivityUQConfig(uq.SATURNINO_2019.replace(csf=uq.Uniform(1.0, 2.0)), 10, 3)
    b = uq.ConductivityUQConfig(uq.SATURNINO_2019.replace(csf=uq.Uniform(1.0, 2.0)), 10, 3)
    assert a == b and hash(a) == hash(b)


@pytest.mark.gpu
def test_draws_follow_each_tissues_distribution():
    draws = uq.ConductivityUQConfig(n_samples=100_000, seed=5).draw(MESH)
    for j, tag in enumerate(draws.tags):
        dist = uq.SATURNINO_2019[tag]
        col = draws.sigma[:, j]
        assert col.min() >= dist.lo and col.max() <= dist.hi
        assert col.mean() == pytest.approx(dist.mean, rel=3e-3)
        assert col.std() == pytest.approx(dist.std, rel=1e-2)
        # The empirical CDF at the quartiles of the scaled beta(3, 3).
        for q in (0.25, 0.5, 0.75):
            x = np.quantile((col - dist.lo) / (dist.hi - dist.lo), q)
            assert _beta33_cdf(x) == pytest.approx(q, abs=5e-3)


@pytest.mark.gpu
def test_a_tissues_draws_do_not_depend_on_which_others_vary():
    """Draw k of a tissue is the same physical value under any prior holding it unchanged."""
    full = uq.ConductivityUQConfig(n_samples=64, seed=2).draw(MESH)
    brain = uq.ConductivityUQConfig(uq.SATURNINO_2019.only("gray_matter", "csf"), 64, 2).draw(
        MESH
    )
    with pytest.warns(UserWarning, match="Skipping"):
        no_csf = uq.ConductivityUQConfig(n_samples=64, seed=2).draw([t for t in MESH if t != 3])
    gm = full.tags.index(2)
    np.testing.assert_array_equal(brain.sigma[:, brain.tags.index(2)], full.sigma[:, gm])
    np.testing.assert_array_equal(no_csf.sigma[:, no_csf.tags.index(2)], full.sigma[:, gm])


@pytest.mark.gpu
def test_a_changed_prior_keeps_the_tissues_quantiles():
    a = uq.ConductivityUQConfig(n_samples=64, seed=2).draw(MESH)
    b = uq.ConductivityUQConfig(
        uq.SATURNINO_2019.replace(csf=uq.Uniform(0.8, 1.8)), 64, 2
    ).draw(MESH)
    j = a.tags.index(3)
    np.testing.assert_array_equal(np.argsort(a.sigma[:, j]), np.argsort(b.sigma[:, j]))
    others = [k for k in range(len(a.tags)) if k != j]
    np.testing.assert_array_equal(a.sigma[:, others], b.sigma[:, others])


@pytest.mark.gpu
def test_draws_are_reproducible_and_seeded():
    a = uq.ConductivityUQConfig(n_samples=32, seed=7).draw(MESH)
    b = uq.ConductivityUQConfig(n_samples=32, seed=7).draw(MESH)
    c = uq.ConductivityUQConfig(n_samples=32, seed=8).draw(MESH)
    np.testing.assert_array_equal(a.sigma, b.sigma)
    assert not np.array_equal(a.sigma, c.sigma)
    assert a.config is not None and a.config.seed == 7


@pytest.mark.gpu
def test_a_saltelli_layout_swaps_one_column_per_block():
    n = 16
    config = uq.ConductivityUQConfig(n_samples=n, seed=1, design="saltelli")
    draws = config.draw(MESH)
    p = len(draws.tags)
    assert draws.n_samples == n * (p + 2)
    a, b = draws.sigma[:n], draws.sigma[n : 2 * n]
    np.testing.assert_array_equal(
        a, uq.ConductivityUQConfig(n_samples=n, seed=1).draw(MESH).sigma
    )
    for j in range(p):
        ab = draws.sigma[(2 + j) * n : (3 + j) * n]
        expected = a.copy()
        expected[:, j] = b[:, j]
        np.testing.assert_array_equal(ab, expected)


@pytest.mark.gpu
def test_a_tissue_missing_from_the_mesh_is_skipped_with_a_warning():
    with pytest.warns(UserWarning, match=r"Skipping tissues \[7, 8\]"):
        draws = uq.ConductivityUQConfig(n_samples=4).draw([1, 2, 3, 5])
    assert draws.tags == (1, 2, 3, 5)


def test_a_prior_naming_none_of_the_mesh_is_rejected():
    config = uq.ConductivityUQConfig(uq.SATURNINO_2019.only("scalp"), n_samples=4)
    with pytest.raises(ValueError, match="holds none of them"):
        config.draw([2, 3])


def test_supplied_draws_are_validated_and_sorted_by_tag():
    d = uq.ConductivityDraws({"csf": [1.5, 1.6], 2: [0.2, 0.3]})
    assert d.tags == (2, 3) and d.config is None
    np.testing.assert_array_equal(d.sigma, [[0.2, 1.5], [0.3, 1.6]])
    np.testing.assert_allclose(d.center, [0.25, 1.55])
    np.testing.assert_allclose(d.spread, [0.05, 0.05])
    with pytest.raises(ValueError, match="same number"):
        uq.ConductivityDraws({2: [0.2, 0.3], 3: [1.5]})
    with pytest.raises(ValueError, match="> 0"):
        uq.ConductivityDraws({2: [0.2, -0.3]})
    with pytest.raises(ValueError, match="1-D"):
        uq.ConductivityDraws({2: [[0.2]]})


def test_supplied_draws_drop_tissues_the_mesh_lacks():
    d = uq.ConductivityDraws({2: [0.2, 0.3], 9: [0.6, 0.7]})
    with pytest.warns(UserWarning, match=r"Skipping tissues \[9\]"):
        on = d.on_mesh([2, 3])
    assert on.tags == (2,)
    assert d.on_mesh([2, 9]) is d
