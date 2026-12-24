"""Equivalent dipoles: a few whose field in a head is a coil's."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest


def _potential(pos, mom, at):
    d = at[:, None, :] - pos[None]
    return np.cross(mom[None], d / np.linalg.norm(d, axis=2, keepdims=True) ** 3).sum(1)


@pytest.mark.gpu
def test_bundled_coils_carry_dipoles_with_their_field():
    """Inside spheres the coil rests on, from the depth of the cortex down, the stored dipoles give
    the coil's vector potential, and none of them lies in a head."""
    from cunibs import Coil, bundled_coils
    from cunibs.placement.equivalent import (
        N_DIPOLES,
        _field_points,
        _seated_spheres,
        equivalent_dipoles,
    )

    for name in bundled_coils():
        coil = Coil.load(name)
        pos, mom = equivalent_dipoles(coil)
        assert pos.shape == mom.shape == (N_DIPOLES, 3), name
        spheres = _seated_spheres(coil.contact_m * 1e3, np.random.default_rng(7), 12)
        at = _field_points(spheres, np.random.default_rng(8), 200)
        want = _potential(coil.positions_m * 1e3, coil.moments, at)
        err = np.linalg.norm(_potential(pos, mom, at) - want, axis=1)
        assert np.linalg.norm(err) < 5e-3 * np.linalg.norm(want), name
        gap = np.linalg.norm(pos[:, None] - spheres[0][None], axis=2) - spheres[1][None]
        assert gap.min() > 0.0, name


@pytest.mark.gpu
def test_a_coil_without_stored_dipoles_is_fitted(d70_coil):
    from cunibs.placement.equivalent import equivalent_dipoles

    # A changed coil must not take the bundled one's dipoles.
    doubled = dataclasses.replace(d70_coil, moments=2.0 * d70_coil.moments)
    pos, mom = equivalent_dipoles(doubled)
    stored_pos, stored_mom = equivalent_dipoles(d70_coil)
    assert pos.shape == stored_pos.shape
    at = np.random.default_rng(0).uniform(-20, 20, (50, 3)) + [0.0, 0.0, 40.0]
    want = 2.0 * _potential(stored_pos, stored_mom, at)
    assert np.allclose(_potential(pos, mom, at), want, atol=3e-3 * np.abs(want).max())
    # A fit takes half a second, and a search asks for it more than once.
    assert equivalent_dipoles(doubled)[0] is pos


@pytest.mark.gpu
def test_a_coil_of_few_dipoles_is_its_own(figure8_coil):
    from cunibs.placement.equivalent import equivalent_dipoles

    pos, mom = equivalent_dipoles(figure8_coil)
    assert np.array_equal(pos, figure8_coil.positions_m * 1e3)
    assert np.array_equal(mom, figure8_coil.moments)
