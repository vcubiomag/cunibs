"""The ADM sampling grid and batched dipole placement."""

from __future__ import annotations

import numpy as np
import pytest

from cunibs.adm.grid import build_grid

pytestmark = pytest.mark.gpu


def _points_m(grid):
    """All grid points as a device ``(n_points, 3)`` in C order, the order the kernels use."""
    ijk = np.indices(grid.shape).reshape(3, -1).T
    import cupy as cp

    return cp.asarray(np.asarray(grid.origin_m) + np.asarray(grid.spacing_m) * ijk)


@pytest.fixture
def dipole_cloud(cp):
    rng = np.random.default_rng(0)
    return cp.asarray(rng.uniform(-0.05, 0.05, size=(200, 3)))


def test_build_grid_covers_points_with_margin(cp, dipole_cloud):
    grid = build_grid(dipole_cloud, spacing_mm=3.0, margin_mm=8.0)
    lo = np.asarray(grid.origin_m)
    hi = lo + np.asarray(grid.spacing_m) * (np.asarray(grid.shape) - 1)
    pts = cp.asnumpy(dipole_cloud)
    assert np.all(lo <= pts.min(axis=0) - 8e-3 + 1e-15)
    assert np.all(hi >= pts.max(axis=0) + 8e-3 - 1e-15)


def test_grid_shape_and_n_points_consistent(dipole_cloud):
    grid = build_grid(dipole_cloud, spacing_mm=3.0, margin_mm=8.0)
    assert grid.n_points == int(np.prod(grid.shape))
    np.testing.assert_allclose(grid.spacing_m, 3e-3)


def test_build_grid_keeps_a_cell_on_an_axis_with_no_extent(cp):
    grid = build_grid(cp.asarray([[0.01, 0.02, 0.03], [0.05, 0.02, 0.03]]), 3.0, 0.0)
    assert grid.shape[1:] == (2, 2)


def test_coverage_grid_contains_all_rotations(cube_subject, figure8_coil):
    """``_coverage_grid`` dilates by max|position| so any in-plane rotation stays inside."""
    from cunibs.adm.reciprocity import _coverage_grid
    from cunibs.fem.placement import compute_coil_transform
    from cunibs.placement import scalp_normal_poses

    ctx = cube_subject.context
    center = np.array([50.0, 50.0, 120.0])
    grid, _ = _coverage_grid(ctx, figure8_coil, center[None], 4.0, 3.0, 8.0)

    tf = compute_coil_transform(ctx, center, center + [0, 50, 0], 4.0)
    x0, y0 = tf[:3, 0], tf[:3, 1]
    proj = tf[:3, 3]
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    sweep = scalp_normal_poses(
        ctx,
        np.repeat(center[None], len(angles), axis=0),
        [proj + 50 * (np.cos(a) * y0 + np.sin(a) * x0) for a in angles],
        4.0,
    )
    frames = np.stack([p.matrix for p in sweep])
    placed_mm = np.einsum("nj,pij->pni", figure8_coil.positions_m * 1e3, frames[:, :3, :3])
    pts = (placed_mm + frames[:, None, :3, 3]).reshape(-1, 3) * 1e-3
    assert np.all(pts >= grid.origin_m) and np.all(pts <= grid.upper_m)
