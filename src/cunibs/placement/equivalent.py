"""A few dipoles whose field in a head is a coil's.

Outside its windings a coil's vector potential is harmonic, so detail finer than the distance to
the head does not reach it, and far fewer dipoles than the coil's own give the same field there.
Their positions and moments are fitted by Levenberg-Marquardt to the coil's vector potential
inside spheres the coil rests on, over the range of head sizes, tilts and offsets a search can
meet, from :data:`MIN_DEPTH_MM` below the surface down. By reciprocity a target functional is the
field summed over currents in the head, strongest at the cortex, so a fit that holds there holds
for the functional.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import weak_cache

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.coil import Coil

# Equivalent dipoles per coil: whole warps, and where the fit reaches the tree code's own error.
N_DIPOLES = 64
MIN_DEPTH_MM = 8.0
# Head radii, casing clearances, tilts and lateral offsets of the spheres the fit is made in.
_RADIUS_MM = (70.0, 100.0)
_CLEARANCE_MM = (0.0, 6.0)
_TILT = math.radians(25.0)
_OFFSET_MM = 40.0
_N_SPHERES = 64
_N_POINTS = 3072
_ITERATIONS = 60
# A dipole keeps at least this far outside every sphere.
_GAP_MM = 2.0
# The largest root mean square error a fit may have, relative, over points it was not made at; a
# coil whose fit exceeds it is read in full.
_TOLERANCE = 2e-3


def _seated_spheres(
    contact_mm: np.ndarray, rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centres ``(n, 3)``, radii and pressing directions of spheres the coil rests on, in the coil
    frame, whose z axis points to the head."""
    if len(contact_mm) > 12000:
        contact_mm = contact_mm[rng.choice(len(contact_mm), 12000, replace=False)]
    centers, radii, axes = [], [], []
    for _ in range(n):
        radius, clearance = rng.uniform(*_RADIUS_MM), rng.uniform(*_CLEARANCE_MM)
        tilt, turn = _TILT * math.sqrt(rng.random()), 2.0 * math.pi * rng.random()
        axis = np.array(
            [math.cos(turn) * math.sin(tilt), math.sin(turn) * math.sin(tilt), math.cos(tilt)]
        )
        e1 = np.cross(axis, [0.3, 0.9, 0.1])
        e1 /= np.linalg.norm(e1)
        base = rng.uniform(-_OFFSET_MM, _OFFSET_MM, 2) @ np.stack([e1, np.cross(axis, e1)])
        d = contact_mm - base
        along = d @ axis
        need = (radius + clearance) ** 2 - ((d**2).sum(1) - along**2)
        under = need > 0.0
        if not under.any():
            continue
        centers.append(base + (along[under] + np.sqrt(need[under])).max() * axis)
        radii.append(radius)
        axes.append(axis)
    return np.array(centers), np.array(radii), np.array(axes)


def _field_points(
    spheres: tuple[np.ndarray, np.ndarray, np.ndarray], rng: np.random.Generator, n: int
) -> np.ndarray:
    """``n`` points inside the spheres, half of them under the coil, denser near the surface."""
    centers, radii, axes = spheres
    k = np.arange(n) % len(centers)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    under = np.arange(n) % (2 * len(centers)) < len(centers)
    u[under] = 0.5 * u[under] - axes[k][under]
    u /= np.linalg.norm(u, axis=1)[:, None]
    depth = MIN_DEPTH_MM + (radii[k] - MIN_DEPTH_MM) * rng.random(n) ** 2
    return centers[k] + (radii[k] - depth)[:, None] * u


def vector_potential(src: cp.ndarray, mom: cp.ndarray, at: cp.ndarray) -> cp.ndarray:
    """``sum_j m_j x (r - s_j) / |r - s_j|^3`` at points ``(R, 3)``."""
    out = cp.empty_like(at)
    for i in range(0, int(at.shape[0]), 1024):
        d = at[i : i + 1024, None, :] - src[None]
        out[i : i + 1024] = cp.cross(
            mom[None], d / cp.linalg.norm(d, axis=2, keepdims=True) ** 3
        ).sum(1)
    return out


def _jacobian(
    src: cp.ndarray, mom: cp.ndarray, at: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """The potential's derivatives by moment and by position, each ``(3 R, 3 K)``."""
    n, k = int(at.shape[0]), int(src.shape[0])
    d = at[:, None, :] - src[None]
    inv = 1.0 / cp.linalg.norm(d, axis=2)
    g = d * (inv**3)[..., None]
    by_mom = cp.zeros((n, 3, k, 3))
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        by_mom[:, a, :, b] = g[..., c]
        by_mom[:, a, :, c] = -g[..., b]
    by_pos = cp.empty((n, 3, k, 3))
    for axis in range(3):
        v = 3.0 * d * (d[..., axis] * inv**5)[..., None]
        v[..., axis] -= inv**3
        by_pos[:, :, :, axis] = cp.cross(cp.broadcast_to(mom[None], v.shape), v).transpose(
            0, 2, 1
        )
    return by_mom.reshape(3 * n, 3 * k), by_pos.reshape(3 * n, 3 * k)


def _clustered(pos: np.ndarray, mom: np.ndarray, k: int) -> np.ndarray:
    """``k`` positions spread over the dipoles: farthest-point seeds, then moment-weighted means."""
    w = np.linalg.norm(mom, axis=1) + 1e-300
    seeds = [int(np.argmax(w))]
    d2 = ((pos - pos[seeds[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        seeds.append(int(np.argmax(d2)))
        d2 = np.minimum(d2, ((pos - pos[seeds[-1]]) ** 2).sum(1))
    c = pos[seeds].copy()
    for _ in range(5):
        owner = np.argmin(((pos[:, None, :] - c[None]) ** 2).sum(2), axis=1)
        weight = np.bincount(owner, w, k)
        for axis in range(3):
            mean = np.bincount(owner, w * pos[:, axis], k) / np.maximum(weight, 1e-300)
            c[:, axis] = np.where(weight > 0.0, mean, c[:, axis])
    return c


def fit_equivalent(
    positions_mm: npt.NDArray[np.float64],
    moments: npt.NDArray[np.float64],
    contact_mm: npt.NDArray[np.float64],
    k: int = N_DIPOLES,
    iterations: int = _ITERATIONS,
    n_points: int = _N_POINTS,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """``k`` positions (mm) and moments fitted to a coil's, and the fit's relative root mean
    square error over points it was not made at."""
    rng = np.random.default_rng(0)
    spheres = _seated_spheres(contact_mm, rng, _N_SPHERES)
    pos, mom = cp.asarray(positions_mm), cp.asarray(moments)
    centers, radii = cp.asarray(spheres[0]), cp.asarray(spheres[1])

    def weighted(points: np.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        at = cp.asarray(points)
        a = vector_potential(pos, mom, at)
        mag = cp.linalg.norm(a, axis=1)
        # Between the absolute error and the relative one: the functional's weights are largest
        # near the target, under the coil, where the potential is too.
        w = 1.0 / cp.sqrt(mag + 0.03 * cp.sort(mag)[int(0.98 * mag.size)])
        return at, a, w

    at, a, w = weighted(_field_points(spheres, rng, n_points))
    w3 = cp.repeat(w, 3)
    y = (a * w[:, None]).ravel()

    def outside(s: cp.ndarray) -> cp.ndarray:
        gap = cp.linalg.norm(s[:, None, :] - centers[None], axis=2) - radii[None]
        return gap.min(1) >= _GAP_MM

    s = cp.asarray(_clustered(np.asarray(positions_mm), np.asarray(moments), k))
    by_mom, _ = _jacobian(s, cp.zeros_like(s), at)
    by_mom *= w3[:, None]
    gram = by_mom.T @ by_mom
    ridge = 1e-10 * cp.trace(gram) / (3 * k) * cp.eye(3 * k)
    m = cp.linalg.solve(gram + ridge, by_mom.T @ y).reshape(k, 3)
    unit = cp.linalg.norm(m, axis=1).mean()
    r = y - w3 * vector_potential(s, m, at).ravel()
    cost, damping = float(r @ r), 1e-3
    for _ in range(iterations):
        by_mom, by_pos = _jacobian(s, m, at)
        jac = cp.concatenate([by_mom * unit, by_pos], axis=1) * w3[:, None]
        h = jac.T @ jac
        g = jac.T @ r
        diag = cp.diag(h).copy()
        floor = 1e-12 * diag.max()
        moved = False
        for _ in range(5):
            dx = cp.linalg.solve(h + cp.diag(damping * diag + floor), g)
            s2 = s + dx[3 * k :].reshape(k, 3)
            m2 = m + unit * dx[: 3 * k].reshape(k, 3)
            # A dipole that would come too close to a head stays where it was.
            s2 = cp.where(outside(s2)[:, None], s2, s)
            r2 = y - w3 * vector_potential(s2, m2, at).ravel()
            cost2 = float(r2 @ r2)
            if cost2 < cost:
                s, m, r, cost, damping = s2, m2, r2, cost2, 0.3 * damping
                moved = True
                break
            damping *= 5.0
        if not moved:
            break
    at, a, w = weighted(_field_points(spheres, np.random.default_rng(1), n_points))
    err = cp.linalg.norm((vector_potential(s, m, at) - a) * w[:, None])
    return cp.asnumpy(s), cp.asnumpy(m), float(err / cp.linalg.norm(a * w[:, None]))


@weak_cache
def equivalent_dipoles(
    coil: Coil,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """A coil's equivalent dipoles, positions in mm and moments: the ones stored with a bundled
    coil, or fitted, which takes most of a second the first time. A coil with no more dipoles than
    that, or whose fit is not good enough, is its own."""
    pos = np.asarray(coil.positions_m, dtype=np.float64) * 1e3
    mom = np.asarray(coil.moments, dtype=np.float64)
    stored = coil._equivalent
    if stored is not None:
        return stored[:, :3] * 1e3, stored[:, 3:]
    if len(pos) <= N_DIPOLES:
        return pos, mom
    contact = np.asarray(coil.contact_m, dtype=np.float64) * 1e3
    fitted_pos, fitted_mom, error = fit_equivalent(pos, mom, contact)
    return (fitted_pos, fitted_mom) if error <= _TOLERANCE else (pos, mom)
