"""Sobol indices from a polynomial chaos expansion fitted to independent conductivity draws.

Each tissue's conductivity maps to [-1, 1] over its prior's range, and an output is regressed on
products of Jacobi polynomials orthonormal to the prior, up to a total degree (Sudret 2008). With
an orthonormal basis the output's variance is the sum of the squared coefficients past the
constant, so a tissue's first-order index is the share of the terms that involve it alone, its
total index the share of every term that involves it, and what the first-order indices leave of
one is the share interactions carry.

A per-draw output is fitted after the run, from its stored draws. The field in every element is
not stored, so its expansion is fixed before the run: its coefficients are then a weighted sum of
the draws' fields, which the run accumulates (:func:`map_expansion`).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from cunibs.uq.prior import Beta

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cunibs.uq.prior import Prior

# The highest total degree tried, and how many draws each term of an expansion needs behind it.
MAX_DEGREE = 5
OVERSAMPLING = 3
# A map's expansion holds a coefficient per element and term, so it keeps the terms of degree at
# most MAP_DEGREE whose orders' q-norm is at most the degree (hyperbolic truncation, Blatman and
# Sudret 2011). At degree 3 and this q those are each tissue's own terms and the products of two
# tissues' linear terms: 34 terms for six tissues where the total degree has 84.
MAP_DEGREE = 3
MAP_NORM = 0.75


@dataclass(frozen=True, eq=False)
class SobolFit:
    """Sobol indices of ``K`` outputs over ``P`` tissues, with their bootstrap replicates.

    ``first`` and ``total`` are ``(P, K)``, rows in ``tags`` order. ``interactions`` is one minus
    the sum of an output's first-order indices. ``degree`` is the expansion each output chose and
    ``r2`` its leave-one-out coefficient of determination: ``1 - r2`` is the share of the output's
    variance the expansion fails to predict on draws it was not fitted to, which scales the
    truncation error of the indices.

    ``first_replicates`` and ``total_replicates`` are ``(B, P, K)``, the indices refitted to ``B``
    resamples of the draws. Every output sees the same resamples, so a statistic over outputs that
    share these draws, such as a cohort median, takes its interval from the replicates of that
    statistic.
    """

    tags: tuple[int, ...]
    degree: npt.NDArray[np.int64]
    first: npt.NDArray[np.float64]
    total: npt.NDArray[np.float64]
    r2: npt.NDArray[np.float64]
    first_replicates: npt.NDArray[np.float64]
    total_replicates: npt.NDArray[np.float64]

    @property
    def interactions(self) -> npt.NDArray[np.float64]:
        return 1.0 - self.first.sum(axis=0)

    @property
    def interactions_replicates(self) -> npt.NDArray[np.float64]:
        return 1.0 - self.first_replicates.sum(axis=1)


def n_terms(n_tissues: int, degree: int) -> int:
    """How many polynomials of total degree at most ``degree`` ``n_tissues`` variables have."""
    return math.comb(n_tissues + degree, degree)


def _orders(n_tissues: int, degree: int, norm: float = 1.0) -> npt.NDArray[np.int64]:
    """``(M, P)``: the polynomial orders of the terms whose ``norm``-norm is at most ``degree``,
    ordered by total degree so a lower degree's terms come first. A norm of one keeps every term
    of that total degree."""
    # The bound is met with equality by a single tissue's highest term, which rounding must keep.
    bound = degree**norm * (1.0 + 1e-12)
    return np.array(
        sorted(
            (
                o
                for o in itertools.product(range(degree + 1), repeat=n_tissues)
                if sum(o) <= degree and sum(v**norm for v in o) <= bound
            ),
            key=lambda o: (sum(o), o),
        )
    )


def _jacobi(
    x: npt.NDArray[np.float64], degree: int, alpha: float, beta: float
) -> npt.NDArray[np.float64]:
    """``(degree + 1, n)``: the Jacobi polynomials at ``x``, orthonormal to the probability
    density proportional to ``(1 - x)^alpha (1 + x)^beta`` on [-1, 1]."""
    p = [np.ones_like(x), 0.5 * ((alpha - beta) + (alpha + beta + 2.0) * x)]
    for n in range(1, degree):
        s = 2.0 * n + alpha + beta
        p.append(
            (
                (s + 1.0) * ((s + 2.0) * s * x + alpha**2 - beta**2) * p[n]
                - 2.0 * (n + alpha) * (n + beta) * (s + 2.0) * p[n - 1]
            )
            / (2.0 * (n + 1.0) * (n + alpha + beta + 1.0) * s)
        )

    def log_norm(n: int) -> float:
        # gamma(n + alpha + beta + 1) (2n + alpha + beta + 1) at n = 0 is gamma(alpha + beta + 2),
        # the form that stays finite for a prior with alpha + beta <= -1.
        tail = (
            math.lgamma(alpha + beta + 2.0)
            if n == 0
            else math.lgamma(n + alpha + beta + 1.0) + math.log(2.0 * n + alpha + beta + 1.0)
        )
        return (
            math.lgamma(n + alpha + 1.0)
            + math.lgamma(n + beta + 1.0)
            - math.lgamma(n + 1.0)
            - tail
        )

    return np.stack(
        [p[n] * math.exp(0.5 * (log_norm(0) - log_norm(n))) for n in range(degree + 1)]
    )


def _basis(
    prior: Prior,
    tags: Sequence[int],
    sigma: npt.NDArray[np.float64],
    degree: int,
    norm: float = 1.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """``(psi, orders)``: the ``(n, M)`` design matrix of the draws and each term's ``(M, P)``
    polynomial orders (see :func:`_orders`)."""
    columns = []
    for j, tag in enumerate(tags):
        dist = prior[tag]
        a, b = (dist.a, dist.b) if isinstance(dist, Beta) else (1.0, 1.0)
        x = 2.0 * (sigma[:, j] - dist.lo) / (dist.hi - dist.lo) - 1.0
        columns.append(_jacobi(x, degree, b - 1.0, a - 1.0))
    orders = _orders(len(tags), degree, norm)
    psi = np.ones((sigma.shape[0], len(orders)))
    for j, column in enumerate(columns):
        psi *= column[orders[:, j]].T
    return psi, orders


def _shares(
    coef: npt.NDArray[np.float64], orders: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``(first, total)``, each ``(P, K)``, from ``(M, K)`` coefficients."""
    power = coef[1:] ** 2
    used = orders[1:] > 0
    alone = used & (used.sum(axis=1, keepdims=True) == 1)
    variance = power.sum(axis=0)
    variance[variance == 0.0] = 1.0
    return alone.T @ power / variance, used.T @ power / variance


def fit_sobol(
    prior: Prior,
    tags: Sequence[int],
    sigma: npt.ArrayLike,
    outputs: npt.ArrayLike,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> SobolFit:
    """Fit an expansion to each column of ``outputs`` and return its Sobol indices.

    ``sigma`` is ``(n, P)`` independent draws from ``prior`` for the tissues ``tags``, and
    ``outputs`` is ``(n, K)``, one column per output, or ``(n,)`` for one. Each output takes the
    total degree, up to :data:`MAX_DEGREE`, with the highest leave-one-out coefficient of
    determination among those the draws support: a degree's terms may number at most ``n`` over
    :data:`OVERSAMPLING`. An output that does not vary has indices of zero.

    The replicates refit each output's chosen expansion to ``n_bootstrap`` resamples of the draws
    taken with replacement, seeded by ``seed``. ``n_bootstrap=0`` skips them.
    """
    tags = tuple(int(t) for t in tags)
    sigma = np.asarray(sigma, dtype=np.float64)
    y = np.asarray(outputs, dtype=np.float64)
    y = y[:, None] if y.ndim == 1 else y
    n, p = sigma.shape
    if len(tags) != p:
        raise ValueError(f"sigma holds {p} tissues' draws, tags names {len(tags)}.")
    if y.shape[0] != n:
        raise ValueError(f"outputs holds {y.shape[0]} draws, the conductivities {n}.")
    if not np.isfinite(y).all():
        bad = np.flatnonzero(~np.isfinite(y).all(axis=0))
        raise ValueError(f"Output columns {bad.tolist()} hold values that are not finite.")
    degrees = [d for d in range(1, MAX_DEGREE + 1) if OVERSAMPLING * n_terms(p, d) <= n]
    if not degrees:
        raise ValueError(
            f"Sobol indices over {p} tissues need at least {OVERSAMPLING * n_terms(p, 1)} "
            f"draws, got {n}."
        )
    psi, orders = _basis(prior, tags, sigma, degrees[-1])

    k = y.shape[1]
    scatter = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    varies = scatter > 0.0
    scatter[~varies] = 1.0
    degree = np.full(k, degrees[0], dtype=np.int64)
    r2 = np.full(k, -np.inf)
    first, total = np.zeros((p, k)), np.zeros((p, k))
    for d in degrees:
        m = n_terms(p, d)
        q, r = np.linalg.qr(psi[:, :m])
        projected = q.T @ y
        # The leave-one-out residual of a least-squares fit is the residual over one minus
        # leverage.
        loo = (y - q @ projected) / (1.0 - (q**2).sum(axis=1))[:, None]
        score = 1.0 - (loo**2).sum(axis=0) / scatter
        f, t = _shares(np.linalg.solve(r, projected), orders[:m])
        better = score > r2
        degree[better], r2[better] = d, score[better]
        first[:, better], total[:, better] = f[:, better], t[:, better]
    first[:, ~varies], total[:, ~varies], r2[~varies] = 0.0, 0.0, 1.0

    rows = np.random.default_rng(seed).integers(0, n, size=(n_bootstrap, n))
    first_b, total_b = np.zeros((n_bootstrap, p, k)), np.zeros((n_bootstrap, p, k))
    for d in np.unique(degree[varies]):
        m = n_terms(p, int(d))
        at = np.flatnonzero(varies & (degree == d))
        for b, draw in enumerate(rows):
            # A resample is the fit with each draw weighted by how often it was taken.
            weighted = psi[:, :m] * np.bincount(draw, minlength=n)[:, None]
            gram, moment = weighted.T @ psi[:, :m], weighted.T @ y[:, at]
            try:
                coef = np.linalg.solve(gram, moment)
            except np.linalg.LinAlgError:
                # A resample of fewer distinct draws than terms: take its least-norm fit.
                coef = np.linalg.lstsq(gram, moment, rcond=None)[0]
            first_b[b][:, at], total_b[b][:, at] = _shares(coef, orders[:m])
    return SobolFit(tags, degree, first, total, r2, first_b, total_b)


@dataclass(frozen=True, eq=False)
class MapExpansion:
    """The expansion a run fits to the field in every element.

    ``weights`` is ``(M, n)``: an element's ``M`` coefficients are ``weights`` times its field at
    the ``n`` draws, the least-squares fit of the expansion whose terms have the orders ``orders``
    ``(M, P)``.
    """

    weights: npt.NDArray[np.float64]
    orders: npt.NDArray[np.int64]

    @property
    def involved(self) -> npt.NDArray[np.bool_]:
        """``(M, P)``: the terms that involve each tissue."""
        return self.orders > 0

    @property
    def first_order(self) -> npt.NDArray[np.bool_]:
        """``(M, P)``: the terms that involve each tissue alone."""
        used = self.involved
        return used & (used.sum(axis=1, keepdims=True) == 1)


def map_expansion(prior: Prior, tags: Sequence[int], sigma: npt.ArrayLike) -> MapExpansion:
    """The expansion for per-element Sobol maps over the draws ``sigma`` ``(n, P)``: degree
    :data:`MAP_DEGREE`, truncated at :data:`MAP_NORM`. The degree is fixed, since no element's
    draws are kept to choose it on, so the draws must number :data:`OVERSAMPLING` times its
    terms."""
    tags = tuple(int(t) for t in tags)
    sigma = np.asarray(sigma, dtype=np.float64)
    n, p = sigma.shape
    psi, orders = _basis(prior, tags, sigma, MAP_DEGREE, MAP_NORM)
    if OVERSAMPLING * len(orders) > n:
        raise ValueError(
            f"Sobol maps over {p} tissues need at least {OVERSAMPLING * len(orders)} draws, "
            f"got {n}."
        )
    q, r = np.linalg.qr(psi)
    return MapExpansion(np.linalg.solve(r, q.T), orders)
