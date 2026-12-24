"""Sobol maps: the tissues' indices of ``|E|`` in every element.

An element's indices come from an expansion of its field, as an output's do in
:mod:`cunibs.uq.sobol`. No element's draws are kept to fit it to, so the expansion is fixed before
the run, and its least-squares coefficients are then a weighted sum of the draws' fields, which
the run accumulates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np
from cupy import cublas

from cunibs.uq.sobol import OVERSAMPLING, config_of, design_matrix, terms_by_tissue

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.uq.config import ConductivityDraws

# A map's expansion holds a coefficient per element and term, so it keeps the terms of degree at
# most MAP_DEGREE whose orders' q-norm is at most the degree (hyperbolic truncation, Blatman and
# Sudret 2011). At degree 3 and this q those are each tissue's own terms and the products of two
# tissues' linear terms: 34 terms for six tissues where the total degree has 84.
MAP_DEGREE = 3
MAP_NORM = 0.75

# How many draws' fields are held between passes over the coefficients. A pass reads and writes
# every coefficient, which is most of its memory traffic, so its cost per draw falls with the draws
# it takes. The number is fixed so that a pass takes the same draws at every block width.
STAGED_DRAWS = 32


class MapExpansion(NamedTuple):
    """The expansion fitted to the field in every element, without its constant term, which carries
    no variance.

    An element's ``M`` coefficients are ``weights`` ``(M, n)`` times its field at the ``n`` draws,
    and ``orders`` ``(M, P)`` are the terms' polynomial orders in each tissue.
    """

    weights: npt.NDArray[np.float64]
    orders: npt.NDArray[np.int64]


def map_expansion(draws: ConductivityDraws) -> MapExpansion:
    """The expansion for the Sobol maps of ``draws``, which must number
    :data:`~cunibs.uq.sobol.OVERSAMPLING` times its terms."""
    prior = config_of(draws).prior
    psi, orders = design_matrix(prior, draws.tags, draws.sigma, MAP_DEGREE, MAP_NORM)
    if OVERSAMPLING * len(orders) > draws.n_samples:
        raise ValueError(
            f"Sobol maps over {len(draws.tags)} tissues need at least "
            f"{OVERSAMPLING * len(orders)} draws, got {draws.n_samples}."
        )
    q, r = np.linalg.qr(psi)
    return MapExpansion(np.linalg.solve(r, q.T)[1:], orders[1:])


class SobolMapFit:
    """Fits ``expansion`` in each of ``n_tet`` elements as the draws' fields arrive.

    It holds an fp32 value per element for each term and each of :data:`STAGED_DRAWS` draws.
    """

    def __init__(self, expansion: MapExpansion, n_tet: int) -> None:
        self._expansion = expansion
        self._coefficients = cp.zeros((len(expansion.orders), n_tet), dtype=cp.float32)
        # Elements a recovery leaves out are never written, and keep a field of zero.
        self._fields = cp.zeros((STAGED_DRAWS, n_tet), dtype=cp.float32)
        self._staged: list[int] = []

    def stage(self, draws: npt.NDArray[np.intp]) -> list[cp.ndarray]:
        """The arrays to write the fields of ``draws`` to, before the next call to this fit."""
        if len(self._staged) + len(draws) > STAGED_DRAWS:
            self._accumulate()
        at = len(self._staged)
        self._staged.extend(draws)
        return list(self._fields[at : at + len(draws)])

    def _accumulate(self) -> None:
        weights = cp.asarray(
            self._expansion.weights[:, self._staged], dtype=cp.float32, order="C"
        )
        fields = self._fields[: len(self._staged)]
        cublas.gemm("N", "N", weights, fields, out=self._coefficients, beta=1.0)
        self._staged.clear()

    def indices(self) -> tuple[cp.ndarray, cp.ndarray]:
        """Each tissue's first-order and total index ``(P, n_tet)`` over the draws staged, which
        ends the fit."""
        self._accumulate()
        # The larger of the two, whose room the indices need.
        del self._fields
        alone, involved = terms_by_tissue(self._expansion.orders)
        rows = np.concatenate([alone.T, involved.T, np.ones((1, len(alone)))])
        # The basis is orthonormal, so a term's share of the variance is its coefficient squared.
        power = self._coefficients
        power *= power
        sums = cp.asarray(rows, dtype=cp.float32) @ power
        # An element whose field does not vary has no shares.
        sums[:-1] /= cp.maximum(sums[-1], np.finfo(np.float32).tiny)
        p = alone.shape[1]
        return sums[:p], sums[p:-1]
