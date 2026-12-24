"""What a conductivity Monte Carlo reports: field moments and one value per draw."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from cunibs import _files, metrics
from cunibs._common import DEFAULT_REGION
from cunibs.mesh import VOLUME_KEY_TO_LABEL
from cunibs.results import Kept, Result
from cunibs.uq.config import ConductivityDraws, ConductivityUQConfig
from cunibs.uq.prior import Beta, Prior, tissue_name
from cunibs.uq.sobol import config_of, fit_sobol

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import numpy.typing as npt

    from cunibs.mesh import TissueLabel

_PERCENTILE_NAME = re.compile(r"p\d+(\.\d+)?")
# The unit of each per-draw output that is not a field magnitude in V/m.
_UNITS = {"focality": "m^3", "center_of_gravity": "mm"}


def percentile_name(percentile: float) -> str:
    """The name of the per-draw output that holds ``percentile``."""
    return f"p{percentile:g}"


def check_outputs(percentiles: Sequence[float], roi_names: Iterable[str]) -> None:
    """Reject percentiles and ROI names that do not each name a per-draw output of their own."""
    metrics.check_percentiles(percentiles)
    names = [percentile_name(p) for p in percentiles]
    if not names or len(set(names)) < len(names):
        raise ValueError(f"percentiles must name at least one percentile, each once: {names}.")
    for name in roi_names:
        if name in _UNITS or _PERCENTILE_NAME.fullmatch(name):
            raise ValueError(
                f"ROI name {name!r} is taken by a per-draw output; pick another name."
            )


class SampleSummary(NamedTuple):
    """The spread of one per-draw output over the independent draws.

    ``mean_se`` and ``std_se`` are the Monte Carlo standard errors of ``mean`` and ``std``: how
    much they would move with another seed. ``quantiles`` holds the 2.5th, 50th and 97.5th
    percentiles of the draws.
    """

    output: str
    unit: str
    n: int
    mean: float
    std: float
    cov: float
    quantiles: tuple[float, float, float]
    mean_se: float
    std_se: float

    def __str__(self) -> str:
        lo, median, hi = self.quantiles
        u = self.unit
        return (
            f"{self.output} over {self.n} draws: mean {self.mean:.4g} {u} (s.e. {self.mean_se:.2g}), "
            f"SD {self.std:.4g} {u} (s.e. {self.std_se:.2g}), CoV {100 * self.cov:.3g}%, "
            f"median {median:.4g} {u}, central 95% {lo:.4g} to {hi:.4g} {u}"
        )


@dataclass(frozen=True, eq=False)
class _PerTissue[V](Mapping[int, V]):
    """A value for each varying tissue, keyed by volume tag. A tissue label such as
    ``"gray_matter"`` looks its tag up."""

    tissues: dict[int, V]

    def __getitem__(self, tissue: int | TissueLabel) -> V:
        tag = metrics.LABEL_TO_TAG[tissue] if isinstance(tissue, str) else tissue
        return self.tissues[tag]

    def __iter__(self) -> Iterator[int]:
        return iter(self.tissues)

    def __len__(self) -> int:
        return len(self.tissues)


class SobolIndex(NamedTuple):
    """A tissue's first-order and total Sobol index for one output, each with its 95% interval.

    ``first`` is the share of the output's variance the tissue's conductivity explains on its
    own, ``total`` the share it explains with its interactions included. The intervals cover the
    sampling error of the draws.
    """

    first: float
    total: float
    first_interval: tuple[float, float]
    total_interval: tuple[float, float]


@dataclass(frozen=True, eq=False)
class SobolIndices(_PerTissue[SobolIndex]):
    """Each varying tissue's :class:`SobolIndex` for one output, by volume tag or tissue label.

    ``interactions`` is the share of the variance no tissue explains on its own, one minus the
    sum of the first-order indices, with its 95% interval. ``degree`` is the total degree of the
    polynomial chaos expansion the indices come from, and ``r2`` how well that expansion predicts
    draws it was not fitted to (leave-one-out): the indices describe the share ``r2`` of the
    variance, so read them with caution when it is far from one.
    """

    output: str
    interactions: float
    interactions_interval: tuple[float, float]
    r2: float
    degree: int

    def __str__(self) -> str:
        def share(value: float, interval: tuple[float, float]) -> str:
            return f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"

        names = {t: tissue_name(t) for t in self.tissues}
        width = max(len(n) for n in (*names.values(), "interactions"))
        lines = [f"Sobol indices of {self.output} (degree {self.degree}, r2 {self.r2:.4f})"]
        lines += [
            f"  {names[t]:<{width}}  first {share(i.first, i.first_interval)}  "
            f"total {share(i.total, i.total_interval)}"
            for t, i in self.tissues.items()
        ]
        lines.append(
            f"  {'interactions':<{width}}  {share(self.interactions, self.interactions_interval)}"
        )
        return "\n".join(lines)


class SobolMap(NamedTuple):
    """One tissue's first-order and total Sobol index of ``|E|`` in every tetrahedron: the share
    of the element's variance over the draws that the tissue's conductivity explains on its own,
    and with its interactions."""

    first: npt.NDArray[np.float32]
    total: npt.NDArray[np.float32]


class SobolMaps(_PerTissue[SobolMap]):
    """Each varying tissue's :class:`SobolMap`, by volume tag or tissue label.

    The indices are zero where the field does not vary, which includes every element the run did
    not recover the field in. They come from one polynomial chaos expansion fitted in every
    element: degree 3 in each tissue, plus the products of two tissues' linear terms (hyperbolic
    truncation, Blatman and Sudret 2011). Unlike :meth:`ConductivityUQResult.sobol` they carry no
    intervals and no ``r2``, since the run keeps an element's coefficients and not its draws.
    """

    @property
    def interactions(self) -> npt.NDArray[np.float32]:
        """``(n_tet,)``: the share of each element's variance no tissue explains on its own, zero
        where the field does not vary."""
        varies = np.any([m.total > 0.0 for m in self.values()], axis=0)
        return np.where(varies, 1.0 - sum(m.first for m in self.values()), np.float32(0.0))


@dataclass(eq=False, kw_only=True)
class ConductivityUQResult(Result):
    """A conductivity Monte Carlo for one placement.

    ``draws`` holds the conductivities solved. ``samples`` holds what each draw gave, one array
    per output in the row order of ``draws.sigma``:

    * ``"p99.9"`` and any other percentile asked for: that gray-matter percentile of ``|E|``, V/m;
    * ``"focality"``: the gray-matter volume at or above half the 99.9th percentile, m³;
    * ``"center_of_gravity"``: that volume's ``|E|``-weighted centroid, ``(n_samples, 3)`` in mm;
    * the name of each ROI in ``record_rois``: its volume-weighted mean ``|E|``, V/m.

    A mesh with no gray matter gives only the ROIs.

    ``mean_magnE`` and ``std_magnE`` are the per-tetrahedron mean and standard deviation of
    ``|E|`` over the draws, ``cov_magnE`` their ratio, and ``mean_field`` the gray-matter metrics
    of the mean map. ``sobol_first`` and ``sobol_total`` ``(n_tissues, n_tet)`` hold the tissues'
    Sobol indices of ``|E|`` in every tetrahedron, rows in ``draws.tags`` order, which
    ``sobol_maps`` looks up by tissue.
    """

    _KIND = _files.CONDUCTIVITY_UQ_RESULT
    _MAP = "mean_magnE"

    draws: ConductivityDraws
    samples: dict[str, npt.NDArray[np.float64]]

    mean_magnE = Kept("moments=True")
    std_magnE = Kept("moments=True")
    vols = Kept("moments=True")
    tet_tags = Kept("moments=True")
    barycenters_mm = Kept("moments=True")
    sobol_first = Kept("sobol_maps=True")
    sobol_total = Kept("sobol_maps=True")

    @property
    def cov_magnE(self) -> npt.NDArray[np.float32]:
        """Per-tetrahedron ``std_magnE / mean_magnE``, zero where there is no field."""
        mean = self.mean_magnE
        present = mean > 1e-12 * mean.max()
        return np.divide(self.std_magnE, mean, out=np.zeros_like(mean), where=present)

    @property
    def sobol_maps(self) -> SobolMaps:
        """Each varying tissue's Sobol indices of ``|E|`` in every tetrahedron."""
        rows = zip(self.sobol_first, self.sobol_total, strict=True)
        return SobolMaps(
            {tag: SobolMap(*row) for tag, row in zip(self.draws.tags, rows, strict=True)}
        )

    @property
    def mean_field(self) -> metrics.FieldMetrics:
        """The gray-matter metrics of the mean ``|E|`` map."""
        return self._metrics_over(DEFAULT_REGION)

    def mean_field_metrics(
        self, region: metrics.Region = DEFAULT_REGION
    ) -> metrics.FieldMetrics:
        """Metrics of the mean ``|E|`` map over ``region``. Any region but gray matter needs
        ``mean_magnE``, so the run has to have passed ``moments=True``."""
        return self._metrics_over(region)

    def _per_draw(self, output: str) -> npt.NDArray[np.float64]:
        if output not in self.samples:
            raise ValueError(
                f"Unknown output {output!r}; this result records {list(self.samples)}. "
                '"center_of_gravity" is each draw\'s distance from the mean centre of gravity.'
            )
        y = self.samples[output]
        return y if y.ndim == 1 else np.linalg.norm(y - y.mean(axis=0), axis=1)

    def describe(self, output: str) -> SampleSummary:
        """The spread of one per-draw output: mean, SD, CoV, central quantiles, and their errors.

        ``output`` is a recorded percentile (``"p99.9"``), ``"focality"``, ``"center_of_gravity"``
        (each draw's distance from the mean centre of gravity) or a recorded ROI name.
        """
        y = self._per_draw(output)
        n = y.size
        mean = float(y.mean())
        std = float(y.std(ddof=1)) if n > 1 else 0.0
        # The delta-method standard error of the sample SD, from the fourth central moment, which
        # does not assume the output is normal.
        if n > 3 and std > 0.0:
            m4 = float(((y - mean) ** 4).mean())
            var_of_var = (m4 - std**4 * (n - 3) / (n - 1)) / n
            std_se = math.sqrt(max(var_of_var, 0.0)) / (2.0 * std)
        else:
            std_se = math.nan
        lo, median, hi = (float(q) for q in np.quantile(y, [0.025, 0.5, 0.975]))
        return SampleSummary(
            output=output,
            unit=_UNITS.get(output, "V/m"),
            n=n,
            mean=mean,
            std=std,
            cov=std / mean if mean != 0.0 else math.nan,
            quantiles=(lo, median, hi),
            mean_se=std / math.sqrt(n),
            std_se=std_se,
        )

    def sobol(self, output: str, n_bootstrap: int = 1000) -> SobolIndices:
        """Each varying tissue's Sobol indices for one per-draw output.

        The indices come from a polynomial chaos expansion fitted to the draws by least squares
        (Sudret 2008): polynomials orthonormal to the prior, up to the total degree that predicts
        left-out draws best among those the number of draws supports. ``output`` is named as for
        :meth:`describe`. The intervals come from refitting the expansion to ``n_bootstrap``
        resamples of the draws; they cover sampling error, and the result's ``r2`` says how much
        of the output the expansion captures at all.

        Sobol indices assume independent inputs, so draws supplied directly have none. For a
        statistic over several results that share their draws, such as a cohort median, fit them
        together with :func:`~cunibs.uq.fit_sobol`, whose replicates resample the draws jointly.
        """
        draws = self.draws
        config = config_of(draws)
        if n_bootstrap < 2:
            raise ValueError(f"n_bootstrap must be at least 2, got {n_bootstrap}.")
        fit = fit_sobol(
            config.prior,
            draws.tags,
            draws.sigma,
            self._per_draw(output),
            n_bootstrap=n_bootstrap,
            seed=config.seed,
        )

        def interval(replicates: npt.NDArray[np.float64]) -> tuple[float, float]:
            lo, hi = np.percentile(replicates, [2.5, 97.5])
            return float(lo), float(hi)

        return SobolIndices(
            output=output,
            tissues={
                tag: SobolIndex(
                    float(fit.first[j, 0]),
                    float(fit.total[j, 0]),
                    interval(fit.first_replicates[:, j, 0]),
                    interval(fit.total_replicates[:, j, 0]),
                )
                for j, tag in enumerate(draws.tags)
            },
            interactions=float(fit.interactions[0]),
            interactions_interval=interval(fit.interactions_replicates[:, 0]),
            r2=float(fit.r2[0]),
            degree=int(fit.degree[0]),
        )

    def _encode(self) -> dict[str, Any]:
        draws, config, label = self.draws, self.draws.config, VOLUME_KEY_TO_LABEL
        tree: dict[str, Any] = {
            "sigma": {
                label[t]: column for t, column in zip(draws.tags, draws.sigma.T, strict=True)
            }
        }
        if config is not None:
            tree["config"] = {
                "n_samples": config.n_samples,
                "seed": config.seed,
                "prior": {label[t]: vars(d) for t, d in config.prior.items()},
            }
        return super()._encode() | {"draws": tree}

    @classmethod
    def _decode(cls, tree: dict[str, Any]) -> dict[str, Any]:
        draws = tree["draws"]
        config = draws.get("config")
        if config is not None:
            prior = Prior({t: Beta(**shape) for t, shape in config["prior"].items()})
            config = ConductivityUQConfig(prior, config["n_samples"], config["seed"])
        return super()._decode(tree) | {"draws": ConductivityDraws(draws["sigma"], config)}
