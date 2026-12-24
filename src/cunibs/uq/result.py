"""What a conductivity Monte Carlo reports: field moments and one value per draw."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs import _files, metrics
from cunibs._common import DEFAULT_REGION
from cunibs.placement.pose import CoilPose, Placement, read_placement, write_placement
from cunibs.uq.config import ConductivityUQConfig
from cunibs.uq.prior import Beta, Prior, Uniform, _tissue_name
from cunibs.uq.sobol import fit_sobol

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    import h5py

    from cunibs.fem import Recovery
    from cunibs.mesh import TissueLabel
    from cunibs.uq.prior import Distribution

type ArrayT = cp.ndarray | np.ndarray

_FORMAT_VERSION = 1
# What a result file holds of a ConductivityUQResult beside its named samples, Sobol maps, mean
# field, configuration, placement and provenance: the per-element arrays, the per-draw arrays
# and the scalars.
_MAPS = ("mean_magnE", "std_magnE", "cov_magnE", "vols", "tet_tags", "barycenters_mm")
_PER_DRAW = ("focality_samples", "center_of_gravity_samples")
_SCALARS = ("coil_name", "didt", "recovery", "n_samples")

_PERCENTILE_NAME = re.compile(r"p\d+(\.\d+)?")
_RESERVED = ("focality", "center_of_gravity")


def check_output_names(names: Iterable[str]) -> None:
    """Reject ROI names that collide with a per-draw output's name."""
    for name in names:
        if name in _RESERVED or _PERCENTILE_NAME.fullmatch(name):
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
        u = f" {self.unit}" if self.unit else ""
        return (
            f"{self.output} over {self.n} draws: mean {self.mean:.4g}{u} (s.e. {self.mean_se:.2g}), "
            f"SD {self.std:.4g}{u} (s.e. {self.std_se:.2g}), CoV {100 * self.cov:.3g}%, "
            f"median {median:.4g}{u}, central 95% {lo:.4g} to {hi:.4g}{u}"
        )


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
class SobolIndices(Mapping[int, SobolIndex]):
    """Each varying tissue's :class:`SobolIndex` for one output, keyed by volume tag. A tissue
    label such as ``"gray_matter"`` looks its tag up.

    ``interactions`` is the share of the variance no tissue explains on its own, one minus the
    sum of the first-order indices, with its 95% interval. ``degree`` is the total degree of the
    polynomial chaos expansion the indices come from, and ``r2`` how well that expansion predicts
    draws it was not fitted to (leave-one-out): the indices describe the share ``r2`` of the
    variance, so read them with caution when it is far from one.
    """

    output: str
    tissues: dict[int, SobolIndex]
    interactions: float
    interactions_interval: tuple[float, float]
    r2: float
    degree: int

    def __getitem__(self, tissue: int | TissueLabel) -> SobolIndex:
        if isinstance(tissue, str):
            try:
                tissue = metrics.region_tag(tissue)
            except ValueError:
                raise KeyError(tissue) from None
        return self.tissues[tissue]

    def __iter__(self) -> Iterator[int]:
        return iter(self.tissues)

    def __len__(self) -> int:
        return len(self.tissues)

    def __str__(self) -> str:
        def share(value: float, interval: tuple[float, float]) -> str:
            return f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"

        names = {t: _tissue_name(t) for t in self.tissues}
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
    """One tissue's first-order and total Sobol index of ``|E|`` in every tetrahedron."""

    first: ArrayT
    total: ArrayT


@dataclass(frozen=True, eq=False)
class SobolMaps(Mapping[int, SobolMap]):
    """Each varying tissue's :class:`SobolMap`, keyed by volume tag. A tissue label such as
    ``"gray_matter"`` looks its tag up.

    ``first`` and ``total`` are ``(P, n_tet)`` float32, rows in ``tissues`` order: the share of
    an element's variance of ``|E|`` over the draws that the tissue's conductivity explains on
    its own, and with its interactions. They are zero where the field does not vary, which
    includes every element the run did not recover the field in.

    The indices come from one polynomial chaos expansion fitted in every element: degree 3 in
    each tissue, plus the products of two tissues' linear terms (hyperbolic truncation, Blatman
    and Sudret 2011). Unlike :meth:`ConductivityUQResult.sobol` they carry no intervals and no
    ``r2``, since the run keeps an element's coefficients and not its draws.
    """

    tissues: tuple[int, ...]
    first: ArrayT
    total: ArrayT

    def __getitem__(self, tissue: int | TissueLabel) -> SobolMap:
        if isinstance(tissue, str):
            try:
                tissue = metrics.region_tag(tissue)
            except ValueError:
                raise KeyError(tissue) from None
        if tissue not in self.tissues:
            raise KeyError(tissue)
        row = self.tissues.index(tissue)
        return SobolMap(self.first[row], self.total[row])

    def __iter__(self) -> Iterator[int]:
        return iter(self.tissues)

    def __len__(self) -> int:
        return len(self.tissues)

    @property
    def interactions(self) -> ArrayT:
        """``(n_tet,)``: the share of each element's variance no tissue explains on its own, zero
        where the field does not vary."""
        xp = cp.get_array_module(self.first)
        return xp.where(self.total.any(axis=0), 1.0 - self.first.sum(axis=0), 0.0).astype(
            xp.float32
        )


@dataclass(eq=False)
class ConductivityUQResult:
    """A conductivity Monte Carlo for one placement.

    ``mean_magnE``, ``std_magnE`` and ``cov_magnE`` are the per-tetrahedron mean, standard
    deviation and coefficient of variation (std / mean) of ``|E|`` over the draws. They are
    ``None`` unless the run asked for them with ``moments=True``. ``mean_field`` holds the
    gray-matter metrics of the mean ``|E|`` map. ``sobol_maps`` holds each tissue's Sobol indices
    of ``|E|`` in every tetrahedron (:class:`SobolMaps`), and is ``None`` unless the run asked for
    them with ``sobol_maps=True``.

    The per-draw outputs hold one entry per draw, in the row order of ``sigma_samples``:
    ``percentile_samples`` (gray-matter percentiles of ``|E|``, keyed ``"p99.9"``),
    ``focality_samples`` (gray-matter volume at or above half the 99.9th percentile, m³),
    ``center_of_gravity_samples`` (that volume's ``|E|``-weighted centroid, mm) and
    ``roi_samples`` (volume-weighted ROI mean ``|E|``, V/m). The gray-matter ones are empty or
    ``None`` on a mesh with no gray matter.

    ``placement`` is what the run was asked to solve, and ``pose`` the coil pose it solved, with
    its clearance and tilt when it was placed at a site.

    ``config`` is the configuration that drew ``sigma_samples``, or ``None`` when the draws were
    supplied directly. Results from :class:`~cunibs.Subject` are NumPy; the lower-level
    :func:`~cunibs.uq.run_conductivity_uq` returns device moment arrays, which
    :meth:`to_numpy` copies.
    """

    mean_magnE: ArrayT | None
    std_magnE: ArrayT | None
    cov_magnE: ArrayT | None
    mean_field: metrics.FieldMetrics | None
    n_samples: int
    perturbed_tags: tuple[int, ...]
    sigma_samples: npt.NDArray[np.float64]  # (n_samples, n_perturbed) S/m, host
    config: ConductivityUQConfig | None
    vols: ArrayT | None
    tet_tags: ArrayT | None
    barycenters_mm: ArrayT | None
    placement: Placement | CoilPose
    pose: CoilPose
    coil_name: str
    didt: float
    percentile_samples: dict[str, npt.NDArray[np.float64]]
    focality_samples: npt.NDArray[np.float64] | None
    center_of_gravity_samples: npt.NDArray[np.float64] | None  # (n_samples, 3) mm
    roi_samples: dict[str, npt.NDArray[np.float64]]
    # Which post-processing every array above describes. Provenance, not a switch.
    recovery: Recovery = "raw"
    # What produced this result: versions, GPU, and the identity of the mesh and coil. ``None`` on
    # a result loaded from a file that carries none.
    provenance: dict[str, Any] | None = None
    sobol_maps: SobolMaps | None = None

    def mean_field_metrics(
        self, region: metrics.Region = DEFAULT_REGION
    ) -> metrics.FieldMetrics:
        """Metrics of the mean ``|E|`` map over ``region``.

        Gray matter comes from ``mean_field``; another region needs ``moments=True``.
        """
        if self.mean_field is not None and region == self.mean_field["region"]:
            return self.mean_field
        if self.mean_magnE is None:
            raise ValueError(
                f"Metrics of the mean field over {region!r} need the per-element moments, which "
                "this result did not retain. Re-run with moments=True."
            )
        assert self.vols is not None and self.tet_tags is not None
        assert self.barycenters_mm is not None
        magnE, vols, at, tags = map(
            cp.asnumpy, (self.mean_magnE, self.vols, self.barycenters_mm, self.tet_tags)
        )
        return metrics.compute_metrics(magnE, vols, at, tags, region=region)

    def _per_draw(self, output: str) -> tuple[npt.NDArray[np.float64], str]:
        """One value per draw for ``output``, and its unit."""
        if output in self.roi_samples:
            return np.asarray(self.roi_samples[output], dtype=np.float64), "V/m"
        if output in self.percentile_samples:
            return np.asarray(self.percentile_samples[output], dtype=np.float64), "V/m"
        if output == "focality" and self.focality_samples is not None:
            return np.asarray(self.focality_samples, dtype=np.float64), "m^3"
        if output == "center_of_gravity" and self.center_of_gravity_samples is not None:
            cog = np.asarray(self.center_of_gravity_samples, dtype=np.float64)
            return np.linalg.norm(cog - cog.mean(axis=0), axis=1), "mm"
        gray_matter = [] if self.focality_samples is None else ["focality", "center_of_gravity"]
        available = [*self.percentile_samples, *gray_matter, *self.roi_samples]
        raise ValueError(
            f"Unknown output {output!r}; this result records {available}. "
            '"center_of_gravity" is each draw\'s distance from the mean centre of gravity.'
        )

    def describe(self, output: str) -> SampleSummary:
        """The spread of one per-draw output: mean, SD, CoV, central quantiles, and their errors.

        ``output`` is a recorded percentile (``"p99.9"``), ``"focality"``, ``"center_of_gravity"``
        (each draw's distance from the mean centre of gravity) or a recorded ROI name.
        """
        y, unit = self._per_draw(output)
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
            unit=unit,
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
        if self.config is None:
            raise ValueError(
                "Sobol indices need draws from a ConductivityUQConfig, whose tissues are "
                "independent; these draws were supplied directly."
            )
        if n_bootstrap < 2:
            raise ValueError(f"n_bootstrap must be at least 2, got {n_bootstrap}.")
        y, _ = self._per_draw(output)
        fit = fit_sobol(
            self.config.prior,
            self.perturbed_tags,
            self.sigma_samples,
            y,
            n_bootstrap=n_bootstrap,
            seed=self.config.seed,
        )

        def interval(replicates: npt.NDArray[np.float64]) -> tuple[float, float]:
            lo, hi = np.percentile(replicates, [2.5, 97.5])
            return float(lo), float(hi)

        return SobolIndices(
            output=output,
            tissues={
                int(tag): SobolIndex(
                    float(fit.first[j, 0]),
                    float(fit.total[j, 0]),
                    interval(fit.first_replicates[:, j, 0]),
                    interval(fit.total_replicates[:, j, 0]),
                )
                for j, tag in enumerate(self.perturbed_tags)
            },
            interactions=float(fit.interactions[0]),
            interactions_interval=interval(fit.interactions_replicates[:, 0]),
            r2=float(fit.r2[0]),
            degree=int(fit.degree[0]),
        )

    def to_numpy(self) -> ConductivityUQResult:
        """Copy any device arrays to NumPy."""

        def host(a: ArrayT | None) -> npt.NDArray[Any] | None:
            return None if a is None else cp.asnumpy(a)

        maps = self.sobol_maps
        return replace(
            self,
            mean_magnE=host(self.mean_magnE),
            std_magnE=host(self.std_magnE),
            cov_magnE=host(self.cov_magnE),
            vols=host(self.vols),
            tet_tags=host(self.tet_tags),
            barycenters_mm=host(self.barycenters_mm),
            sobol_maps=None
            if maps is None
            else replace(maps, first=host(maps.first), total=host(maps.total)),
        )

    def save(self, path: str | Path) -> None:
        """Write the result, with the configuration that drew it, to a self-contained HDF5 file.

        Moment arrays and Sobol maps the run did not retain are absent from the file and load
        back as ``None``.
        """
        host = self.to_numpy()
        with _files.create(path, _files.CONDUCTIVITY_UQ_RESULT, _FORMAT_VERSION) as h5f:
            _files.write_arrays(h5f, {name: getattr(host, name) for name in _MAPS}, "gzip")
            _files.write_arrays(h5f, {name: getattr(host, name) for name in _PER_DRAW})
            h5f.create_dataset("sigma_samples", data=host.sigma_samples)
            _files.write_columns(h5f, "percentile_samples", host.percentile_samples)
            _files.write_columns(h5f, "roi_samples", host.roi_samples)
            _files.write_attrs(h5f, {name: getattr(host, name) for name in _SCALARS})
            h5f.attrs["perturbed_tags"] = np.asarray(host.perturbed_tags, dtype=np.int32)
            write_placement(h5f, host.placement, host.pose)
            _files.write_provenance(h5f, host.provenance)
            if host.sobol_maps is not None:
                maps = {"first": host.sobol_maps.first, "total": host.sobol_maps.total}
                _files.write_arrays(h5f.create_group("sobol_maps"), maps, "gzip")
            if host.mean_field is not None:
                _files.write_metrics(h5f.create_group("mean_field"), host.mean_field)
            if host.config is not None:
                _write_config(h5f.create_group("config"), host.config)

    @classmethod
    def load(cls, path: str | Path) -> ConductivityUQResult:
        """Read a saved conductivity-UQ result into NumPy arrays."""
        with _files.read(path, _files.CONDUCTIVITY_UQ_RESULT, _FORMAT_VERSION) as h5f:
            n = int(h5f.attrs["n_samples"])
            sigma = np.asarray(h5f["sigma_samples"])
            per_draw = {name: _files.read_array(h5f, name) for name in _PER_DRAW}
            percentile_samples = _files.read_columns(h5f, "percentile_samples")
            roi_samples = _files.read_columns(h5f, "roi_samples")
            columns = (
                sigma,
                *per_draw.values(),
                *percentile_samples.values(),
                *roi_samples.values(),
            )
            if any(a is not None and a.shape[0] != n for a in columns):
                raise ValueError(f"{path}: the per-draw arrays do not all hold {n} draws.")
            tags = tuple(int(t) for t in h5f.attrs["perturbed_tags"])
            placement, pose = read_placement(h5f)
            maps = None
            if "sobol_maps" in h5f:
                maps = SobolMaps(
                    tags,
                    np.asarray(h5f["sobol_maps/first"]),
                    np.asarray(h5f["sobol_maps/total"]),
                )
            return cls(
                **{name: _files.read_array(h5f, name) for name in _MAPS},
                **per_draw,
                sigma_samples=sigma,
                percentile_samples=percentile_samples,
                roi_samples=roi_samples,
                n_samples=n,
                perturbed_tags=tags,
                placement=placement,
                pose=pose,
                coil_name=str(h5f.attrs["coil_name"]),
                didt=float(h5f.attrs["didt"]),
                recovery=cast("Recovery", str(h5f.attrs["recovery"])),
                provenance=_files.read_provenance(h5f),
                sobol_maps=maps,
                mean_field=(
                    _files.read_metrics(h5f["mean_field"]) if "mean_field" in h5f else None
                ),
                config=_read_config(h5f["config"]) if "config" in h5f else None,
            )


_FAMILIES: dict[str, type[Distribution]] = {"beta": Beta, "uniform": Uniform}


def _write_config(grp: h5py.Group, config: ConductivityUQConfig) -> None:
    _files.write_attrs(grp, {"n_samples": config.n_samples, "seed": config.seed})
    prior = grp.create_group("prior")
    for tag, dist in config.prior.items():
        family = next(name for name, cls in _FAMILIES.items() if isinstance(dist, cls))
        _files.write_attrs(prior.create_group(str(tag)), {"family": family, **asdict(dist)})


def _read_config(grp: h5py.Group) -> ConductivityUQConfig:
    tissues: dict[int, Distribution] = {}
    for tag, g in grp["prior"].items():
        parameters = {name: float(value) for name, value in g.attrs.items() if name != "family"}
        tissues[int(tag)] = _FAMILIES[str(g.attrs["family"])](**parameters)
    return ConductivityUQConfig(
        Prior(tissues),
        n_samples=int(grp.attrs["n_samples"]),
        seed=int(grp.attrs["seed"]),
    )
