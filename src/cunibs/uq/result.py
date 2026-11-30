"""What a conductivity Monte Carlo reports: field moments and one value per draw."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import cupy as cp
import h5py
import numpy as np
import numpy.typing as npt

from cunibs import metrics
from cunibs._common import (
    DEFAULT_REGION,
    check_format_version,
    check_roi_names,
    corrupt_as_value_error,
    opt_array,
    read_metrics,
    read_provenance,
    write_metrics,
    write_provenance,
)
from cunibs.placement.pose import CoilPose, Placement, read_request, write_request
from cunibs.uq.config import ConductivityUQConfig
from cunibs.uq.prior import Beta, Prior, Uniform

if TYPE_CHECKING:
    from collections.abc import Iterable

    from cunibs.fem import Recovery
    from cunibs.metrics import ArrayT
    from cunibs.uq.config import Design
    from cunibs.uq.prior import Distribution

_FORMAT_VERSION = 2

_PERCENTILE_NAME = re.compile(r"p\d+(\.\d+)?")
_RESERVED = ("focality", "center_of_gravity")


def check_output_names(names: Iterable[str]) -> None:
    """Reject ROI names a result could not store or that collide with a per-draw output's name."""
    names = list(names)
    check_roi_names(names)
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
    """A tissue's first-order and total-order Sobol index for one output.

    ``total`` is ``None`` unless the run used ``design="saltelli"``.
    """

    first: float
    total: float | None


@dataclass(eq=False)
class ConductivityUQResult:
    """A conductivity Monte Carlo for one placement.

    ``mean_magnE``, ``std_magnE`` and ``cov_magnE`` are the per-tetrahedron mean, standard
    deviation and coefficient of variation (std / mean) of ``|E|`` over the draws. They are
    ``None`` unless the run asked for them with ``moments=True``. ``mean_field`` holds the
    gray-matter metrics of the mean ``|E|`` map.

    The per-draw outputs hold one entry per draw, in the row order of ``sigma_samples``:
    ``percentile_samples`` (gray-matter percentiles of ``|E|``, keyed ``"p99.9"``),
    ``focality_samples`` (gray-matter volume at or above half the 99.9th percentile, m³),
    ``center_of_gravity_samples`` (that volume's ``|E|``-weighted centroid, mm) and
    ``roi_samples`` (volume-weighted ROI mean ``|E|``, V/m). The gray-matter ones are empty or
    ``None`` on a mesh with no gray matter.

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

    def mean_field_metrics(
        self,
        region: metrics.Region = DEFAULT_REGION,
        *,
        region_slice: metrics.RegionSlice | None = None,
    ) -> metrics.FieldMetrics:
        """Metrics of the mean ``|E|`` map over ``region``.

        Gray matter comes from ``mean_field``; another region needs ``moments=True``.
        ``region_slice``, when given, is that region's prebuilt slice.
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
        if region_slice is None or region_slice.region != region:
            region_slice = metrics.region_slice(
                self.vols, self.barycenters_mm, self.tet_tags, region
            )
        return region_slice.summarize(self.mean_magnE)

    def _independent_rows(self) -> slice:
        """The rows that are independent draws: all of them, or A and B of a Saltelli layout."""
        if self.config is not None and self.config.design == "saltelli":
            return slice(0, 2 * self.config.n_samples)
        return slice(0, self.n_samples)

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
            mean = cog[self._independent_rows()].mean(axis=0)
            return np.linalg.norm(cog - mean, axis=1), "mm"
        gray_matter = [] if self.focality_samples is None else ["focality", "center_of_gravity"]
        available = [*self.percentile_samples, *gray_matter, *self.roi_samples]
        raise ValueError(
            f"Unknown output {output!r}; this result records {available}. "
            '"center_of_gravity" is each draw\'s distance from the mean centre of gravity.'
        )

    def describe(self, output: str) -> SampleSummary:
        """The spread of one per-draw output: mean, SD, CoV, central quantiles, and their errors.

        ``output`` is a recorded percentile (``"p99.9"``), ``"focality"``, ``"center_of_gravity"``
        (each draw's distance from the mean centre of gravity) or a recorded ROI name. A Saltelli
        run is described by its two independent blocks of draws.
        """
        y, unit = self._per_draw(output)
        y = y[self._independent_rows()]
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

    def sobol(self, output: str, n_bins: int | None = None) -> dict[int, SobolIndex]:
        """Each varying tissue's Sobol indices for one per-draw output, keyed by tag.

        With ``design="random"``, the first-order index ``Var(E[y | σ_j]) / Var(y)`` comes from the
        draws themselves (Plischke, Borgonovo and Smith 2013): they are sorted by ``σ_j`` and split
        into ``n_bins`` bins of equal count (default ``round(sqrt(n))``), and the variance of the bin
        means, less its expected sampling part, is divided by the output's variance. ``total`` is
        ``None``, and ``1 - sum(first)`` bounds the share interactions carry.

        With ``design="saltelli"``, the first-order index uses the estimator of Saltelli et al.
        (2010) and the total-order index that of Jansen (1999). ``n_bins`` does not apply.

        Sobol indices assume independent inputs, so draws supplied directly have none.
        """
        if self.config is None:
            raise ValueError(
                "Sobol indices need draws from a ConductivityUQConfig, whose tissues are "
                "independent; these draws were supplied directly."
            )
        y, _ = self._per_draw(output)
        if self.config.design == "saltelli":
            if n_bins is not None:
                raise ValueError("n_bins applies to design='random' only.")
            return self._saltelli(y)
        return self._given_data(y, n_bins)

    def _given_data(
        self, y: npt.NDArray[np.float64], n_bins: int | None
    ) -> dict[int, SobolIndex]:
        n = y.shape[0]
        bins = round(math.sqrt(n)) if n_bins is None else int(n_bins)
        if not 2 <= bins <= n // 2:
            raise ValueError(
                f"n_bins must be between 2 and n_samples // 2 ({n // 2}), got {bins}; the "
                "estimate needs at least two draws in each of at least two bins."
            )
        total = y.var()
        if total == 0.0:
            return {int(t): SobolIndex(0.0, None) for t in self.perturbed_tags}
        x = np.asarray(self.sigma_samples, dtype=np.float64)
        out: dict[int, SobolIndex] = {}
        for j, tag in enumerate(self.perturbed_tags):
            groups = np.array_split(y[np.argsort(x[:, j], kind="stable")], bins)
            between = sum(g.size * (g.mean() - y.mean()) ** 2 for g in groups) / n
            noise = sum(g.var(ddof=1) for g in groups) / n
            out[int(tag)] = SobolIndex(float(max(between - noise, 0.0) / total), None)
        return out

    def _saltelli(self, y: npt.NDArray[np.float64]) -> dict[int, SobolIndex]:
        assert self.config is not None
        n = self.config.n_samples
        p = len(self.perturbed_tags)
        independent = y[: 2 * n]
        total = independent.var()
        if total == 0.0:
            return {int(t): SobolIndex(0.0, 0.0) for t in self.perturbed_tags}
        # Centred first: E[y_AB - y_A] is zero, so this leaves the first-order estimate's
        # expectation alone and removes the noise y's mean would otherwise multiply into it.
        y = y - independent.mean()
        y_a, y_b = y[:n], y[n : 2 * n]
        y_ab = y[2 * n :].reshape(p, n)
        return {
            int(tag): SobolIndex(
                float(np.mean(y_b * (y_ab[j] - y_a)) / total),
                float(np.mean((y_a - y_ab[j]) ** 2) / (2.0 * total)),
            )
            for j, tag in enumerate(self.perturbed_tags)
        }

    def to_numpy(self) -> ConductivityUQResult:
        """Copy any device arrays to NumPy."""

        def host(a: ArrayT | None) -> npt.NDArray[Any] | None:
            return None if a is None else cp.asnumpy(a)

        return replace(
            self,
            mean_magnE=host(self.mean_magnE),
            std_magnE=host(self.std_magnE),
            cov_magnE=host(self.cov_magnE),
            vols=host(self.vols),
            tet_tags=host(self.tet_tags),
            barycenters_mm=host(self.barycenters_mm),
        )

    def save(self, path: str | Path) -> None:
        """Write the result, with the configuration that drew it, to a self-contained HDF5 file.

        Moment arrays the run did not retain are absent from the file and load back as ``None``.
        """
        check_output_names(self.roi_samples)
        with h5py.File(Path(path), "w") as h5f:
            for name in (
                "mean_magnE",
                "std_magnE",
                "cov_magnE",
                "vols",
                "tet_tags",
                "barycenters_mm",
            ):
                arr = getattr(self, name)
                if arr is None:
                    continue
                h5f.create_dataset(name, data=cp.asnumpy(arr), compression="gzip")
            h5f.create_dataset("sigma_samples", data=np.asarray(self.sigma_samples))
            if self.mean_field is not None:
                write_metrics(h5f.create_group("mean_field"), self.mean_field)
            if self.config is not None:
                _write_config(h5f.create_group("config"), self.config)
            pct = h5f.create_group("percentile_samples")
            for name, arr in self.percentile_samples.items():
                pct.create_dataset(name, data=np.asarray(arr))
            roi = h5f.create_group("roi_samples")
            for roi_name, arr in self.roi_samples.items():
                roi.create_dataset(roi_name, data=np.asarray(arr))
            for name in ("focality_samples", "center_of_gravity_samples"):
                arr = getattr(self, name)
                if arr is not None:
                    h5f.create_dataset(name, data=np.asarray(arr))
            h5f.attrs["format_version"] = _FORMAT_VERSION
            h5f.attrs["recovery"] = self.recovery
            h5f.attrs["n_samples"] = self.n_samples
            h5f.attrs["perturbed_tags"] = np.asarray(self.perturbed_tags, dtype=np.int32)
            h5f.attrs["coil_name"] = self.coil_name
            h5f.attrs["didt"] = self.didt
            write_request(h5f, self.placement)
            if self.provenance is not None:
                write_provenance(h5f, self.provenance)

    @classmethod
    def load(cls, path: str | Path) -> ConductivityUQResult:
        """Read a saved conductivity-UQ result into NumPy arrays."""
        with corrupt_as_value_error(path), h5py.File(Path(path), "r") as h5f:
            check_format_version(h5f, path, _FORMAT_VERSION)
            n = int(h5f.attrs["n_samples"])
            # HDF5 stores a name holding a slash as nested groups, so walk them.
            roi_samples: dict[str, npt.NDArray[np.float64]] = {}

            def read_roi(name: str, node: h5py.Group | h5py.Dataset) -> None:
                if isinstance(node, h5py.Dataset):
                    roi_samples[name] = np.asarray(node)

            h5f["roi_samples"].visititems(read_roi)
            percentile_samples = {
                name: np.asarray(ds) for name, ds in h5f["percentile_samples"].items()
            }
            sigma = np.asarray(h5f["sigma_samples"])
            per_draw = [
                sigma,
                *roi_samples.values(),
                *percentile_samples.values(),
                *(
                    np.asarray(h5f[name])
                    for name in ("focality_samples", "center_of_gravity_samples")
                    if name in h5f
                ),
            ]
            if any(a.shape[0] != n for a in per_draw):
                raise ValueError(f"{path}: the per-draw arrays do not all hold {n} draws.")
            return cls(
                mean_magnE=opt_array(h5f, "mean_magnE"),
                std_magnE=opt_array(h5f, "std_magnE"),
                cov_magnE=opt_array(h5f, "cov_magnE"),
                mean_field=read_metrics(h5f["mean_field"]) if "mean_field" in h5f else None,
                n_samples=n,
                perturbed_tags=tuple(int(t) for t in h5f.attrs["perturbed_tags"]),
                sigma_samples=sigma,
                config=_read_config(h5f["config"]) if "config" in h5f else None,
                vols=opt_array(h5f, "vols"),
                tet_tags=opt_array(h5f, "tet_tags"),
                barycenters_mm=opt_array(h5f, "barycenters_mm"),
                placement=read_request(h5f),
                coil_name=str(h5f.attrs["coil_name"]),
                didt=float(h5f.attrs["didt"]),
                recovery=cast("Recovery", str(h5f.attrs.get("recovery", "raw"))),
                provenance=read_provenance(h5f),
                percentile_samples=percentile_samples,
                focality_samples=opt_array(h5f, "focality_samples"),
                center_of_gravity_samples=opt_array(h5f, "center_of_gravity_samples"),
                roi_samples=roi_samples,
            )


def _write_config(grp: h5py.Group, config: ConductivityUQConfig) -> None:
    grp.attrs["n_samples"] = config.n_samples
    grp.attrs["seed"] = config.seed
    grp.attrs["design"] = config.design
    prior = grp.create_group("prior")
    for tag, dist in config.prior.items():
        g = prior.create_group(str(tag))
        g.attrs["lo"] = dist.lo
        g.attrs["hi"] = dist.hi
        if isinstance(dist, Beta):
            g.attrs["family"] = "beta"
            g.attrs["a"] = dist.a
            g.attrs["b"] = dist.b
        else:
            g.attrs["family"] = "uniform"


def _read_config(grp: h5py.Group) -> ConductivityUQConfig:
    tissues: dict[int, Distribution] = {}
    for name, g in grp["prior"].items():
        family = str(g.attrs["family"])
        lo, hi = float(g.attrs["lo"]), float(g.attrs["hi"])
        if family == "beta":
            tissues[int(name)] = Beta(lo, hi, float(g.attrs["a"]), float(g.attrs["b"]))
        elif family == "uniform":
            tissues[int(name)] = Uniform(lo, hi)
        else:
            raise ValueError(f"unknown conductivity distribution {family!r} in the file")
    return ConductivityUQConfig(
        Prior(tissues),
        n_samples=int(grp.attrs["n_samples"]),
        seed=int(grp.attrs["seed"]),
        design=cast("Design", str(grp.attrs["design"])),
    )
