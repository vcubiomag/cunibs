"""Conductivity draws for Monte Carlo conductivity UQ, from a prior or supplied directly."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs.uq.prior import SATURNINO_2019, Prior, as_tissue_tag

if TYPE_CHECKING:
    from collections.abc import Iterable

    from cunibs.uq.prior import TissueMapping

type Design = Literal["random", "saltelli"]


def _check_count(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


@dataclass(frozen=True, init=False)
class ConductivityUQConfig:
    """How a conductivity Monte Carlo draws its conductivities.

    ``prior`` names the tissues that vary and their distributions; every other tissue keeps its
    nominal conductivity. The default is :data:`~cunibs.uq.SATURNINO_2019`.

    ``design="random"`` solves ``n_samples`` independent draws. ``design="saltelli"`` solves
    ``n_samples * (P + 2)`` draws for ``P`` varying tissues in the layout of Saltelli et al. (2010),
    which :meth:`~cunibs.uq.ConductivityUQResult.sobol` needs for total-order indices.

    Each tissue draws from its own random stream, seeded by ``seed`` and its tag, so draw ``k`` of a
    tissue is the same on every subject and placement, whichever other tissues vary.
    """

    prior: Prior
    n_samples: int
    seed: int
    design: Design

    def __init__(
        self,
        prior: Prior = SATURNINO_2019,
        n_samples: int = 500,
        seed: int = 0,
        design: Design = "random",
    ) -> None:
        if not isinstance(prior, Prior):
            raise TypeError(f"prior must be a uq.Prior, got {type(prior).__name__}.")
        n = _check_count("n_samples", n_samples, 1)
        if design not in get_args(Design.__value__):
            raise ValueError(
                f"design must be one of {get_args(Design.__value__)}, got {design!r}."
            )
        if design == "saltelli" and n < 2:
            raise ValueError("The Saltelli design needs n_samples >= 2.")
        object.__setattr__(self, "prior", prior)
        object.__setattr__(self, "n_samples", n)
        object.__setattr__(self, "seed", _check_count("seed", seed, 0))
        object.__setattr__(self, "design", design)

    def draw(self, mesh_tags: Iterable[int]) -> ConductivityDraws:
        """The conductivities this configuration solves on a mesh holding ``mesh_tags``.

        A tissue of the prior that the mesh does not hold is skipped with a warning, since its
        draws would change nothing. A prior naming none of the mesh's tissues raises.
        """
        present = {int(t) for t in mesh_tags}
        missing = sorted(set(self.prior) - present)
        tags = tuple(t for t in self.prior if t in present)
        if not tags:
            raise ValueError(
                f"The prior varies tissues {sorted(self.prior)} but the mesh holds none of them "
                f"(it holds {sorted(present)})."
            )
        if missing:
            warnings.warn(
                f"Skipping tissues {missing}: the prior varies them but the mesh holds none of "
                f"their elements (it holds {sorted(present)}).",
                stacklevel=2,
            )
        a = self._quantiles(tags, 0)
        if self.design == "saltelli":
            b = self._quantiles(tags, 1)
            blocks = [a, b]
            for j in range(len(tags)):
                ab = a.copy()
                ab[:, j] = b[:, j]
                blocks.append(ab)
            u = np.concatenate(blocks)
        else:
            u = a
        u_dev = cp.asarray(u)
        sigma = cp.empty_like(u_dev)
        for j, tag in enumerate(tags):
            sigma[:, j] = self.prior[tag].ppf(u_dev[:, j])
        return ConductivityDraws._make(tags, cp.asnumpy(sigma), self)

    def _quantiles(self, tags: tuple[int, ...], stream: int) -> npt.NDArray[np.float64]:
        """``(n_samples, len(tags))`` uniforms, each column from its own tissue's stream."""
        return np.stack(
            [
                np.random.default_rng([self.seed, tag, stream]).random(self.n_samples)
                for tag in tags
            ],
            axis=1,
        )

    def __str__(self) -> str:
        if self.design == "saltelli":
            layout = f"Saltelli design on {self.n_samples} base draws"
        else:
            layout = f"{self.n_samples} independent draws"
        return f"{layout}, seed {self.seed}: {self.prior}"


@dataclass(frozen=True, eq=False, init=False)
class ConductivityDraws:
    """The conductivity vectors a Monte Carlo solves, one row per draw.

    Build one from your own arrays to solve conductivities no prior expresses: calibrated values,
    an external sampling design, tissues tied by a fixed ratio, or a one-at-a-time sweep. Tissues
    not named keep their nominal conductivity. :meth:`ConductivityUQConfig.draw` builds one from a
    prior.

    ``sigma`` is ``(n_samples, len(tags))`` in S/m, columns in ``tags`` order. ``config`` is the
    configuration that drew them, or ``None`` for draws you supplied.
    """

    tags: tuple[int, ...]
    sigma: npt.NDArray[np.float64]
    config: ConductivityUQConfig | None

    def __init__(self, draws: TissueMapping[npt.ArrayLike]) -> None:
        columns: dict[int, npt.NDArray[np.float64]] = {}
        for key, values in draws.items():
            tag = as_tissue_tag(key, "ConductivityDraws")
            if tag in columns:
                raise ValueError(f"ConductivityDraws names tissue {tag} twice.")
            col = np.asarray(values, dtype=np.float64)
            if col.ndim != 1 or col.size == 0:
                raise ValueError(
                    f"ConductivityDraws[{key!r}] must be a non-empty 1-D array, got shape "
                    f"{col.shape}."
                )
            if not (np.isfinite(col).all() and (col > 0.0).all()):
                raise ValueError(f"ConductivityDraws[{key!r}] must be finite and > 0 S/m.")
            columns[tag] = col
        if not columns:
            raise ValueError("ConductivityDraws must name at least one tissue.")
        lengths = {c.size for c in columns.values()}
        if len(lengths) != 1:
            raise ValueError(
                f"Every tissue needs the same number of draws, got {sorted(lengths)}."
            )
        tags = tuple(sorted(columns))
        self._set(tags, np.stack([columns[t] for t in tags], axis=1), None)

    @classmethod
    def _make(
        cls,
        tags: tuple[int, ...],
        sigma: npt.NDArray[np.float64],
        config: ConductivityUQConfig | None,
    ) -> ConductivityDraws:
        out = cls.__new__(cls)
        out._set(tags, sigma, config)
        return out

    def _set(
        self,
        tags: tuple[int, ...],
        sigma: npt.NDArray[np.float64],
        config: ConductivityUQConfig | None,
    ) -> None:
        sigma = np.ascontiguousarray(sigma, dtype=np.float64)
        sigma.setflags(write=False)
        object.__setattr__(self, "tags", tags)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "config", config)

    @property
    def n_samples(self) -> int:
        return int(self.sigma.shape[0])

    @property
    def center(self) -> npt.NDArray[np.float64]:
        """Each tissue's mean conductivity in S/m: the prior's, or the draws' when supplied.

        Taken from the prior when there is one, so it does not move with the number of draws.
        """
        if self.config is not None:
            return np.array([self.config.prior[t].mean for t in self.tags])
        return self.sigma.mean(axis=0)

    @property
    def spread(self) -> npt.NDArray[np.float64]:
        """Each tissue's standard deviation in S/m: the prior's, or the draws' when supplied."""
        if self.config is not None:
            return np.array([self.config.prior[t].std for t in self.tags])
        return self.sigma.std(axis=0)

    def on_mesh(self, mesh_tags: Iterable[int]) -> ConductivityDraws:
        """These draws without the tissues a mesh holding ``mesh_tags`` lacks, with a warning."""
        present = {int(t) for t in mesh_tags}
        keep = [j for j, t in enumerate(self.tags) if t in present]
        if not keep:
            raise ValueError(
                f"The draws vary tissues {list(self.tags)} but the mesh holds none of them (it "
                f"holds {sorted(present)})."
            )
        if len(keep) == len(self.tags):
            return self
        if self.config is not None:
            raise ValueError(
                "These draws came from a ConductivityUQConfig for another mesh. Draw them for this "
                "mesh with config.draw(), which keeps the tissues aligned across meshes."
            )
        warnings.warn(
            f"Skipping tissues {sorted(set(self.tags) - present)}: the draws vary them but the "
            f"mesh holds none of their elements (it holds {sorted(present)}).",
            stacklevel=2,
        )
        return ConductivityDraws._make(
            tuple(self.tags[j] for j in keep), self.sigma[:, keep], self.config
        )
