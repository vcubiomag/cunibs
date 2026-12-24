"""Conductivity draws for Monte Carlo conductivity UQ, from a prior or supplied directly."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import numpy.typing as npt

from cunibs.uq.prior import SATURNINO_2019, Prior, as_tissue_tag

if TYPE_CHECKING:
    from collections.abc import Iterable

    from cunibs.uq.prior import TissueMapping


@dataclass(frozen=True)
class ConductivityUQConfig:
    """How a conductivity Monte Carlo draws its conductivities.

    ``prior`` names the tissues that vary and their distributions; every other tissue keeps its
    nominal conductivity. The default is :data:`~cunibs.uq.SATURNINO_2019`.

    The ``n_samples`` draws are independent. Each tissue draws from its own random stream, seeded
    by ``seed`` and its tag, so draw ``k`` of a tissue is the same on every subject and placement,
    whichever other tissues vary.
    """

    prior: Prior = SATURNINO_2019
    n_samples: int = 500
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.prior, Prior):
            raise TypeError(f"prior must be a uq.Prior, got {type(self.prior).__name__}.")
        for name, least in (("n_samples", 1), ("seed", 0)):
            value = getattr(self, name)
            if not isinstance(value, int | np.integer) or value < least:
                raise ValueError(f"{name} must be an integer >= {least}, got {value!r}.")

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

        # Each column comes from its own tissue's stream, so a tissue's draws do not depend on
        # which other tissues vary. The trailing zero keeps the streams earlier versions drew.
        def column(tag: int) -> npt.NDArray[np.float64]:
            u = np.random.default_rng([self.seed, tag, 0]).random(self.n_samples)
            return cp.asnumpy(self.prior[tag].ppf(cp.asarray(u)))

        return ConductivityDraws({tag: column(tag) for tag in tags}, self)

    def __str__(self) -> str:
        return f"{self.n_samples} independent draws, seed {self.seed}: {self.prior}"


class ConductivityDraws:
    """The conductivity vectors a Monte Carlo solves, one row per draw.

    Build one from your own arrays to solve conductivities no prior expresses: calibrated values,
    an external sampling design, tissues tied by a fixed ratio, or a one-at-a-time sweep. Tissues
    not named keep their nominal conductivity. :meth:`ConductivityUQConfig.draw` builds one from a
    prior.

    ``sigma`` is ``(n_samples, len(tags))`` in S/m, read-only, columns in ``tags`` order.
    ``config`` is the configuration that drew them, or ``None`` for draws you supplied.
    """

    def __init__(
        self,
        draws: TissueMapping[npt.ArrayLike],
        config: ConductivityUQConfig | None = None,
    ) -> None:
        columns: dict[int, npt.NDArray[np.float64]] = {}
        for key, values in draws.items():
            tag = as_tissue_tag(key, "ConductivityDraws")
            if tag in columns:
                raise ValueError(f"ConductivityDraws names tissue {tag} twice.")
            columns[tag] = np.asarray(values, dtype=np.float64)
        if len({c.shape for c in columns.values()}) != 1 or any(
            c.ndim != 1 or c.size == 0 for c in columns.values()
        ):
            shapes = {tag: c.shape for tag, c in columns.items()}
            raise ValueError(
                "ConductivityDraws takes one non-empty 1-D array per tissue, all of one length, "
                f"got shapes {shapes}."
            )
        self.config = config
        self.tags = tuple(sorted(columns))
        self.sigma = np.stack([columns[t] for t in self.tags], axis=1)
        if not (np.isfinite(self.sigma) & (self.sigma > 0.0)).all():
            raise ValueError("ConductivityDraws must be finite and > 0 S/m.")
        self.sigma.flags.writeable = False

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
        return ConductivityDraws({self.tags[j]: self.sigma[:, j] for j in keep})
