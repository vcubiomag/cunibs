"""Conductivity priors: an independent distribution in S/m for each tissue that varies."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import cupyx.scipy.special as cps

from cunibs.fem.assembly import TISSUE_CONDUCTIVITY
from cunibs.mesh import VOLUME_KEY_TO_LABEL
from cunibs.metrics import region_tag

if TYPE_CHECKING:
    import cupy as cp

    from cunibs.mesh import TissueLabel


@dataclass(frozen=True)
class Beta:
    """A conductivity drawn from a beta(``a``, ``b``) distribution scaled to ``lo``-``hi`` S/m.

    The parameters follow SimNIBS's ``distribution_parameters=[a, b, lo, hi]``.
    """

    lo: float
    hi: float
    a: float = 3.0
    b: float = 3.0

    def __post_init__(self) -> None:
        if not 0.0 < self.lo < self.hi < math.inf:
            raise ValueError(f"{self!r} needs finite bounds with 0 < lo < hi.")
        if not (0.0 < self.a < math.inf and 0.0 < self.b < math.inf):
            raise ValueError(f"{self!r} needs finite shapes a, b > 0.")

    @property
    def mean(self) -> float:
        return self.lo + (self.hi - self.lo) * self.a / (self.a + self.b)

    @property
    def std(self) -> float:
        s = self.a + self.b
        return (self.hi - self.lo) * math.sqrt(self.a * self.b / (s * s * (s + 1.0)))

    def ppf(self, u: cp.ndarray) -> cp.ndarray:
        """The conductivities at quantiles ``u`` in [0, 1)."""
        return self.lo + (self.hi - self.lo) * cps.betaincinv(self.a, self.b, u)

    def __str__(self) -> str:
        family = "uniform" if self.a == self.b == 1.0 else f"beta({self.a:g}, {self.b:g})"
        return f"{family} on {self.lo:g} to {self.hi:g} S/m"


def Uniform(lo: float, hi: float) -> Beta:
    """A conductivity drawn uniformly between ``lo`` and ``hi`` S/m, which is a beta(1, 1)."""
    return Beta(lo, hi, 1.0, 1.0)


# Keyed by volume tag, by tissue label, or by a mix of both.
type TissueMapping[V] = (
    Mapping[int, V] | Mapping[TissueLabel, V] | Mapping[int | TissueLabel, V]
)


def as_tissue_tag(key: int | TissueLabel, what: str) -> int:
    """A tissue named by its volume tag or its label, as the tag."""
    tag = region_tag(key) if isinstance(key, str) else int(key)
    if tag not in TISSUE_CONDUCTIVITY:
        raise ValueError(
            f"{what} names tissue {key!r}, which has no built-in conductivity; use one of the "
            f"tags {sorted(TISSUE_CONDUCTIVITY)} or their tissue labels."
        )
    return tag


def tissue_name(tag: int) -> str:
    label = VOLUME_KEY_TO_LABEL[tag]
    return "CSF" if label == "csf" else label.replace("_", " ")


class Prior(Mapping[int, Beta]):
    """An independent :class:`Beta` or :func:`Uniform` conductivity for each tissue that varies.

    Tissues are named by volume tag or by label (``"gray_matter"``) and stored as tags. The
    tissues a prior names vary, and every other tissue keeps its nominal conductivity.
    """

    __slots__ = ("_items",)

    def __init__(self, tissues: TissueMapping[Beta]) -> None:
        items: dict[int, Beta] = {}
        for key, dist in tissues.items():
            tag = as_tissue_tag(key, "Prior")
            if tag in items:
                raise ValueError(f"Prior names tissue {tag} twice.")
            if not isinstance(dist, Beta):
                raise TypeError(
                    f"Prior[{key!r}] must be a uq.Beta or uq.Uniform, got {type(dist).__name__}."
                )
            items[tag] = dist
        if not items:
            raise ValueError("A prior must name at least one tissue.")
        self._items = dict(sorted(items.items()))

    def __getitem__(self, tag: int) -> Beta:
        return self._items[tag]

    def __iter__(self) -> Iterator[int]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        return self._items == other._items if isinstance(other, Prior) else NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self._items.items()))

    def replace(self, **tissues: Beta) -> Prior:
        """This prior with the named tissues set or added, by label."""
        return Prior(
            {
                **self._items,
                **{
                    as_tissue_tag(cast("TissueLabel", k), "replace"): d
                    for k, d in tissues.items()
                },
            }
        )

    def only(self, *tissues: int | TissueLabel) -> Prior:
        """This prior restricted to the named tissues."""
        tags = [as_tissue_tag(t, "only") for t in tissues]
        missing = sorted(set(tags) - set(self._items))
        if missing:
            raise ValueError(f"only() names tissues {missing} that this prior does not hold.")
        return Prior({t: self._items[t] for t in tags})

    def __str__(self) -> str:
        return "; ".join(f"{tissue_name(t)} {d}" for t, d in self._items.items())

    def __repr__(self) -> str:
        body = ", ".join(f"{VOLUME_KEY_TO_LABEL[t]!r}: {d!r}" for t, d in self._items.items())
        return f"Prior({{{body}}})"


# Saturnino et al. 2019 (NeuroImage 188:821), Table 1: beta(3, 3) on ranges from measurements of
# fresh or live tissue at low frequency near body temperature, tissues independent.
SATURNINO_2019 = Prior(
    {
        "white_matter": Beta(0.1, 0.4),
        "gray_matter": Beta(0.1, 0.6),
        "csf": Beta(1.2, 1.8),
        "scalp": Beta(0.2, 0.5),
        "cortical_bone": Beta(0.003, 0.012),
        "cancellous_bone": Beta(0.015, 0.040),
    }
)
