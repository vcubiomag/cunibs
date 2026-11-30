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


def _check_range(name: str, lo: float, hi: float) -> tuple[float, float]:
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError(
            f"{name} needs finite bounds with 0 < lo < hi, got lo={lo!r}, hi={hi!r}."
        )
    return lo, hi


def _bounds(lo: float, hi: float) -> str:
    return f"{lo:g} to {hi:g} S/m"


@dataclass(frozen=True, init=False)
class Uniform:
    """A conductivity drawn uniformly between ``lo`` and ``hi`` S/m."""

    lo: float
    hi: float

    def __init__(self, lo: float, hi: float) -> None:
        lo, hi = _check_range("Uniform", lo, hi)
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    def mean(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def std(self) -> float:
        return (self.hi - self.lo) / math.sqrt(12.0)

    def ppf(self, u: cp.ndarray) -> cp.ndarray:
        """The conductivities at quantiles ``u`` in [0, 1)."""
        return self.lo + (self.hi - self.lo) * u

    def __str__(self) -> str:
        return f"uniform on {_bounds(self.lo, self.hi)}"


@dataclass(frozen=True, init=False)
class Beta:
    """A conductivity drawn from a beta(``a``, ``b``) distribution scaled to ``lo``-``hi`` S/m.

    The parameters follow SimNIBS's ``distribution_parameters=[a, b, lo, hi]``.
    """

    lo: float
    hi: float
    a: float = 3.0
    b: float = 3.0

    def __init__(self, lo: float, hi: float, a: float = 3.0, b: float = 3.0) -> None:
        lo, hi = _check_range("Beta", lo, hi)
        a, b = float(a), float(b)
        if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
            raise ValueError(f"Beta needs finite shapes a, b > 0, got a={a!r}, b={b!r}.")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)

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
        return f"beta({self.a:g}, {self.b:g}) on {_bounds(self.lo, self.hi)}"


type Distribution = Beta | Uniform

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


def _tissue_name(tag: int) -> str:
    label = VOLUME_KEY_TO_LABEL[tag]
    return "CSF" if label == "csf" else label.replace("_", " ")


class Prior(Mapping[int, Distribution]):
    """An independent conductivity distribution for each tissue that varies.

    Tissues are named by volume tag or by label (``"gray_matter"``) and stored as tags. The
    tissues a prior names vary, and every other tissue keeps its nominal conductivity.
    """

    __slots__ = ("_items",)

    def __init__(self, tissues: TissueMapping[Distribution]) -> None:
        items: dict[int, Distribution] = {}
        for key, dist in tissues.items():
            tag = as_tissue_tag(key, "Prior")
            if tag in items:
                raise ValueError(f"Prior names tissue {tag} twice.")
            if not isinstance(dist, Beta | Uniform):
                raise TypeError(
                    f"Prior[{key!r}] must be a uq.Beta or uq.Uniform, got {type(dist).__name__}."
                )
            items[tag] = dist
        if not items:
            raise ValueError("A prior must name at least one tissue.")
        self._items = dict(sorted(items.items()))

    def __getitem__(self, tag: int) -> Distribution:
        return self._items[tag]

    def __iter__(self) -> Iterator[int]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        return self._items == other._items if isinstance(other, Prior) else NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self._items.items()))

    def replace(self, **tissues: Distribution) -> Prior:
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
        return "; ".join(f"{_tissue_name(t)} {d}" for t, d in self._items.items())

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
