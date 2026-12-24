"""Pieces shared by the result types and the modules that build them."""

from __future__ import annotations

import functools
import warnings
import weakref
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import cupy as cp
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from cunibs import metrics
    from cunibs.adm.target import ResolvedTarget

# The region every result is summarised over up front. Others are computed on demand from
# a retained magnE.
DEFAULT_REGION: metrics.Region = "gray_matter"

NO_ROIS: Mapping[str, ResolvedTarget] = MappingProxyType({})


def weak_cache[K, V](fn: Callable[[K], V]) -> Callable[[K], V]:
    """Cache ``fn`` of one argument for as long as that argument lives.

    For device state derived from a coil or a solver context, which must go when its owner does.
    """
    cache: weakref.WeakKeyDictionary[K, V] = weakref.WeakKeyDictionary()

    @functools.wraps(fn)
    def cached(key: K) -> V:
        try:
            return cache[key]
        except KeyError:
            value = fn(key)
            # Another thread may read the state from its own stream, which must come after
            # the one that built it.
            cp.cuda.get_current_stream().synchronize()
            cache[key] = value
            return value

    return cached


def shared_on_host(array: cp.ndarray) -> npt.NDArray[Any]:
    """A host copy that several results may hold, read-only since an edit would reach them all."""
    out = cp.asnumpy(array)
    out.flags.writeable = False
    return out


def warn(message: str, category: type[Warning] = UserWarning) -> None:
    """Warn at the line outside the library that the call came from."""
    warnings.warn(message, category, skip_file_prefixes=(str(Path(__file__).parent),))


def check_didt(didt: float) -> None:
    if not np.isfinite(didt):
        raise ValueError(f"didt must be finite, got {didt!r}.")


def as_point(value: npt.ArrayLike) -> npt.NDArray[np.float64]:
    p = np.array(value, dtype=np.float64).reshape(-1)
    if p.shape != (3,):
        raise ValueError(f"Expected a 3-vector, got shape {np.shape(value)}.")
    return p
