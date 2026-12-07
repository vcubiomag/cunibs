"""The HDF5 conventions every cuNIBS file shares.

A file holds one kind of object: a mesh, a coil, a field result or a conductivity-UQ result. Its
root attributes name the kind and that kind's format version, so a loader refuses a file of
another kind or version by name instead of failing on a dataset it does not find. An optional
value is absent from the file and loads back as ``None``.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from cunibs import metrics

MESH = "mesh"
COIL = "coil"
FIELD_RESULT = "field result"
CONDUCTIVITY_UQ_RESULT = "conductivity UQ result"


@contextmanager
def create(path: str | Path, kind: str, version: int) -> Iterator[h5py.File]:
    """A new file of ``kind`` at ``path``, replacing any there."""
    with h5py.File(Path(path), "w") as h5f:
        h5f.attrs["kind"] = kind
        h5f.attrs["format_version"] = version
        yield h5f


@contextmanager
def read(path: str | Path, kind: str, version: int) -> Iterator[h5py.File]:
    """The file of ``kind`` at ``path``, open for reading.

    A file of another kind or version raises ``ValueError``, and so does damage inside the file,
    for which h5py raises whichever of several exceptions its failing step happens to.
    """
    try:
        with h5py.File(Path(path), "r") as h5f:
            stored = h5f.attrs.get("kind")
            # The published head meshes were written without a kind.
            if stored != kind and not (stored is None and kind == MESH):
                held = "" if stored is None else f" (it holds a {plain(stored)})"
                raise ValueError(f"{path}: not a cuNIBS {kind} file{held}.")
            stored_version = int(h5f.attrs.get("format_version", 0))
            if stored_version != version:
                raise ValueError(
                    f"{path}: {kind} format version {stored_version} is not readable by this "
                    f"version of cuNIBS, which reads version {version}."
                )
            yield h5f
    except (RuntimeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{path}: corrupt {kind} file: {exc}") from exc


def plain(value: Any) -> Any:
    """An HDF5 attribute as a plain Python value."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, str | int | float) else str(value)


def write_attrs(grp: h5py.Group, values: Mapping[str, object]) -> None:
    """Store each value that is not ``None`` as an attribute of its name."""
    for name, value in values.items():
        if value is not None:
            grp.attrs[name] = value


def read_attr[T](grp: h5py.Group, name: str, as_type: Callable[[Any], T]) -> T | None:
    """An attribute :func:`write_attrs` may have left out."""
    return as_type(grp.attrs[name]) if name in grp.attrs else None


def write_arrays(
    grp: h5py.Group, arrays: Mapping[str, npt.ArrayLike | None], compression: str | None = None
) -> None:
    """Store each array that is not ``None`` as a dataset of its name."""
    for name, array in arrays.items():
        if array is not None:
            grp.create_dataset(name, data=np.asarray(array), compression=compression)


def read_array(grp: h5py.Group, name: str) -> npt.NDArray[Any] | None:
    """A dataset :func:`write_arrays` may have left out."""
    return np.asarray(grp[name]) if name in grp else None


def write_columns(grp: h5py.Group, name: str, columns: Mapping[str, npt.ArrayLike]) -> None:
    """Store equal-length arrays as the columns of one dataset that also holds their names.

    The names are data, not paths, so any string is a usable one. No columns, no dataset.
    """
    if columns:
        dset = grp.create_dataset(
            name, data=np.stack([np.asarray(c) for c in columns.values()], 1)
        )
        dset.attrs["names"] = np.array(list(columns), dtype=h5py.string_dtype())


def read_columns(grp: h5py.Group, name: str) -> dict[str, npt.NDArray[Any]]:
    """The columns :func:`write_columns` stored, by name."""
    if name not in grp:
        return {}
    data = np.asarray(grp[name])
    names = [plain(n) for n in grp[name].attrs["names"]]
    if len(names) != data.shape[1]:
        raise ValueError(f"{name} holds {data.shape[1]} columns but names {len(names)}.")
    return {n: np.ascontiguousarray(data[:, j]) for j, n in enumerate(names)}


def write_provenance(h5f: h5py.File, provenance: Mapping[str, object] | None) -> None:
    """Store what produced a result in a ``provenance`` group."""
    if provenance is not None:
        write_attrs(h5f.create_group("provenance"), provenance)


def read_provenance(h5f: h5py.File) -> dict[str, Any] | None:
    if "provenance" not in h5f:
        return None
    return {name: plain(value) for name, value in h5f["provenance"].attrs.items()}


def write_metrics(grp: h5py.Group, m: metrics.FieldMetrics) -> None:
    write_attrs(
        grp,
        {
            "region": m["region"],
            "peak_magnE": m["peak_magnE"],
            "region_volume_m3": m["region_volume_m3"],
            "peak_location_mm": m["peak_location_mm"],
            "center_of_gravity_mm": m["center_of_gravity_mm"],
        },
    )
    for name in ("focality_m3", "distribution"):
        write_attrs(grp.create_group(name), m[name])


def read_metrics(grp: h5py.Group) -> metrics.FieldMetrics:
    a = grp.attrs
    return {
        "region": cast("metrics.Region", str(a["region"])),
        "peak_magnE": float(a["peak_magnE"]),
        "peak_location_mm": np.asarray(a["peak_location_mm"]),
        "center_of_gravity_mm": np.asarray(a["center_of_gravity_mm"]),
        "region_volume_m3": float(a["region_volume_m3"]),
        "focality_m3": {k: float(v) for k, v in grp["focality_m3"].attrs.items()},
        "distribution": {k: float(v) for k, v in grp["distribution"].attrs.items()},
    }


def check_same_length(h5f: h5py.File, path: str | Path, names: Iterable[str]) -> None:
    """Require the datasets among ``names`` that the file holds to agree in their first axis."""
    lengths = {name: h5f[name].shape[0] for name in names if name in h5f}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"{path}: the datasets differ in length: {lengths}.")
