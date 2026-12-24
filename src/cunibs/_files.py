"""The HDF5 conventions every cuNIBS file shares.

A file holds one kind of object: a mesh, a coil, a field result or a conductivity-UQ result. Its
root attributes name the kind and that kind's format version, so a loader refuses a file of
another kind or version by name instead of failing on a dataset it does not find. The rest is the
object as nested mappings: a group for a mapping, a dataset for an array, an attribute for a
scalar.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import h5py
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator

MESH = "mesh"
COIL = "coil"
FIELD_RESULT = "field result"
CONDUCTIVITY_UQ_RESULT = "conductivity UQ result"


@contextmanager
def create(path: str | Path, kind: str, version: int) -> Generator[h5py.File]:
    """A new file of ``kind`` at ``path``, replacing any there."""
    with h5py.File(Path(path), "w") as h5f:
        h5f.attrs["kind"] = kind
        h5f.attrs["format_version"] = version
        yield h5f


@contextmanager
def read(path: str | Path, kind: str, version: int) -> Generator[h5py.File]:
    """The file of ``kind`` at ``path``, open for reading.

    A file of another kind or version raises ``ValueError``, and so does damage inside the file,
    for which h5py raises whichever of several exceptions its failing step happens to.
    """
    try:
        with h5py.File(Path(path), "r") as h5f:
            stored = h5f.attrs.get("kind")
            # The published head meshes were written without a kind.
            if stored != kind and not (stored is None and kind == MESH):
                held = "" if stored is None else f" (it holds a {stored})"
                raise ValueError(f"{path}: not a cuNIBS {kind} file{held}.")
            stored_version = h5f.attrs.get("format_version")
            if stored_version != version:
                raise ValueError(
                    f"{path}: {kind} format version {stored_version} is not readable by this "
                    f"version of cuNIBS, which reads version {version}."
                )
            yield h5f
    except (RuntimeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{path}: corrupt {kind} file: {exc}") from exc


def write_tree(grp: h5py.Group, tree: Mapping[str, Any], *, compressed: bool = True) -> None:
    """Store nested mappings as groups, arrays as datasets and scalars as attributes.

    A ``None`` is left out. HDF5 reads a slash in a name as a path, so one is stored as ``%2F``.
    """
    filters = {"compression": "gzip", "shuffle": True} if compressed else {}
    for key, value in tree.items():
        name = key.replace("%", "%25").replace("/", "%2F")
        if isinstance(value, Mapping):
            write_tree(grp.create_group(name), value, compressed=compressed)
        elif np.ndim(value):
            grp.create_dataset(name, data=value, **filters)
        elif value is not None:
            grp.attrs[name] = value


def read_tree(grp: h5py.Group) -> dict[str, Any]:
    """The mappings :func:`write_tree` stored."""
    tree = {
        unquote(name): value.item() if isinstance(value, np.generic) else value
        for name, value in grp.attrs.items()
    }
    for name, item in grp.items():
        tree[unquote(name)] = read_tree(item) if isinstance(item, h5py.Group) else item[...]
    return tree
