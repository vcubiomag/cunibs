"""Binary Gmsh 2.2, the format CHARM and SimNIBS write head meshes in."""

from __future__ import annotations

import mmap
import struct
from typing import TYPE_CHECKING, NoReturn

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path
    from typing import BinaryIO

_TRIANGLE, _TET = 2, 4
# Nodes per element of the types to skip: lines, quadrangles, hexahedra and points.
_SKIPPED = {1: 2, 3: 4, 5: 8, 15: 1}
_NODE = np.dtype([("id", "<i4"), ("xyz", "<f8", (3,))])
_INDEX = np.dtype("<i4")


class _Cursor:
    """A position in a memory-mapped mesh, whose text and binary sections alternate."""

    def __init__(self, path: Path, mapping: mmap.mmap) -> None:
        self.path = path
        self.mapping = mapping
        self.pos = 0

    def fail(self, problem: str) -> NoReturn:
        raise ValueError(f"{self.path}: {problem}")

    def line(self) -> str:
        end = self.mapping.find(b"\n", self.pos)
        if end < 0:
            self.fail("truncated: expected a newline-terminated line")
        text = self.mapping[self.pos : end].decode(errors="replace").strip()
        self.pos = end + 1
        return text

    def expect(self, marker: str) -> None:
        if (found := self.line()) != marker:
            self.fail(f"expected {marker}, found {found!r}")

    def count(self, what: str) -> int:
        if not (text := self.line()).isdigit():
            self.fail(f"expected a {what} count, found {text!r}")
        return int(text)

    def skip(self, n_bytes: int) -> int:
        """Step over ``n_bytes``, returning where they start."""
        start = self.pos
        if n_bytes < 0 or start + n_bytes > len(self.mapping):
            self.fail("truncated: a block extends past the end of the file")
        self.pos += n_bytes
        return start

    def block(self, dtype: np.dtype, count: int) -> npt.NDArray:
        """A view of the next ``count`` records."""
        start = self.skip(count * dtype.itemsize)
        return np.frombuffer(self.mapping, dtype=dtype, count=count, offset=start)


def _read_nodes(cursor: _Cursor) -> npt.NDArray[np.float64]:
    cursor.expect("$MeshFormat")
    header = cursor.line()
    if header.split()[1:] != ["1", "8"]:
        cursor.fail(f"expected a binary Gmsh 2.2 header, found {header!r}")
    if cursor.block(_INDEX, 1)[0] != 1:
        cursor.fail("byte-order marker is not 1; big-endian meshes are not supported")
    cursor.line()
    cursor.expect("$EndMeshFormat")

    cursor.expect("$Nodes")
    nodes = cursor.block(_NODE, cursor.count("node"))
    cursor.expect("$EndNodes")
    # Elements name a node by its position, so the ids must be those positions. Rising from 1 to
    # N leaves no other values for them.
    ids = nodes["id"]
    if ids.size and not (ids[0] == 1 and ids[-1] == ids.size and (ids[1:] > ids[:-1]).all()):
        cursor.fail("node ids must be 1..N in file order")
    return nodes["xyz"]


def _read_elements(cursor: _Cursor) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """The records of every triangle and every tetrahedron: an id, two tags and the node ids."""
    cursor.expect("$Elements")
    remaining = cursor.count("element")
    blocks: dict[int, list[npt.NDArray[np.int32]]] = {_TRIANGLE: [], _TET: []}
    while remaining > 0:
        elem_type, count, n_tags = cursor.block(_INDEX, 3).tolist()
        if n_tags != 2:
            cursor.fail(f"element block declares {n_tags} tags, expected 2")
        if elem_type in blocks:
            width = 3 + (3 if elem_type == _TRIANGLE else 4)
            blocks[elem_type].append(cursor.block(_INDEX, count * width).reshape(-1, width))
        elif elem_type in _SKIPPED:
            cursor.skip(count * (3 + _SKIPPED[elem_type]) * _INDEX.itemsize)
        else:
            cursor.fail(f"unsupported Gmsh element type {elem_type}")
        remaining -= count
    cursor.expect("$EndElements")

    def joined(parts: list[npt.NDArray[np.int32]], width: int) -> npt.NDArray[np.int32]:
        # A mesh usually has one block of a type, which then stays a view.
        return (
            parts[0]
            if len(parts) == 1
            else np.concatenate([np.empty((0, width), _INDEX), *parts])
        )

    return joined(blocks[_TRIANGLE], 6), joined(blocks[_TET], 7)


def read_msh(path: Path, surface_tags: Collection[int]) -> tuple[npt.NDArray, ...]:
    """The nodes, the tetrahedra and their tags, and the surface triangles tagged with one of
    ``surface_tags`` and theirs, in :class:`~cunibs.HeadMesh`'s order.

    Nodes no tetrahedron uses are dropped. The file is mapped rather than read, and nothing
    returned refers to the mapping.
    """
    with path.open("rb") as f:
        cursor = _Cursor(path, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        nodes_mm = _read_nodes(cursor)
        tris, tets = _read_elements(cursor)
    if len(tets) == 0:
        cursor.fail("no tetrahedra")
    # Meshes routinely carry surfaces of no tissue.
    known = np.isin(tris[:, 1], list(surface_tags))
    if not known.all():
        tris = tris[known]
    tet_nodes, surf_tris = tets[:, 3:] - 1, tris[:, 3:] - 1
    tet_tags, surf_tags = np.array(tets[:, 1]), np.array(tris[:, 1])

    used = np.zeros(len(nodes_mm), dtype=bool)
    # Viewed as unsigned, an id of zero or less is a huge one, so NumPy's bounds check covers both
    # ends.
    unsigned = np.dtype(np.uint32)
    try:
        used[tet_nodes.view(unsigned)] = True
        if used.all():
            return np.array(nodes_mm), tet_nodes, tet_tags, surf_tris, surf_tags
        orphans = ~used[surf_tris.view(unsigned)]
    except IndexError:
        cursor.fail("an element names a node outside the node table")
    if orphans.any():
        cursor.fail(
            f"{orphans.any(axis=1).sum()} surface triangles stand on nodes no tetrahedron uses"
        )
    position = np.cumsum(used, dtype=np.int32) - 1
    return nodes_mm[used], position[tet_nodes], tet_tags, position[surf_tris], surf_tags


def write_msh(
    file: BinaryIO,
    nodes_mm: npt.NDArray[np.float64],
    tet_nodes: npt.NDArray[np.int32],
    tet_tags: npt.NDArray[np.int32],
    surf_tris: npt.NDArray[np.int32],
    surf_tags: npt.NDArray[np.int32],
) -> None:
    """Write a mesh the way :func:`read_msh` reads it, triangles before tetrahedra."""
    nodes = np.empty(len(nodes_mm), dtype=_NODE)
    nodes["id"] = np.arange(1, len(nodes_mm) + 1)
    nodes["xyz"] = nodes_mm
    file.write(b"$MeshFormat\n2.2 1 8\n" + struct.pack("<i", 1) + b"\n$EndMeshFormat\n")
    file.write(b"$Nodes\n%d\n" % len(nodes))
    file.write(nodes.data)
    file.write(b"$EndNodes\n$Elements\n%d\n" % (len(surf_tris) + len(tet_nodes)))
    first_id = 1
    for elem_type, corners, tags in (
        (_TRIANGLE, surf_tris, surf_tags),
        (_TET, tet_nodes, tet_tags),
    ):
        records = np.empty((len(corners), 3 + corners.shape[1]), dtype=_INDEX)
        records[:, 0] = np.arange(first_id, first_id + len(corners))
        records[:, 1] = records[:, 2] = tags
        records[:, 3:] = corners + 1
        file.write(struct.pack("<3i", elem_type, len(corners), 2))
        file.write(records.data)
        first_id += len(corners)
    file.write(b"$EndElements\n")
