from __future__ import annotations

import hashlib
import mmap
import struct
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn

import cupy as cp
import h5py
import numpy as np
import numpy.typing as npt

from cunibs import _files

_ELEM_TYPE_TRIANGLE = 2
_ELEM_TYPE_TET = 4
_NODE_DTYPE = np.dtype([("id", "<i4"), ("xyz", "<f8", (3,))])
_I4 = np.dtype("<i4")
_ELEMENT_NODES = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 15: 1}

SKIN_SURFACE_TAG = 1005

type TissueLabel = Literal[
    "white_matter",
    "gray_matter",
    "csf",
    "average_bone",
    "scalp",
    "eye_balls",
    "cortical_bone",
    "cancellous_bone",
    "blood",
    "muscle",
]

VOLUME_KEY_TO_LABEL: dict[int, TissueLabel] = {
    1: "white_matter",
    2: "gray_matter",
    3: "csf",
    4: "average_bone",
    5: "scalp",
    6: "eye_balls",
    7: "cortical_bone",
    8: "cancellous_bone",
    9: "blood",
    10: "muscle",
}

SURFACE_KEY_TO_LABEL: dict[int, TissueLabel | Literal["internal_air"]] = {
    1001: "white_matter",
    1002: "gray_matter",
    1003: "csf",
    1004: "average_bone",
    1005: "scalp",
    1006: "eye_balls",
    1007: "cortical_bone",
    1008: "cancellous_bone",
    1009: "blood",
    1010: "muscle",
    1099: "internal_air",
}

_VOLUME_KEYS = np.fromiter(VOLUME_KEY_TO_LABEL, dtype=np.int32)
_SURFACE_KEYS = np.fromiter(SURFACE_KEY_TO_LABEL, dtype=np.int32)


class MeshArrays(NamedTuple):
    """The arrays a .msh file yields, filtered to known surface tags and 0-indexed.

    nodes_mm  : (N, 3) float64  node coordinates in millimetres
    tet_nodes : (M, 4) int32    tetrahedron node indices
    tet_tags  : (M,)   int32    tissue label per tetrahedron
    surf_tris : (S, 3) int32    surface triangle node indices
    surf_tags : (S,)   int32    tissue label per surface triangle
    """

    nodes_mm: npt.NDArray[np.float64]
    tet_nodes: npt.NDArray[np.int32]
    tet_tags: npt.NDArray[np.int32]
    surf_tris: npt.NDArray[np.int32]
    surf_tags: npt.NDArray[np.int32]


class _ElementBlock(NamedTuple):
    nodes: npt.NDArray[np.int32]
    tags: npt.NDArray[np.int32]


class _MshCursor:
    """Byte cursor over a memory-mapped mesh, for Gmsh 2.2's interleaved text and binary."""

    __slots__ = ("mm", "path", "pos")

    def __init__(self, mm: mmap.mmap, path: Path) -> None:
        self.mm = mm
        self.path = path
        self.pos = 0

    def fail(self, problem: str) -> NoReturn:
        raise ValueError(f"{self.path}: {problem}")

    def line(self) -> str:
        end = self.mm.find(b"\n", self.pos)
        if end < 0:
            self.fail("truncated: expected a newline-terminated line")
        text = self.mm[self.pos : end].decode(errors="replace").strip()
        self.pos = end + 1
        return text

    def expect(self, marker: str) -> None:
        if (found := self.line()) != marker:
            self.fail(f"expected {marker}, found {found!r}")

    def count(self, what: str) -> int:
        if not (text := self.line()).isdigit():
            self.fail(f"expected a {what} count, found {text!r}")
        return int(text)

    def unpack(self, fmt: str) -> tuple[int, ...]:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.mm):
            self.fail("truncated: expected another element block header")
        values = struct.unpack_from(fmt, self.mm, self.pos)
        self.pos += size
        return values

    def skip(self, n_bytes: int) -> None:
        if n_bytes < 0 or self.pos + n_bytes > len(self.mm):
            self.fail("truncated: a block extends past the end of the file")
        self.pos += n_bytes

    def block(self, dtype: np.dtype, count: int) -> npt.NDArray:
        start = self.pos
        self.skip(count * dtype.itemsize)
        return np.frombuffer(self.mm, dtype=dtype, count=count, offset=start)


def _read_format(cursor: _MshCursor) -> None:
    cursor.expect("$MeshFormat")
    fields = cursor.line().split()
    if fields[1:] != ["1", "8"]:
        cursor.fail(f"expected a binary Gmsh 2.2 header, found {' '.join(fields)!r}")
    if cursor.unpack("<i")[0] != 1:
        cursor.fail("byte-order marker is not 1; big-endian meshes are not supported")
    cursor.line()
    cursor.expect("$EndMeshFormat")


def _read_nodes(cursor: _MshCursor) -> npt.NDArray[np.float64]:
    cursor.expect("$Nodes")
    num_nodes = cursor.count("node")
    nodes = cursor.block(_NODE_DTYPE, num_nodes)
    cursor.expect("$EndNodes")
    # Elements name a node by its position, so the ids must be those positions. Rising from 1 to
    # N leaves no other values for them.
    ids = nodes["id"]
    if num_nodes and not (ids[0] == 1 and ids[-1] == num_nodes and (ids[1:] > ids[:-1]).all()):
        cursor.fail("node ids must be 1..N in file order")
    return nodes["xyz"]


def _known_surfaces(block: npt.NDArray[np.int32]) -> _ElementBlock:
    """Filter per block so triangles with unknown tags never reach a contiguous buffer."""
    tags = block[:, 1]
    keep = np.isin(tags, _SURFACE_KEYS)
    if keep.all():
        return _ElementBlock(block[:, 3:], np.array(tags))
    return _ElementBlock(block[:, 3:][keep], tags[keep])


def _reject_unknown_volume_tags(tags: npt.NDArray[np.int32], path: Path) -> None:
    """Refuse a mesh whose tetrahedra carry tags this build has no tissue for.

    Dropping them instead would delete a whole tissue while the field computed from what is
    left still looks plausible. Surface tags are filtered rather than rejected: only the skin
    surface is consumed, and meshes routinely carry unrelated surface entities.
    """
    known = np.isin(tags, _VOLUME_KEYS)
    if known.all():
        return
    offenders, counts = np.unique(tags[~known], return_counts=True)
    histogram = ", ".join(f"{int(t)}: {int(c)}" for t, c in zip(offenders, counts, strict=True))
    raise ValueError(
        f"{path}: {int(counts.sum())} tetrahedra carry volume tags absent from "
        f"VOLUME_KEY_TO_LABEL ({histogram})"
    )


def _read_element_blocks(cursor: _MshCursor) -> tuple[list[_ElementBlock], list[_ElementBlock]]:
    """Walk $Elements, keeping tetrahedra and surface triangles and skipping the rest."""
    cursor.expect("$Elements")
    total = cursor.count("element")

    tet_blocks: list[_ElementBlock] = []
    surf_blocks: list[_ElementBlock] = []
    consumed = 0

    while consumed < total:
        elem_type, count, num_tags = cursor.unpack("<3i")
        if num_tags != 2:
            cursor.fail(f"element block declares {num_tags} tags, expected 2")
        if elem_type == _ELEM_TYPE_TRIANGLE:
            surf_blocks.append(_known_surfaces(cursor.block(_I4, count * 6).reshape(count, 6)))
        elif elem_type == _ELEM_TYPE_TET:
            block = cursor.block(_I4, count * 7).reshape(count, 7)
            tet_blocks.append(_ElementBlock(block[:, 3:], block[:, 1]))
        elif (n_elem_nodes := _ELEMENT_NODES.get(elem_type)) is not None:
            cursor.skip(count * (1 + num_tags + n_elem_nodes) * 4)
        else:
            cursor.fail(f"unsupported Gmsh element type {elem_type}")
        consumed += count

    cursor.expect("$EndElements")
    if not any(block.nodes.size for block in tet_blocks):
        cursor.fail("no tetrahedron block")
    return tet_blocks, surf_blocks


def _join_blocks(blocks: list[_ElementBlock], nodes_per_element: int) -> _ElementBlock:
    match blocks:
        case []:
            return _ElementBlock(
                np.empty((0, nodes_per_element), np.int32), np.empty(0, np.int32)
            )
        case [only]:
            return only
        case _:
            return _ElementBlock(
                np.concatenate([b.nodes for b in blocks]),
                np.concatenate([b.tags for b in blocks]),
            )


def _node_id_error(path: Path, what: str) -> ValueError:
    return ValueError(f"{path}: {what} references a node id outside the node table")


def _check_node_ids(index: npt.NDArray[np.int32], n_nodes: int, path: Path, what: str) -> None:
    # Viewed as unsigned, a negative index is a huge one, so one comparison covers both ends.
    if index.size and index.view(np.dtype(np.uint32)).max() >= n_nodes:
        raise _node_id_error(path, what)


def _reindex_nodes(
    nodes_xyz: npt.NDArray[np.float64],
    tet_nodes: npt.NDArray[np.int32],
    surf_tris: npt.NDArray[np.int32],
    path: Path,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Drop nodes that no tetrahedron references, and rebase indices to 0.

    Both index arrays arrive already shifted to 0-based. When every node is referenced
    that shift is the whole answer, the id-to-index map is the identity, so the
    gather is skipped entirely.
    """
    num_nodes = nodes_xyz.shape[0]
    used = np.zeros(num_nodes, dtype=bool)
    # A negative index, meaning a node id of 0 or less in the file, is a huge one viewed as
    # unsigned, so numpy's own bounds check covers both ends in one pass.
    try:
        used[tet_nodes.view(np.dtype(np.uint32))] = True
    except IndexError:
        raise _node_id_error(path, "a tetrahedron") from None

    if used.all():
        _check_node_ids(surf_tris, num_nodes, path, "a surface triangle")
        return np.array(nodes_xyz), tet_nodes, surf_tris

    unique_ids = np.flatnonzero(used)
    node_index = np.full(num_nodes, -1, dtype=np.int32)
    node_index[unique_ids] = np.arange(unique_ids.size, dtype=np.int32)
    try:
        surf_tris = node_index[surf_tris.view(np.dtype(np.uint32))]
    except IndexError:
        raise _node_id_error(path, "a surface triangle") from None
    if (orphaned := surf_tris < 0).any():
        raise ValueError(
            f"{path}: {int(orphaned.any(axis=1).sum())} surface triangles reference nodes "
            "that no tetrahedron uses"
        )
    return nodes_xyz[unique_ids], node_index[tet_nodes], surf_tris


def _reject_nonfinite_nodes(nodes_mm: npt.NDArray[np.float64], path: Path) -> None:
    """Reject referenced coordinates that cannot define finite element geometry."""
    if not np.isfinite(nodes_mm).all():
        n_bad = int((~np.isfinite(nodes_mm).all(axis=1)).sum())
        subject = "referenced node has" if n_bad == 1 else "referenced nodes have"
        raise ValueError(f"{path}: {n_bad} {subject} non-finite coordinates")


def parse_msh_binary(mesh_file: Path) -> MeshArrays:
    """Parse a binary Gmsh 2.2 .msh file.

    The file is mapped rather than read, so node and element blocks are consumed as views
    and only the returned arrays are materialized. Every field of the result owns its
    data: nothing may alias the mapping, which is released when this frame returns.
    """
    with mesh_file.open("rb") as f:
        cursor = _MshCursor(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), mesh_file)
        _read_format(cursor)
        nodes_xyz = _read_nodes(cursor)
        tet_blocks, surf_blocks = _read_element_blocks(cursor)

        tet = _join_blocks(tet_blocks, _ELEMENT_NODES[_ELEM_TYPE_TET])
        # The tag check reads the contiguous copy, which is faster to scan than the stride-28 view
        # over the mapping it comes from.
        tet_tags = np.array(tet.tags)
        _reject_unknown_volume_tags(tet_tags, mesh_file)

        surface = _join_blocks(surf_blocks, _ELEMENT_NODES[_ELEM_TYPE_TRIANGLE])
        nodes_mm, tet_nodes, surf_tris = _reindex_nodes(
            nodes_xyz, tet.nodes - 1, surface.nodes - 1, mesh_file
        )
        _reject_nonfinite_nodes(nodes_mm, mesh_file)
        return MeshArrays(nodes_mm, tet_nodes, tet_tags, surf_tris, surface.tags)


def _pack_msh(
    nodes_mm: npt.ArrayLike,
    tets_1based: npt.ArrayLike,
    tet_tags: npt.ArrayLike,
    tris_1based: npt.ArrayLike,
    tri_tags: npt.ArrayLike,
) -> bytes:
    """Serialize a binary Gmsh 2.2 mesh in the dialect :func:`parse_msh_binary` reads.

    Element ids are assigned triangles first, then tetrahedra.
    """
    nodes = np.ascontiguousarray(nodes_mm, dtype=np.float64).reshape(-1, 3)
    tets = np.ascontiguousarray(tets_1based, dtype=np.int32).reshape(-1, 4)
    tris = np.ascontiguousarray(tris_1based, dtype=np.int32).reshape(-1, 3)
    tet_tags = np.ascontiguousarray(tet_tags, dtype=np.int32).reshape(-1)
    tri_tags = np.ascontiguousarray(tri_tags, dtype=np.int32).reshape(-1)
    if tet_tags.shape[0] != tets.shape[0] or tri_tags.shape[0] != tris.shape[0]:
        raise ValueError("Tag counts must match element counts.")

    n_nodes, n_tri, n_tet = nodes.shape[0], tris.shape[0], tets.shape[0]

    node_rec = np.empty(n_nodes, dtype=_NODE_DTYPE)
    node_rec["id"] = np.arange(1, n_nodes + 1, dtype=np.int32)
    node_rec["xyz"] = nodes

    tri_blk = np.empty((n_tri, 6), dtype="<i4")
    tri_blk[:, 0] = np.arange(1, n_tri + 1)
    tri_blk[:, 1] = tri_tags
    tri_blk[:, 2] = tri_tags
    tri_blk[:, 3:] = tris

    tet_blk = np.empty((n_tet, 7), dtype="<i4")
    tet_blk[:, 0] = np.arange(n_tri + 1, n_tri + n_tet + 1)
    tet_blk[:, 1] = tet_tags
    tet_blk[:, 2] = tet_tags
    tet_blk[:, 3:] = tets

    return b"".join(
        [
            b"$MeshFormat\n2.2 1 8\n",
            struct.pack("<i", 1),
            b"\n$EndMeshFormat\n",
            b"$Nodes\n%d\n" % n_nodes,
            node_rec.tobytes(),
            b"$EndNodes\n",
            b"$Elements\n%d\n" % (n_tri + n_tet),
            struct.pack("<3i", 2, n_tri, 2),
            tri_blk.tobytes(),
            struct.pack("<3i", 4, n_tet, 2),
            tet_blk.tobytes(),
            b"$EndElements\n",
        ]
    )


_H5_FORMAT_VERSION = 1
# Tags are stored at the narrowest width that holds every known key and widened on load. Nothing
# is compressed, because loading has to stay faster than parsing the equivalent .msh.
_H5_DTYPES = {
    "nodes_mm": np.dtype("<f8"),
    "tet_nodes": np.dtype("<i4"),
    "tet_tags": np.dtype("u1"),
    "surf_tris": np.dtype("<i4"),
    "surf_tags": np.dtype("<u2"),
}
_EEG_POSITIONS_GROUP = "eeg_positions"


def _write_h5(arrays: MeshArrays, path: Path, caps: dict[str, str]) -> None:
    with _files.create(path, _files.MESH, _H5_FORMAT_VERSION) as f:
        for name, dtype in _H5_DTYPES.items():
            data = getattr(arrays, name)
            if (
                data.size
                and dtype.kind == "u"
                and not 0 <= data.min() <= data.max() < 256**dtype.itemsize
            ):
                raise ValueError(f"{name} holds values outside the file's {dtype} range.")
            f.create_dataset(name, data=data.astype(dtype, copy=False))
        if caps:
            group = f.create_group(_EEG_POSITIONS_GROUP)
            for cap, text in caps.items():
                group[cap] = text


def _as_dtype(array: Any, dtype: type[np.generic], name: str) -> Any:
    """A host or device array as the dtype the device kernels read it in."""
    if not isinstance(array, cp.ndarray):
        array = np.asarray(array)
    if array.dtype == dtype:
        return array
    if array.dtype.kind not in ("fiu" if dtype is np.float64 else "iu"):
        raise ValueError(f"{name} has dtype {array.dtype}, expected {np.dtype(dtype)}.")
    if (
        dtype is np.int32
        and array.size
        and not (
            int(array.min()) >= np.iinfo(np.int32).min
            and int(array.max()) <= np.iinfo(np.int32).max
        )
    ):
        raise ValueError(f"{name} holds a value outside the int32 range.")
    return array.astype(dtype)


def _shape_problem(arrays: MeshArrays) -> str | None:
    """What is wrong with the arrays' shapes, or ``None``. Nothing on the device checks them."""
    for name, width in (("nodes_mm", 3), ("tet_nodes", 4), ("surf_tris", 3)):
        shape = getattr(arrays, name).shape
        if len(shape) != 2 or shape[1] != width:
            return f"{name} has shape {shape}, expected (n, {width})"
    if arrays.tet_tags.shape != arrays.tet_nodes.shape[:1]:
        return "tet_tags and tet_nodes differ in length"
    if arrays.surf_tags.shape != arrays.surf_tris.shape[:1]:
        return "surf_tags and surf_tris differ in length"
    return None


def parse_h5(mesh_file: Path) -> MeshArrays:
    """Read a mesh written by :meth:`HeadMesh.save`, applying the checks the .msh parser makes."""
    with _files.read(mesh_file, _files.MESH, _H5_FORMAT_VERSION) as f:
        missing = [name for name in _H5_DTYPES if name not in f]
        if missing:
            raise ValueError(f"{mesh_file}: no {', '.join(missing)} dataset")
        arrays = MeshArrays(
            f["nodes_mm"][...].astype(np.float64, copy=False),
            f["tet_nodes"][...].astype(np.int32, copy=False),
            f["tet_tags"][...].astype(np.int32),
            f["surf_tris"][...].astype(np.int32, copy=False),
            f["surf_tags"][...].astype(np.int32),
        )

    if (problem := _shape_problem(arrays)) is not None:
        raise ValueError(f"{mesh_file}: {problem}")
    if arrays.tet_nodes.shape[0] == 0:
        raise ValueError(f"{mesh_file}: no tetrahedra")
    _reject_unknown_volume_tags(arrays.tet_tags, mesh_file)
    n_nodes = arrays.nodes_mm.shape[0]
    _check_node_ids(arrays.tet_nodes, n_nodes, mesh_file, "a tetrahedron")
    _check_node_ids(arrays.surf_tris, n_nodes, mesh_file, "a surface triangle")
    _reject_nonfinite_nodes(arrays.nodes_mm, mesh_file)
    return arrays


def parse_mesh(mesh_file: Path) -> MeshArrays:
    """Parse a mesh in either format :meth:`HeadMesh.save` writes, told apart by content."""
    return parse_h5(mesh_file) if h5py.is_hdf5(mesh_file) else parse_msh_binary(mesh_file)


def stored_caps(mesh_file: Path) -> dict[str, str]:
    """Cap name -> CSV text of the EEG caps an HDF5 mesh carries."""
    with _files.read(mesh_file, _files.MESH, _H5_FORMAT_VERSION) as f:
        return {cap: text[()].decode() for cap, text in f.get(_EEG_POSITIONS_GROUP, {}).items()}


def _eeg_caps(source: str | Path | None) -> dict[str, str]:
    """Cap name -> CSV text, from a CHARM ``eeg_positions`` directory or one cap CSV in it."""
    if source is None:
        return {}
    source = Path(source)
    files = sorted(source.glob("*.csv")) if source.is_dir() else [source]
    if not files:
        raise ValueError(f"{source}: no EEG cap CSV files")
    return {p.stem: p.read_text() for p in files}


class HeadMesh:
    """Store a tetrahedral head mesh.

    Node coordinates use millimetres. Element indices are zero-based. The arrays are held as
    float64 coordinates and int32 indices and tags, converted if given in another width.

    Each array may be given on the device instead of on the host, in which case it is copied down
    the first time something reads it and not before. :func:`~cunibs.fem.solve.build_context`
    builds the reordered mesh that way: a forward run reads neither the connectivity nor the tags
    on the host, so nothing pays for a copy back.

    Every tissue boundary the file carries is held as the parser produced it, one triangle array
    and one tag array. :meth:`surface` and :attr:`skin_tris` split out a tag on demand, so a
    forward run pays for none of the surfaces it does not touch.

    Derived surface geometry is not here. The smoothed skin normals a placement projects against
    are built on the device with the rest of the solver context; see
    :func:`~cunibs.fem.solve.skin_triangle_normals` and ``SolverContext.skin_tri_normals``.

    ``validate`` checks the arrays' shapes and that every element names a node of the mesh, since
    nothing on the device bounds-checks them. :meth:`load` has already done so.
    """

    def __init__(
        self,
        nodes_mm: npt.NDArray[np.float64],
        tet_nodes: npt.NDArray[np.int32],
        tet_tags: npt.NDArray[np.int32],
        surf_tris: npt.NDArray[np.int32],
        surf_tags: npt.NDArray[np.int32],
        *,
        validate: bool = True,
    ) -> None:
        if validate:
            nodes_mm = _as_dtype(nodes_mm, np.float64, "nodes_mm")
            tet_nodes = _as_dtype(tet_nodes, np.int32, "tet_nodes")
            tet_tags = _as_dtype(tet_tags, np.int32, "tet_tags")
            surf_tris = _as_dtype(surf_tris, np.int32, "surf_tris")
            surf_tags = _as_dtype(surf_tags, np.int32, "surf_tags")
            problem = _shape_problem(
                MeshArrays(nodes_mm, tet_nodes, tet_tags, surf_tris, surf_tags)
            )
            if problem is not None:
                raise ValueError(problem)
            for what, ids in (("tetrahedron", tet_nodes), ("surface triangle", surf_tris)):
                if ids.size and not (
                    int(ids.min()) >= 0 and int(ids.max()) < nodes_mm.shape[0]
                ):
                    raise ValueError(
                        f"A {what} names a node outside the {nodes_mm.shape[0]} in the mesh."
                    )
        self._nodes_mm = nodes_mm
        self._tet_nodes = tet_nodes
        self._tet_tags = tet_tags
        self._surf_tris = surf_tris
        self._surf_tags = surf_tags
        self._surfaces: dict[int, npt.NDArray[np.int32]] = {}

    # Two threads racing on a cached_property below can both compute it. All are pure functions of
    # the arrays handed to __init__, so the loser's result is identical and the dict store that
    # publishes it is atomic. A lock would make HeadMesh unpicklable.
    @cached_property
    def nodes_mm(self) -> npt.NDArray[np.float64]:
        return cp.asnumpy(self._nodes_mm)

    @cached_property
    def tet_nodes(self) -> npt.NDArray[np.int32]:
        return cp.asnumpy(self._tet_nodes)

    @cached_property
    def tet_tags(self) -> npt.NDArray[np.int32]:
        return cp.asnumpy(self._tet_tags)

    @property
    def skin_tris(self) -> npt.NDArray[np.int32]:
        """The scalp triangles, on the host, or empty where the mesh carries no scalp surface.

        Empty rather than an error, unlike :meth:`surface`: a mesh without a scalp loads and
        solves, and it is only a coil placement that has nothing to project onto.
        """
        return self._tagged(SKIN_SURFACE_TAG)

    @property
    def n_nodes(self) -> int:
        # Off the source array, so asking a device-backed mesh its size does not fetch it.
        return self._nodes_mm.shape[0]

    @property
    def n_tets(self) -> int:
        return self._tet_nodes.shape[0]

    @cached_property
    def surf_tags(self) -> npt.NDArray[np.int32]:
        """Surface tag per triangle in :attr:`surf_tris`, on the host."""
        return cp.asnumpy(self._surf_tags)

    @cached_property
    def surf_tris(self) -> npt.NDArray[np.int32]:
        """Every surface triangle, of every tag, on the host."""
        return cp.asnumpy(self._surf_tris)

    @property
    def surface_tags(self) -> tuple[int, ...]:
        """Surface tags this mesh carries, in ascending order."""
        return tuple(int(t) for t in np.unique(self.surf_tags))

    def surface(self, tag: int, *, host: bool = True) -> Any:
        """The triangles of one surface tag, on the host.

        ``tag`` is a surface tag (1001-1010, 1099), not a volume tag; see
        :data:`SURFACE_KEY_TO_LABEL`. Raises when the mesh carries no such surface.

        ``host=False`` returns them wherever the mesh holds its surfaces instead, so a
        device-backed mesh, such as ``Subject.mesh``, splits them out on the device without
        copying every surface to the host. That form is not cached.
        """
        tris = self._tagged(tag) if host else self._surf_tris[self._surf_tags == tag]
        if tris.shape[0] == 0:
            known = ", ".join(str(t) for t in self.surface_tags) or "none"
            raise KeyError(f"this mesh carries no surface with tag {tag} (has: {known})")
        return tris

    def _tagged(self, tag: int) -> npt.NDArray[np.int32]:
        """Triangles of one tag, split out of :attr:`surf_tris` on first request and cached."""
        cached = self._surfaces.get(tag)
        if cached is None:
            cached = self.surf_tris[self.surf_tags == tag]
            self._surfaces[tag] = cached
        return cached

    @cached_property
    def tet_barycenters_mm(self) -> npt.NDArray[np.float64]:
        """Per-tetrahedron barycentre in mm."""
        return self.nodes_mm[self.tet_nodes].mean(axis=1)

    @cached_property
    def content_hash(self) -> str:
        """A digest of the arrays that define this mesh, for tying a result to its input.

        Covers coordinates, connectivity and every tag array, each with its shape and dtype, so
        two meshes agree here only if they would produce the same field.

        The mesh :func:`~cunibs.fem.solve.build_context` returns is a Morton reordering of the
        loaded one and so hashes differently; the identity worth recording is the loaded mesh's.
        """
        h = hashlib.blake2b(digest_size=16)
        for name in ("nodes_mm", "tet_nodes", "tet_tags", "surf_tris", "surf_tags"):
            a = np.ascontiguousarray(getattr(self, name))
            h.update(f"{name}{a.shape}{a.dtype.str}".encode())
            h.update(a)
        return h.hexdigest()

    def save(self, path: str | Path, *, eeg_positions: str | Path | None = None) -> None:
        """Write this mesh to ``path``, as HDF5 for ``.h5`` or binary Gmsh 2.2 for ``.msh``.

        Either file loads back through :meth:`load` to the same :attr:`content_hash`. The
        HDF5 file is smaller and faster to load.

        ``eeg_positions`` is a CHARM ``eeg_positions`` directory, or one cap CSV from it. Each cap
        is stored verbatim in the HDF5 file, so :func:`~cunibs.head.read_cap` reads electrode
        positions from the mesh file itself. A .msh file has nowhere to put them.
        """
        path = Path(path)
        if path.suffix == ".msh":
            if eeg_positions is not None:
                raise ValueError("a .msh file cannot carry EEG positions; save as .h5")
            path.write_bytes(
                _pack_msh(
                    self.nodes_mm,
                    self.tet_nodes + 1,
                    self.tet_tags,
                    self.surf_tris + 1,
                    self.surf_tags,
                )
            )
        elif path.suffix in (".h5", ".hdf5"):
            arrays = MeshArrays(
                self.nodes_mm, self.tet_nodes, self.tet_tags, self.surf_tris, self.surf_tags
            )
            _write_h5(arrays, path, _eeg_caps(eeg_positions))
        else:
            raise ValueError(f"{path}: expected a .h5 or .msh suffix")

    @classmethod
    def load(cls, path: str | Path) -> HeadMesh:
        """Load a tetrahedral head mesh from binary Gmsh 2.2 or from :meth:`save`'s HDF5."""
        return cls(*parse_mesh(Path(path)), validate=False)

    def __repr__(self) -> str:
        return f"HeadMesh(n_nodes={self.n_nodes}, n_tets={self.n_tets})"


# Tissues a head model has to have for a TMS field to mean anything. Deliberately not the whole
# table: CHARM emits no tag 4 (it splits bone into 7 and 8), and a cropped patch legitimately has
# no eyes or muscle, so requiring every tag would warn on every real mesh.
_ESSENTIAL_TAGS = (1, 2, 3, 5)
# Bone is required as a group rather than by tag: 4 is the legacy single-compartment tag and 7/8
# are what CHARM writes.
_BONE_TAGS = (4, 7, 8)

# A head in millimetres spans a few hundred; one in metres spans a fraction of one. Anything inside
# this is not a head at either scale, and the likeliest explanation is the unit.
_MIN_PLAUSIBLE_EXTENT_MM = 20.0


@dataclass(frozen=True)
class MeshReport:
    """What :func:`validate_mesh` found, without a GPU and without raising.

    ``ok`` is false when ``errors`` is non-empty; those are the conditions that would make
    :meth:`HeadMesh.load` or :func:`~cunibs.fem.build_context` refuse the mesh. ``warnings`` are things
    that load and solve but are usually not what was intended.

    ``missing_tags`` names only the tissues a head model has to have, not every tag in the table.

    ``min_flatness`` is a scale-free element quality, ``12·(3V)^(2/3) / Σ|edge|²``, which is 1 for
    a regular tetrahedron and tends to 0 as one flattens. Quality is reported this way rather than
    as a volume because element size is graded across tissues: the smallest tetrahedron on a
    healthy head mesh is smaller than a degenerate one elsewhere, so no volume threshold separates
    them, while flatness does by orders of magnitude.
    """

    path: Path
    ok: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    n_nodes: int = 0
    n_tets: int = 0
    n_skin_tris: int = 0
    tag_counts: dict[int, int] = dataclass_field(default_factory=dict)
    missing_tags: tuple[int, ...] = ()
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    n_nonpositive_volume: int = 0
    min_abs_volume_mm3: float | None = None
    min_flatness: float | None = None


def _volumes_and_flatness(
    nodes_mm: npt.NDArray[np.float64], tet_nodes: npt.NDArray[np.int32]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Signed volumes and flatness in one pass; the four vertex gathers dominate."""
    p0, e1, e2, e3 = (nodes_mm.take(column, axis=0) for column in tet_nodes.T)
    e1 -= p0
    e2 -= p0
    e3 -= p0

    def sq(d: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.einsum("ij,ij->i", d, d)

    # Coordinates near float64's range overflow here, and the caller reports the non-finite result.
    with np.errstate(all="ignore"):
        vols = np.einsum("ij,ij->i", np.cross(e1, e2), e3) / 6.0
        # Over the six edges, sum |pi - pj|^2 = 4 sum |ei|^2 - |sum ei|^2 with e0 = 0, which avoids
        # materialising the three edges that do not touch p0.
        edges_sq = 4.0 * (sq(e1) + sq(e2) + sq(e3)) - sq(e1 + e2 + e3)
        flatness = 12.0 * np.cbrt(3.0 * np.abs(vols)) ** 2 / edges_sq
    return vols, np.where(np.isfinite(flatness), flatness, 0.0)


def validate_mesh(mesh_file: str | Path) -> MeshReport:
    """Check a mesh on the host, without building a solver context.

    Screens for everything a mesh can be rejected for, including the zero-volume tetrahedra that
    :func:`~cunibs.fem.build_context` otherwise only catches after a CUDA context, a full upload
    and a Morton reorder. An inverted tetrahedron is only a warning, because the solver works from
    the magnitude of its volume and the field does not depend on its node order. A mesh in several
    pieces passes here and fails at its first solve.

    Problems are collected rather than raised, so a cohort driver gets a reason per mesh instead of
    an exception on the first bad one. ``build_context`` remains the authority on the volume test:
    host float64 and the device kernel can disagree in the last bit on an element that is
    degenerate either way.
    """
    path = Path(mesh_file)
    try:
        arrays = parse_mesh(path)
    except (ValueError, OSError) as exc:
        return MeshReport(path=path, ok=False, errors=(str(exc),))

    errors: list[str] = []
    warnings: list[str] = []
    nodes_mm, tet_nodes = arrays.nodes_mm, arrays.tet_nodes
    vols, flatness = _volumes_and_flatness(nodes_mm, tet_nodes)

    n_bad = int(np.count_nonzero((vols == 0.0) | ~np.isfinite(vols)))
    if n_bad:
        subject = "tetrahedron has" if n_bad == 1 else "tetrahedra have"
        errors.append(f"{n_bad} {subject} zero or non-finite volume")
    n_inverted = int(np.count_nonzero(vols < 0.0))
    if n_inverted:
        subject = "tetrahedron has" if n_inverted == 1 else "tetrahedra have"
        warnings.append(f"{n_inverted} {subject} inverted node order, which the solver accepts")

    tags, counts = np.unique(arrays.tet_tags, return_counts=True)
    tag_counts = {int(t): int(c) for t, c in zip(tags, counts, strict=True)}
    missing = tuple(t for t in _ESSENTIAL_TAGS if t not in tag_counts)
    if missing:
        named = ", ".join(f"{t} ({VOLUME_KEY_TO_LABEL[t]})" for t in missing)
        warnings.append(f"no tetrahedra carry volume tags {named}")
    if not any(t in tag_counts for t in _BONE_TAGS):
        warnings.append(
            "no tetrahedra carry a bone tag (4 average, or 7 cortical and 8 cancellous); the "
            "skull is what shapes the field"
        )

    n_skin_tris = int(np.count_nonzero(arrays.surf_tags == SKIN_SURFACE_TAG))
    if n_skin_tris == 0:
        warnings.append(
            f"no surface triangles carry the scalp tag {SKIN_SURFACE_TAG}; the mesh loads but a "
            "coil placement has nothing to project onto"
        )

    lo, hi = nodes_mm.min(axis=0), nodes_mm.max(axis=0)
    if (extent := float((hi - lo).max())) < _MIN_PLAUSIBLE_EXTENT_MM:
        warnings.append(
            f"the mesh spans {extent:.3g} in its longest axis; coordinates are "
            "read as millimetres, so a head given in metres would look like this"
        )

    return MeshReport(
        path=path,
        ok=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        n_nodes=nodes_mm.shape[0],
        n_tets=tet_nodes.shape[0],
        n_skin_tris=n_skin_tris,
        tag_counts=tag_counts,
        missing_tags=missing,
        bbox_mm=(tuple(lo.tolist()), tuple(hi.tolist())),
        n_nonpositive_volume=n_bad + n_inverted,
        min_abs_volume_mm3=float(np.abs(vols).min()),
        min_flatness=float(flatness.min()),
    )
