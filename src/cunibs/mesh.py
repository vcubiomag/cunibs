"""The tetrahedral head mesh, its files and its checks."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import numpy.typing as npt

from cunibs import _files
from cunibs._msh import read_msh, write_msh

if TYPE_CHECKING:
    import cupy as cp

SKIN_SURFACE_TAG = 1005

# The flattest a tetrahedron is solved as, measured as in MeshReport. CHARM makes none this flat:
# the least of 480 million, in 100 heads, is 0.0034.
LEAST_FLATNESS = 3e-3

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

_H5_FORMAT_VERSION = 1
# Tags are stored at the narrowest width that holds every known one. Nothing is compressed, because
# loading has to stay faster than parsing the equivalent .msh.
_H5_DTYPES = {
    "nodes_mm": np.dtype("<f8"),
    "tet_nodes": np.dtype("<i4"),
    "tet_tags": np.dtype("u1"),
    "surf_tris": np.dtype("<i4"),
    "surf_tags": np.dtype("<u2"),
}
_EEG_POSITIONS_GROUP = "eeg_positions"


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
    return {p.stem: p.read_text(encoding="utf-8") for p in files}


def _as_dtype(name: str, array: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray:
    """``array`` as ``dtype``, refused where that would change a value."""
    given = np.asarray(array)
    with np.errstate(invalid="ignore"):
        out = given.astype(dtype, copy=False)
    if not (np.can_cast(given.dtype, dtype) or np.array_equal(out, given)):
        raise ValueError(f"{name} holds a value that {np.dtype(dtype)} cannot.")
    return out


def select_surface[A: (np.ndarray, cp.ndarray)](surf_tris: A, surf_tags: A, tag: int) -> A:
    """The triangles tagged ``tag``, a key of :data:`SURFACE_KEY_TO_LABEL`."""
    tris = surf_tris[surf_tags == tag]
    if tris.shape[0] == 0:
        known = ", ".join(map(str, np.unique(surf_tags).tolist())) or "none"
        raise KeyError(f"this mesh carries no surface with tag {tag} (has: {known})")
    return tris


class HeadMesh:
    """A tetrahedral head mesh.

    ``nodes_mm`` ``(N, 3)`` holds the node coordinates in millimetres, ``tet_nodes`` ``(M, 4)``
    the zero-based nodes of each tetrahedron and ``tet_tags`` ``(M,)`` its tissue, a key of
    :data:`VOLUME_KEY_TO_LABEL`. ``surf_tris`` ``(S, 3)`` and ``surf_tags`` ``(S,)`` hold the
    triangles of every tissue surface, tagged as in :data:`SURFACE_KEY_TO_LABEL`.

    The arrays are read-only: float64 coordinates and int32 indices and tags, converted from any
    type whose values those hold. Change a copy and construct a new mesh from it.
    """

    def __init__(
        self,
        nodes_mm: npt.ArrayLike,
        tet_nodes: npt.ArrayLike,
        tet_tags: npt.ArrayLike,
        surf_tris: npt.ArrayLike,
        surf_tags: npt.ArrayLike,
    ) -> None:
        def checked(
            name: str, array: npt.ArrayLike, dtype: npt.DTypeLike, *width: int
        ) -> npt.NDArray:
            out = _as_dtype(name, array, dtype).view()
            if out.ndim != 1 + len(width) or out.shape[1:] != width:
                expected = f"(n, {width[0]})" if width else "(n,)"
                raise ValueError(f"{name} has shape {out.shape}, expected {expected}")
            out.flags.writeable = False
            return out

        self.nodes_mm: npt.NDArray[np.float64] = checked("nodes_mm", nodes_mm, np.float64, 3)
        self.tet_nodes: npt.NDArray[np.int32] = checked("tet_nodes", tet_nodes, np.int32, 4)
        self.tet_tags: npt.NDArray[np.int32] = checked("tet_tags", tet_tags, np.int32)
        self.surf_tris: npt.NDArray[np.int32] = checked("surf_tris", surf_tris, np.int32, 3)
        self.surf_tags: npt.NDArray[np.int32] = checked("surf_tags", surf_tags, np.int32)

        # Nothing on the device checks any of this.
        if self.n_tets == 0:
            raise ValueError("no tetrahedra")
        for what, corners, tags in (
            ("tetrahedra", self.tet_nodes, self.tet_tags),
            ("surface triangles", self.surf_tris, self.surf_tags),
        ):
            if len(corners) != len(tags):
                raise ValueError(f"{len(corners)} {what} but {len(tags)} tags for them")
            # Viewed as unsigned, a negative index is a huge one.
            if corners.size and corners.view(np.dtype(np.uint32)).max() >= self.n_nodes:
                raise ValueError(f"{what} name a node outside the {self.n_nodes} in the mesh")
        known = np.isin(self.tet_tags, list(VOLUME_KEY_TO_LABEL))
        if not known.all():
            tags, counts = np.unique(self.tet_tags[~known], return_counts=True)
            raise ValueError(
                f"{counts.sum()} tetrahedra carry volume tags absent from VOLUME_KEY_TO_LABEL "
                f"({', '.join(f'{t}: {n}' for t, n in zip(tags, counts, strict=True))})"
            )
        finite = np.isfinite(self.nodes_mm)
        if not finite.all():
            raise ValueError(f"{(~finite.all(axis=1)).sum()} nodes have non-finite coordinates")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes_mm)

    @property
    def n_tets(self) -> int:
        return len(self.tet_nodes)

    def surface(self, tag: int) -> npt.NDArray[np.int32]:
        """The triangles of one surface tag, as rows of node indices.

        ``tag`` is a surface tag (1001-1010, 1099), not a volume tag; see
        :data:`SURFACE_KEY_TO_LABEL`. Raises ``KeyError`` when the mesh carries no such surface.
        """
        return select_surface(self.surf_tris, self.surf_tags, tag)

    @cached_property
    def skin_tris(self) -> npt.NDArray[np.int32]:
        """The scalp triangles, or none where the mesh carries no scalp surface: such a mesh
        solves, and only a coil placement has nothing to project onto."""
        return self.surf_tris[self.surf_tags == SKIN_SURFACE_TAG]

    @cached_property
    def tet_barycenters_mm(self) -> npt.NDArray[np.float64]:
        """Per-tetrahedron barycentre in mm."""
        return self.nodes_mm[self.tet_nodes].mean(axis=1)

    @cached_property
    def content_hash(self) -> str:
        """A digest of the arrays that define this mesh, for tying a result to its input.

        Covers coordinates, connectivity and every tag array, each with its shape and dtype, so
        two meshes agree here only if they would produce the same field. :attr:`cunibs.Subject.mesh`
        is a reordering of the loaded mesh, so it hashes differently.
        """
        h = hashlib.blake2b(digest_size=16)
        for name in _H5_DTYPES:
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
        arrays = {name: getattr(self, name) for name in _H5_DTYPES}
        if path.suffix == ".msh":
            if eeg_positions is not None:
                raise ValueError("a .msh file cannot carry EEG positions; save as .h5")
            with path.open("wb") as msh:
                write_msh(msh, **arrays)
        elif path.suffix in (".h5", ".hdf5"):
            stored = {name: _as_dtype(name, a, _H5_DTYPES[name]) for name, a in arrays.items()}
            caps = _eeg_caps(eeg_positions)
            with _files.create(path, _files.MESH, _H5_FORMAT_VERSION) as h5f:
                _files.write_tree(h5f, stored, compressed=False)
                for cap, text in caps.items():
                    h5f[f"{_EEG_POSITIONS_GROUP}/{cap}"] = text
        else:
            raise ValueError(f"{path}: expected a .h5 or .msh suffix")

    @classmethod
    def load(cls, path: str | Path) -> HeadMesh:
        """Load a mesh from binary Gmsh 2.2 or from :meth:`save`'s HDF5, told apart by content."""
        path = Path(path)
        if h5py.is_hdf5(path):
            with _files.read(path, _files.MESH, _H5_FORMAT_VERSION) as f:
                arrays = [f[name][...] for name in _H5_DTYPES]
        else:
            arrays = read_msh(path, SURFACE_KEY_TO_LABEL)
        try:
            return cls(*arrays)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from None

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

    ``errors`` are the conditions that make :meth:`HeadMesh.load` or
    :func:`~cunibs.fem.build_context` refuse the mesh, and ``ok`` says there are none.
    ``warnings`` are things that load and solve but are usually not what was intended.

    ``tag_counts`` is the number of tetrahedra under each volume tag. ``min_flatness`` is the
    worst scale-free element quality, ``12·(3V)^(2/3) / Σ|edge|²``, which is 1 for a regular
    tetrahedron and tends to 0 as one flattens. Element size is graded across tissues, so the
    smallest tetrahedron of a healthy head mesh is smaller than a degenerate one elsewhere and no
    volume separates them, while flatness does by orders of magnitude. Those flatter than
    :data:`LEAST_FLATNESS` draw a warning, since the solver takes them to be that flat.
    """

    path: Path
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    n_nodes: int = 0
    n_tets: int = 0
    n_skin_tris: int = 0
    tag_counts: dict[int, int] = dataclass_field(default_factory=dict)
    bbox_mm: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())
    min_flatness: float = math.nan

    @property
    def ok(self) -> bool:
        return not self.errors


def _volumes_and_flatness(
    mesh: HeadMesh,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Signed volumes and flatness in one pass; the four vertex gathers dominate."""
    p0, e1, e2, e3 = (mesh.nodes_mm.take(column, axis=0) for column in mesh.tet_nodes.T)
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
        mesh = HeadMesh.load(path)
    except (ValueError, OSError) as exc:
        return MeshReport(path, errors=(str(exc),))

    errors: list[str] = []
    warnings: list[str] = []
    vols, flatness = _volumes_and_flatness(mesh)

    def counted(bad: npt.NDArray[np.bool_]) -> str | None:
        n = np.count_nonzero(bad)
        return f"{n} {'tetrahedron has' if n == 1 else 'tetrahedra have'}" if n else None

    if degenerate := counted((vols == 0.0) | ~np.isfinite(vols)):
        errors.append(f"{degenerate} zero or non-finite volume")
    if inverted := counted(vols < 0.0):
        warnings.append(f"{inverted} inverted node order, which the solver accepts")
    if flat := counted((vols != 0.0) & (flatness < LEAST_FLATNESS)):
        warnings.append(f"{flat} a flatness below {LEAST_FLATNESS}, and will be solved at that")

    tags, counts = np.unique(mesh.tet_tags, return_counts=True)
    tag_counts = dict(zip(tags.tolist(), counts.tolist(), strict=True))
    if missing := [t for t in _ESSENTIAL_TAGS if t not in tag_counts]:
        named = ", ".join(f"{t} ({VOLUME_KEY_TO_LABEL[t]})" for t in missing)
        warnings.append(f"no tetrahedra carry volume tags {named}")
    if not any(t in tag_counts for t in _BONE_TAGS):
        warnings.append(
            "no tetrahedra carry a bone tag (4 average, or 7 cortical and 8 cancellous); the "
            "skull is what shapes the field"
        )
    if len(mesh.skin_tris) == 0:
        warnings.append(
            f"no surface triangles carry the scalp tag {SKIN_SURFACE_TAG}; the mesh loads but a "
            "coil placement has nothing to project onto"
        )

    lo, hi = mesh.nodes_mm.min(axis=0), mesh.nodes_mm.max(axis=0)
    if (extent := (hi - lo).max()) < _MIN_PLAUSIBLE_EXTENT_MM:
        warnings.append(
            f"the mesh spans {extent:.3g} in its longest axis; coordinates are "
            "read as millimetres, so a head given in metres would look like this"
        )

    return MeshReport(
        path=path,
        errors=tuple(errors),
        warnings=tuple(warnings),
        n_nodes=mesh.n_nodes,
        n_tets=mesh.n_tets,
        n_skin_tris=len(mesh.skin_tris),
        tag_counts=tag_counts,
        bbox_mm=(tuple(lo.tolist()), tuple(hi.tolist())),
        min_flatness=float(flatness.min()),
    )
