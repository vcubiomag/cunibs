from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt

from cunibs import _files

_COILS_ROOT = Path(__file__).resolve().parent / "coils"
_FORMAT_VERSION = 1

# The .ccd header states dIdtmax in A/us, we want A/s.
_CCD_DIDTMAX_TO_A_PER_S = 1e6

# The casing is sampled at least this finely for its contact with the scalp. A face's closest point
# to the scalp lies within 1.1 mm of a sample, so a pose seated on the samples sits too low by at
# most that squared over twice the thickened scalp's radius of curvature: 7 um where that is a
# head's, 0.15 mm on a ridge, where it is the clearance. Every pose is then moved clear exactly.
CASING_SPACING_MM = 1.5
# A targeted search returns the best of many poses, so it favours those seated too low, and loses
# field when they are moved clear. Halving the spacing leaves a quarter of the error.
FINE_CASING_SPACING_MM = 0.75
# A sample within _SIDE_TOL_MM of the highest one in the _SIDE_CELL_MM cells about it is on the side
# of the casing that faces the head. The rest lie behind it on every line a pose is pressed along.
_SIDE_CELL_MM = 1.0
_SIDE_TOL_MM = 2.0


@dataclass(frozen=True, eq=False)
class Coil:
    """Store magnetic dipoles, the coil's casing, and coil metadata.

    Positions use metres and moments A·m², as ``(n, 3)`` arrays of float64. ``didt_max`` records
    the stimulator's rated peak dI/dt in A/s, or ``None`` when the source file gives none; it is
    metadata. ``casing_m`` is the casing surface as ``(T, 3, 3)`` triangles in the coil frame in
    metres, or ``None`` for a coil given by its dipoles alone.

    Two coils compare equal only if they are the same object.
    """

    positions_m: npt.NDArray[np.float64]
    moments: npt.NDArray[np.float64]
    name: str = ""
    didt_max: float | None = None
    metadata: dict[str, str | int | float] = field(default_factory=dict)
    casing_m: npt.NDArray[np.float64] | None = None
    # Outside the constructor, so a coil made by dataclasses.replace does not inherit it.
    _equivalent: npt.NDArray[np.float64] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Copies, read-only: the device arrays cached per coil would not follow an edit.
        positions = np.array(self.positions_m, dtype=np.float64)
        moments = np.array(self.moments, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or moments.shape != positions.shape:
            raise ValueError(
                f"Coil positions and moments must both be (n, 3), got {positions.shape} and "
                f"{moments.shape}."
            )
        if positions.shape[0] == 0:
            raise ValueError("A coil needs at least one dipole.")
        if not (np.isfinite(positions).all() and np.isfinite(moments).all()):
            raise ValueError("Coil positions and moments must be finite.")
        casing = None
        if self.casing_m is not None:
            casing = np.array(self.casing_m, dtype=np.float64, order="C")
            if casing.ndim != 3 or casing.shape[1:] != (3, 3) or not np.isfinite(casing).all():
                raise ValueError(
                    f"Coil casing must be finite (T, 3, 3) triangles, got shape {casing.shape}."
                )
        for name, array in (
            ("positions_m", positions),
            ("moments", moments),
            ("casing_m", casing),
        ):
            if array is not None:
                array.setflags(write=False)
            object.__setattr__(self, name, array)

    @cached_property
    def contact_m(self) -> npt.NDArray[np.float64]:
        """The points a coil is seated by, ``(M, 3)`` in metres: the side of the casing that faces
        the head sampled every :data:`CASING_SPACING_MM`, or the dipoles for a coil without a
        casing."""
        return self._sampled(CASING_SPACING_MM)

    @cached_property
    def fine_contact_m(self) -> npt.NDArray[np.float64]:
        """:attr:`contact_m` sampled every :data:`FINE_CASING_SPACING_MM`, for a targeted search."""
        return self._sampled(FINE_CASING_SPACING_MM)

    def _sampled(self, spacing_mm: float) -> npt.NDArray[np.float64]:
        if self.casing_m is None:
            return self.positions_m
        return _head_side(sample_casing(self.casing_m * 1e3, spacing_mm)) * 1e-3

    @property
    def n_dipoles(self) -> int:
        return int(self.positions_m.shape[0])

    def __repr__(self) -> str:
        return (
            f"Coil(name={self.name!r}, n_dipoles={self.n_dipoles}, didt_max={self.didt_max!r})"
        )

    @classmethod
    def load(cls, source: str | Path) -> Coil:
        """Load a coil from a bundled model's name, a file :meth:`save` wrote, or a SimNIBS ``.ccd``.

        A name is a key of :func:`bundled_coils`, such as ``"MagStim_D70"``. A ``.ccd`` file is
        read directly, with its casing from an ``.stl`` of the same name beside it when there is
        one.
        """
        path = Path(source)
        if not path.is_file():
            bundled = bundled_coils()
            if isinstance(source, str) and source in bundled:
                path = bundled[source]
            else:
                raise FileNotFoundError(
                    f"{source!r} is neither a coil file nor a bundled model; bundled models are "
                    f"{sorted(bundled)}."
                )
        equivalent = None
        if path.suffix.lower() == ".ccd":
            dipoles, header = _read_ccd(path)
            name = str(header.get("coilname", path.stem))
            didt = header.get("dIdtmax")
            didt_max = (
                None
                if didt is None or str(didt).lower() == "none"
                else float(didt) * _CCD_DIDTMAX_TO_A_PER_S
            )
            metadata: dict[str, str | int | float] = dict(header)
            stl = path.with_suffix(".stl")
            casing_m = read_stl(stl) * 1e-3 if stl.is_file() else None
        else:
            with _files.read(path, _files.COIL, _FORMAT_VERSION) as h5f:
                tree = _files.read_tree(h5f)
                dipoles, name, metadata = tree["dipoles"], tree["name"], tree["metadata"]
                didt_max, casing_m = tree.get("didt_max"), tree.get("casing_m")
                equivalent = tree.get("equivalent")
        coil = cls(
            positions_m=np.ascontiguousarray(dipoles[:, 0:3]),
            moments=np.ascontiguousarray(dipoles[:, 3:6]),
            name=name,
            didt_max=didt_max,
            metadata=metadata,
            casing_m=casing_m,
        )
        object.__setattr__(coil, "_equivalent", equivalent)
        return coil

    def save(self, path: str | Path) -> None:
        """Write the coil, with its casing and metadata, to an HDF5 file :meth:`load` reads."""
        tree = {
            "name": self.name,
            "didt_max": self.didt_max,
            "metadata": self.metadata,
            "dipoles": np.hstack([self.positions_m, self.moments]),
            "casing_m": self.casing_m,
            "equivalent": self._equivalent,
        }
        with _files.create(path, _files.COIL, _FORMAT_VERSION) as h5f:
            _files.write_tree(h5f, tree)


def bundled_coils() -> dict[str, Path]:
    """Every bundled coil model, by file stem.

    The stem is the name to pass :meth:`Coil.load`. Load one for its metadata: ``brand``,
    ``stimulator`` and the rest of the header live in :attr:`Coil.metadata`.
    """
    return {p.stem: p for p in sorted(_COILS_ROOT.glob("*.h5"))}


def _read_ccd(ccd_file: Path) -> tuple[npt.NDArray[np.float64], dict[str, str | int]]:
    """Dipoles ``(N, 6)`` and header fields of a SimNIBS ``.ccd`` file.

    Line 2 holds the dipole count in most files and a comment in older ones, which SimNIBS also
    reads, so the count is only checked where the file states one.
    """
    with ccd_file.open(encoding="utf-8") as f:
        meta_line = f.readline().strip().lstrip("#").strip()
        second = f.readline().strip()
        declared = None if second.startswith("#") else int(second)
        rows = [line for line in f if line.strip()]
    if not rows:
        raise ValueError(f"{ccd_file}: holds no dipoles; a coil needs at least one dipole")
    data = np.loadtxt(rows, dtype=np.float64, ndmin=2)
    if data.shape[1] != 6:
        raise ValueError(f"{ccd_file}: expected 6 columns per dipole, found {data.shape[1]}")
    if declared is not None and data.shape[0] != declared:
        raise ValueError(f"{ccd_file}: header says {declared} dipoles, found {data.shape[0]}")

    parts = (p.split("=", 1) for p in meta_line.split(";") if "=" in p)
    metadata: dict[str, str | int] = {k.strip(): v.strip() for k, v in parts}
    metadata["num_elements"] = data.shape[0]
    return data, metadata


def read_stl(stl_file: str | Path) -> npt.NDArray[np.float64]:
    """The triangles ``(T, 3, 3)`` of a binary or ASCII STL file, in the file's units."""
    raw = Path(stl_file).read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:512]:
        rows = [
            line.split()[1:4]
            for line in raw.decode().splitlines()
            if line.strip().startswith("vertex")
        ]
        return np.asarray(rows, dtype=np.float64).reshape(-1, 3, 3)
    count = int.from_bytes(raw[80:84], "little")
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", 9), ("attr", "<u2")])
    return (
        np.frombuffer(raw, dtype=record, count=count, offset=84)["corners"]
        .astype(np.float64)
        .reshape(-1, 3, 3)
    )


def _head_side(points_mm: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The points nearest the head, which a coil's z axis points at."""
    xy = points_mm[:, :2]
    i, j = np.floor((xy - xy.min(axis=0)) / _SIDE_CELL_MM).astype(np.int64).T
    top = np.full((i.max() + 1, j.max() + 1), -np.inf)
    np.maximum.at(top, (i, j), points_mm[:, 2])
    return points_mm[points_mm[:, 2] >= top[i, j] - _SIDE_TOL_MM]


def sample_casing(triangles_mm: npt.ArrayLike, spacing_mm: float) -> npt.NDArray[np.float64]:
    """Points ``(M, 3)`` in mm covering the casing triangles at most ``spacing_mm`` apart.

    Each triangle is sampled on a lattice stepped along its shortest edge and one long edge from
    their shared corner, each at its own count so a long thin triangle is not oversampled across
    its width, and along its third edge separately. Corners and edges are therefore sampled
    exactly. Points shared between triangles appear once, in sorted order, so the result does not
    depend on the triangles' order.
    """
    tri = np.asarray(triangles_mm, dtype=np.float64).reshape(-1, 3, 3)
    # Corners reordered so that AB is the shortest edge: the lattice then steps finely along the
    # long edge AC and coarsely across the triangle's width.
    lengths = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
    first = np.argmin(lengths, axis=1)
    order = (first[:, None] + np.arange(3)[None, :]) % 3
    tri = np.take_along_axis(tri, order[:, :, None], axis=1)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    def count(u: np.ndarray) -> np.ndarray:
        return np.maximum(1, np.ceil(np.linalg.norm(u, axis=1) / spacing_mm)).astype(np.int64)

    n_ab, n_ac, n_bc = count(b - a), count(c - a), count(c - b)
    points = []
    for n1, n2 in np.unique(np.stack([n_ab, n_ac], axis=1), axis=0):
        sel = (n_ab == n1) & (n_ac == n2)
        i, j = np.meshgrid(np.arange(n1 + 1), np.arange(n2 + 1), indexing="ij")
        keep = i * n2 + j * n1 <= n1 * n2
        s_ab, s_ac = i[keep] / n1, j[keep] / n2
        points.append(
            (
                a[sel, None]
                + s_ab[None, :, None] * (b - a)[sel, None]
                + s_ac[None, :, None] * (c - a)[sel, None]
            ).reshape(-1, 3)
        )
    for n in np.unique(n_bc):
        sel = n_bc == n
        t = np.arange(n + 1) / n
        points.append((b[sel, None] + t[None, :, None] * (c - b)[sel, None]).reshape(-1, 3))
    pts = np.round(np.concatenate(points), 6)
    # The copies of a shared edge's points fall on one another to rounding, so their positions to a
    # micrometre, packed in a word, tell them apart.
    cell = np.round((pts - pts.min(axis=0)) * 1e3).astype(np.int64)
    if cell.max(initial=0) >= 1 << 21:
        raise ValueError("a casing must be under 2 m across.")
    key = cell[:, 0] << 42 | cell[:, 1] << 21 | cell[:, 2]
    return pts[np.unique(key, return_index=True)[1]]
