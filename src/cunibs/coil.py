from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from cunibs._common import plain

_COILS_ROOT = Path(__file__).resolve().parent / "coils"

# The .ccd header states dIdtmax in A/us, we want A/s.
_CCD_DIDTMAX_TO_A_PER_S = 1e6

# The casing is sampled at least this finely for its contact with the scalp. Corners and edges are
# sampled exactly, and a face's closest point to a convex scalp lies within half this of a sample,
# which moves the measured distance by about its square over twice the scalp's radius of curvature.
CASING_SPACING_MM = 0.75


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
    metadata: dict[str, str | int | float] | None = None
    casing_m: npt.NDArray[np.float64] | None = None
    # Outside the constructor, so a coil made by dataclasses.replace does not inherit it.
    _equivalent: npt.NDArray[np.float64] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions_m, dtype=np.float64)
        moments = np.asarray(self.moments, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or moments.shape != positions.shape:
            raise ValueError(
                f"Coil positions and moments must both be (n, 3), got {positions.shape} and "
                f"{moments.shape}."
            )
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "moments", moments)
        if not (np.isfinite(self.positions_m).all() and np.isfinite(self.moments).all()):
            raise ValueError("Coil positions and moments must be finite.")
        if self.casing_m is not None:
            casing = np.ascontiguousarray(self.casing_m, dtype=np.float64)
            if casing.ndim != 3 or casing.shape[1:] != (3, 3) or not np.isfinite(casing).all():
                raise ValueError(
                    f"Coil casing must be finite (T, 3, 3) triangles, got shape {casing.shape}."
                )
            object.__setattr__(self, "casing_m", casing)

    @cached_property
    def contact_m(self) -> npt.NDArray[np.float64]:
        """The points that keep the coil clear of the scalp, ``(M, 3)`` in metres: the casing
        sampled every :data:`CASING_SPACING_MM`, or the dipoles for a coil without a casing."""
        if self.casing_m is None:
            return self.positions_m
        return sample_casing(self.casing_m * 1e3) * 1e-3

    @property
    def n_dipoles(self) -> int:
        return int(self.positions_m.shape[0])

    def __repr__(self) -> str:
        return (
            f"Coil(name={self.name!r}, n_dipoles={self.n_dipoles}, didt_max={self.didt_max!r})"
        )

    @classmethod
    def load(cls, source: str | Path) -> Coil:
        """Load a coil from a bundled model's name, an HDF5 dipole file, or a SimNIBS ``.ccd``.

        A name is a key of :func:`bundled_coils`, such as ``"MagStim_D70"``. A ``.ccd`` file is
        read directly, with its casing from an ``.stl`` of the same name beside it when there is
        one; :func:`encode_ccd` converts one to the HDF5 format.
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
        casing = equivalent = None
        if path.suffix.lower() == ".ccd":
            data, ccd_attrs = _read_ccd(path)
            attrs: dict[str, str | int | float] = dict(ccd_attrs)
            stl = path.with_suffix(".stl")
            if stl.is_file():
                casing = read_stl(stl)
        else:
            with h5py.File(path, "r") as h5f:
                if "dipoles" not in h5f:
                    raise ValueError(f"{path}: no dipoles dataset.")
                dset = h5f["dipoles"]
                data = np.asarray(dset, dtype=np.float64)
                attrs = {k: plain(v) for k, v in dset.attrs.items()}
                if "casing" in h5f:
                    casing = np.asarray(h5f["casing"], dtype=np.float64)
                if "equivalent" in h5f:
                    equivalent = np.asarray(h5f["equivalent"], dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 6:
            raise ValueError(f"{path}: dipoles must be (n, 6), got shape {data.shape}.")
        didt_raw = attrs.get("dIdtmax")
        coil = cls(
            positions_m=np.ascontiguousarray(data[:, 0:3]),
            moments=np.ascontiguousarray(data[:, 3:6]),
            name=str(attrs.get("coilname", path.stem)),
            didt_max=(
                None
                if didt_raw is None or str(didt_raw).lower() == "none"
                else float(didt_raw) * _CCD_DIDTMAX_TO_A_PER_S
            ),
            metadata=attrs,
            casing_m=None if casing is None else casing * 1e-3,
        )
        object.__setattr__(coil, "_equivalent", equivalent)
        return coil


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
    with ccd_file.open() as f:
        meta_line = f.readline().strip().lstrip("#").strip()
        second = f.readline().strip()
        declared = None if second.startswith("#") else int(second)
        data = np.loadtxt(f, dtype=np.float64, ndmin=2)
    if data.size and data.shape[1] != 6:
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


def sample_casing(
    triangles_mm: npt.ArrayLike, spacing_mm: float = CASING_SPACING_MM
) -> npt.NDArray[np.float64]:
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


def encode_ccd(
    ccd_file: str | Path, output_h5: str | Path, casing_stl: str | Path | None = None
) -> None:
    """Convert a SimNIBS ``.ccd`` coil to the HDF5 format :meth:`Coil.load` reads.

    The casing comes from ``casing_stl``, or from an ``.stl`` of the same name beside the
    ``.ccd`` when there is one, and is stored as its triangles in mm.
    """
    data, metadata = _read_ccd(Path(ccd_file))
    stl = Path(ccd_file).with_suffix(".stl") if casing_stl is None else Path(casing_stl)
    with h5py.File(output_h5, "w") as h5f:
        dset = h5f.create_dataset("dipoles", data=data, compression="gzip")
        dset.attrs.update(metadata)
        if stl.is_file():
            h5f.create_dataset("casing", data=read_stl(stl), compression="gzip")
