"""What a placement request names: a coil pose, or a scalp site the coil rests on."""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from cunibs._common import as_point
from cunibs._files import read_attr, write_attrs

if TYPE_CHECKING:
    import h5py
    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.fem.solve import SolverContext
    from cunibs.simulation import Subject

# A rotation whose columns are this far from orthonormal is not one: four decimals of a text
# export stay within it.
_ROTATION_TOL = 1e-3
# One further off than this is replaced by the nearest rotation. The poses the device places are
# orthonormal to fp32 and are kept as they are, since their clearance was measured at them.
_ROTATION_EXACT = 1e-6
# A clinician holds the coil within this tilt of the scalp normal.
DEFAULT_MAX_TILT_DEG = 20.0
DEFAULT_CLEARANCE_MM = 4.0


class CoilIntersectsHeadWarning(UserWarning):
    """A coil pose puts the coil's casing on or inside the scalp."""


@dataclass(frozen=True, init=False, eq=False)
class CoilPose:
    """A coil's pose in the head, as the 4x4 matrix ``[x | y | z | c]`` SimNIBS calls matsimnibs.

    ``c`` is the coil's origin in mm, ``z`` points into the head, ``y`` along the handle, and the
    rotation is proper. One given to fewer than six decimals, as a text export may hold it, is
    replaced by the nearest rotation. Poses compare and hash by their matrix, which is read-only.

    A pose from :meth:`~cunibs.Subject.place`, :meth:`~cunibs.Subject.seat` or
    :meth:`~cunibs.Subject.target` also records its exact casing-to-scalp ``clearance_mm``, its
    ``tilt_deg`` from the scalp normal it was pressed along, and the ``site`` it was placed at.
    Each is ``None`` on a pose built from a matrix. The clearance is that of the coil and the head
    the pose was placed for, and :meth:`~cunibs.Subject.simulate` checks the pose again for any
    other coil or subject, and for a copy of the pose.
    """

    matrix: npt.NDArray[np.float64]
    clearance_mm: float | None
    tilt_deg: float | None
    site: Placement | None
    # The coil and the head the clearance was measured for.
    _certified: tuple[weakref.ref[Coil], weakref.ref[SolverContext]] | None

    def __init__(self, matrix_mm: npt.ArrayLike) -> None:
        m = np.array(matrix_mm, dtype=np.float64)
        if m.shape != (4, 4):
            raise ValueError(f"A coil pose is a 4x4 matrix, got shape {m.shape}.")
        if not np.isfinite(m).all():
            raise ValueError("A coil pose must be finite.")
        if not np.array_equal(m[3], [0.0, 0.0, 0.0, 1.0]):
            raise ValueError(f"A coil pose's last row must be [0, 0, 0, 1], got {m[3]}.")
        rot = m[:3, :3]
        error = np.abs(rot.T @ rot - np.eye(3)).max()
        if error > _ROTATION_TOL or np.linalg.det(rot) <= 0.0:
            raise ValueError(
                "A coil pose's first three columns must be a proper rotation (orthonormal, "
                "determinant +1); the translation goes in the fourth column, in mm."
            )
        if error > _ROTATION_EXACT:
            # Seating and clearance invert the rotation by its transpose.
            u, _, vt = np.linalg.svd(rot)
            m[:3, :3] = u @ vt
        m.setflags(write=False)
        object.__setattr__(self, "matrix", m)
        object.__setattr__(self, "clearance_mm", None)
        object.__setattr__(self, "tilt_deg", None)
        object.__setattr__(self, "site", None)
        object.__setattr__(self, "_certified", None)

    @classmethod
    def _placed(
        cls,
        matrix_mm: npt.ArrayLike,
        clearance_mm: float | None,
        tilt_deg: float | None = None,
        site: Placement | None = None,
        certified: tuple[Coil, SolverContext] | None = None,
    ) -> CoilPose:
        pose = cls(matrix_mm)
        object.__setattr__(
            pose, "clearance_mm", None if clearance_mm is None else float(clearance_mm)
        )
        object.__setattr__(pose, "tilt_deg", None if tilt_deg is None else float(tilt_deg))
        object.__setattr__(pose, "site", site)
        if certified is not None:
            coil, ctx = certified
            object.__setattr__(pose, "_certified", (weakref.ref(coil), weakref.ref(ctx)))
        return pose

    def _placed_for(self, coil: Coil, ctx: SolverContext) -> bool:
        """Whether the pose's clearance was measured for ``coil``'s casing on ``ctx``'s head."""
        return (
            self._certified is not None
            and self._certified[0]() is coil
            and self._certified[1]() is ctx
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # The certificate names live objects, so a copy, or a pose sent to another process, is
        # checked again.
        return CoilPose._placed, (self.matrix, self.clearance_mm, self.tilt_deg, self.site)

    @property
    def center_mm(self) -> npt.NDArray[np.float64]:
        """The coil's origin in mm."""
        return self.matrix[:3, 3]

    @property
    def rotation(self) -> npt.NDArray[np.float64]:
        """The coil's axes ``[x | y | z]`` as columns."""
        return self.matrix[:3, :3]

    def __array__(self, dtype: npt.DTypeLike | None = None, copy: bool | None = None):
        return np.array(self.matrix, dtype=dtype, copy=copy)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoilPose):
            return NotImplemented
        return bool(np.array_equal(self.matrix, other.matrix))

    def __hash__(self) -> int:
        return hash(self.matrix.tobytes())

    def __repr__(self) -> str:
        c = np.array2string(self.center_mm, precision=2, separator=", ")
        extra = ""
        if self.clearance_mm is not None:
            extra += f", clearance_mm={self.clearance_mm:.3f}"
        if self.tilt_deg is not None:
            extra += f", tilt_deg={self.tilt_deg:.2f}"
        return f"CoilPose(center_mm={c}{extra})"


def is_midline_label(label: str) -> bool:
    """Whether a 10-20 label names a midline site: those end in ``z``, as ``Cz`` or ``FCz``."""
    return label[-1] in "zZ"


def on_midline_axis(handle_deg: float) -> bool:
    """Whether a handle angle points along the midline, posterior (0) or anterior (180)."""
    return handle_deg % 180.0 == 0.0


def check_rest(clearance_mm: float, max_tilt_deg: float) -> None:
    """Reject a clearance or a tilt limit no coil can rest at."""
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError(f"clearance_mm must be non-negative and finite, got {clearance_mm!r}.")
    if not (math.isfinite(max_tilt_deg) and 0.0 <= max_tilt_deg < 90.0):
        raise ValueError(f"max_tilt_deg must lie in [0, 90), got {max_tilt_deg!r}.")


@dataclass(frozen=True, init=False, eq=False)
class Placement:
    """A coil held over a scalp site and pressed onto the head, as a clinician places it.

    ``center`` is a 10-20 label of the subject's EEG cap, such as ``"C3"``, or a point in mm; the
    coil's origin sits on the line through the scalp point nearest it, along the mean scalp normal
    of the 20 mm disc about that point.

    ``handle_deg`` is measured from the midsagittal line: 0 points the handle posteriorly, and a
    positive angle turns it laterally, away from the midline toward the site's own hemisphere, so
    45 is the usual 45 degree posterolateral motor placement at both C3 and C4. A midline site
    (a label ending in ``z``, or a point within 5 mm of the midsagittal plane) has no lateral
    side, so it takes only 0 and 180; place the coil there at any other angle with a
    :class:`CoilPose`. The angle needs the subject's fiducials.

    The coil is pressed along that normal until its casing rests ``clearance_mm`` from the scalp,
    tilted, within ``max_tilt_deg`` of the normal, to sit as low as it can: on a curved head a
    flat coil rests on a rim and a bent coil on its wings. ``max_tilt_deg=0`` holds it along the
    normal.

    Placements compare and hash by value, and their arrays are read-only.
    """

    center: str | npt.NDArray[np.float64]
    handle_deg: float
    clearance_mm: float
    max_tilt_deg: float

    def __init__(
        self,
        center: str | npt.ArrayLike,
        handle_deg: float,
        *,
        clearance_mm: float = DEFAULT_CLEARANCE_MM,
        max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
    ) -> None:
        if isinstance(center, str):
            if not center:
                raise ValueError("center must be an electrode label or a point in mm.")
            site: str | np.ndarray = center
        else:
            site = as_point(center)
            if not np.isfinite(site).all():
                raise ValueError("center must be a finite point in mm.")
            site.setflags(write=False)
        if not isinstance(handle_deg, int | float | np.integer | np.floating):
            raise TypeError(
                f"handle_deg is an angle in degrees, got {type(handle_deg).__name__}; place a coil "
                "with any other handle direction with a CoilPose."
            )
        if not math.isfinite(handle_deg):
            raise ValueError(f"handle_deg must be finite, got {handle_deg!r}.")
        if isinstance(site, str) and is_midline_label(site) and not on_midline_axis(handle_deg):
            raise ValueError(midline_message(site, handle_deg))
        check_rest(clearance_mm, max_tilt_deg)
        object.__setattr__(self, "center", site)
        object.__setattr__(self, "handle_deg", float(handle_deg))
        object.__setattr__(self, "clearance_mm", float(clearance_mm))
        object.__setattr__(self, "max_tilt_deg", float(max_tilt_deg))

    def _key(self) -> tuple:
        center = self.center if isinstance(self.center, str) else tuple(self.center.tolist())
        return (center, self.handle_deg, self.clearance_mm, self.max_tilt_deg)

    def __eq__(self, other: object) -> bool:
        return self._key() == other._key() if isinstance(other, Placement) else NotImplemented

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        center = (
            repr(self.center)
            if isinstance(self.center, str)
            else np.array2string(self.center, precision=2, separator=", ")
        )
        return (
            f"Placement({center}, handle_deg={self.handle_deg:g}, "
            f"clearance_mm={self.clearance_mm:g}, max_tilt_deg={self.max_tilt_deg:g})"
        )


def midline_message(site: str, handle_deg: float) -> str:
    return (
        f"{site} lies on the midline, where a handle angle has no lateral side, so handle_deg "
        f"takes only 0 (posterior) or 180 (anterior) there, not {handle_deg:g}. Place the coil "
        "with a CoilPose instead."
    )


def write_placement(h5f: h5py.File, request: Placement | CoilPose, pose: CoilPose) -> None:
    """Store what a run was asked to solve and the pose it solved.

    The pose goes in a ``pose`` group and a site in a ``placement`` group. A pose that was asked
    for is the pose solved, so it has no ``placement`` group.
    """
    grp = h5f.create_group("pose")
    grp.attrs["matrix"] = pose.matrix
    write_attrs(grp, {"clearance_mm": pose.clearance_mm, "tilt_deg": pose.tilt_deg})
    if isinstance(request, CoilPose):
        return
    centre = "center_label" if isinstance(request.center, str) else "center_mm"
    write_attrs(
        h5f.create_group("placement"),
        {
            centre: request.center,
            "handle_deg": request.handle_deg,
            "clearance_mm": request.clearance_mm,
            "max_tilt_deg": request.max_tilt_deg,
        },
    )


def read_placement(h5f: h5py.File) -> tuple[Placement | CoilPose, CoilPose]:
    """The request and the pose :func:`write_placement` stored."""
    site = None
    if "placement" in h5f:
        a = h5f["placement"].attrs
        site = Placement(
            str(a["center_label"]) if "center_label" in a else np.asarray(a["center_mm"]),
            float(a["handle_deg"]),
            clearance_mm=float(a["clearance_mm"]),
            max_tilt_deg=float(a["max_tilt_deg"]),
        )
    grp = h5f["pose"]
    matrix = np.asarray(grp.attrs["matrix"])
    clearance = read_attr(grp, "clearance_mm", float)
    if clearance is None:
        pose = CoilPose(matrix)
    else:
        pose = CoilPose._placed(matrix, clearance, read_attr(grp, "tilt_deg", float), site)
    return (pose if site is None else site), pose


def scalp_normal_poses(
    subject: Subject | SolverContext,
    centers_mm: npt.ArrayLike,
    handles_mm: npt.ArrayLike,
    distance_mm: npt.ArrayLike = 4.0,
) -> list[CoilPose]:
    """Coil poses held along the scalp normal, with no casing check and no tilt.

    For each centre ``(P, 3)``, the coil's z axis is the inward normal of the scalp triangle
    nearest it, its origin sits ``distance_mm`` out along the outward normal from the centre's
    scalp projection, and its y axis points toward the handle point. The origin, not the casing,
    keeps the distance, so a casing can reach into the scalp; :meth:`~cunibs.Subject.simulate`
    warns when one does.
    """
    import cupy as cp

    from cunibs.fem.placement import compute_coil_transforms
    from cunibs.fem.solve import context_of

    frames = cp.asnumpy(
        compute_coil_transforms(
            context_of(subject),
            np.asarray(centers_mm, dtype=np.float64).reshape(-1, 3),
            np.asarray(handles_mm, dtype=np.float64).reshape(-1, 3),
            distance_mm,
        )
    )
    return [CoilPose(f) for f in frames]
