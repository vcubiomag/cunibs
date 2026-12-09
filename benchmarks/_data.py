"""The dataset, and the coil placements every benchmark derives from it.

A dataset directory holds ``subjects/<id>.h5`` (a head mesh with its EEG caps),
``surfaces/<id>.central.npz`` (CHARM's middle gray-matter surfaces of the same subject, not in the
public release and available on request) and
``ladder/<id>_s<NNN>.h5`` (one subject remeshed with every element length scaled by NNN/100).

A target is a 10-10 electrode off the midline, the coil resting on the scalp over it at a 4 mm
casing clearance with its handle 45 degrees posterolateral: the rest pose of
:meth:`cunibs.Subject.place`, tilted to sit on the curved scalp as a clinician seats it. Every
placement here is a function of the files and those constants, so any machine reproduces it
exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import cunibs
from cunibs.head import project_to_scalp, read_cap, read_fiducials
from cunibs.placement.rest import place_sites

if TYPE_CHECKING:
    from benchmarks._run import Context

GRAY_MATTER = 2

COIL = "MagVenture_C-B70"
DIDT = 1e6
CLEARANCE_MM = 4.0
# The reciprocity searches' candidate frames sit this far out along the scalp normal.
DISTANCE_MM = 4.0
HANDLE_ANGLE_DEG = 45.0
# Off the midline, so 45 degrees has a lateral side, and spread over curved scalp: the motor and
# prefrontal sites, a parietal one, and a temporal one where the coil tilts most.
TARGETS = ("C3", "F3", "P3", "T7")
# Every ROI quantity is read over the gray matter within ROI_RADIUS_MM of a point ROI_DEPTH_MM
# below the scalp at the target electrode, along the inward normal.
ROI_DEPTH_MM = 20.0
ROI_RADIUS_MM = 10.0

_coils: dict[str, cunibs.Coil] = {}


@dataclass(frozen=True)
class Rung:
    subject: str
    scale: float
    path: Path


class Dataset:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not (self.root / "subjects").is_dir():
            raise FileNotFoundError(f"{self.root} has no subjects/ directory")

    @cached_property
    def subjects(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "subjects").glob("*.h5"))

    def mesh(self, subject: str) -> Path:
        return self.root / "subjects" / f"{subject}.h5"

    def middle_surface(self, subject: str) -> tuple[np.ndarray, np.ndarray]:
        """Both hemispheres' middle gray-matter surfaces as one ``(vertices_mm, faces)``."""
        with np.load(self.root / "surfaces" / f"{subject}.central.npz") as f:
            lh, rh = f["lh_vertices"], f["rh_vertices"]
            faces = np.concatenate([f["lh_faces"], f["rh_faces"] + len(lh)])
        return np.concatenate([lh, rh]).astype(np.float64), faces.astype(np.int64)

    @cached_property
    def ladder(self) -> list[Rung]:
        """Coarsest first."""
        matches = [
            (re.fullmatch(r"(.+)_s(\d{3})", p.stem), p)
            for p in (self.root / "ladder").glob("*.h5")
        ]
        rungs = [Rung(m[1], int(m[2]) / 100, p) for m, p in matches if m]
        return sorted(rungs, key=lambda r: -r.scale)

    @property
    def reference_subject(self) -> str:
        """The subject the ladder remeshes, which the single-subject benchmarks also use."""
        return self.ladder[0].subject if self.ladder else self.subjects[0]


def reference(ctx: Context) -> tuple[str, Path, cunibs.Subject]:
    """The reference subject's id and mesh path, and the subject loaded from that mesh."""
    sid = ctx.data.reference_subject
    path = ctx.data.mesh(sid)
    return sid, path, cunibs.Subject.from_mesh(path)


def placements(
    subject, cap_path: Path, labels=TARGETS, angles_deg=(HANDLE_ANGLE_DEG,), coil=None
) -> list[cunibs.CoilPose]:
    """The rest pose of ``coil`` (the benchmark coil by default) at each (label, angle), labels
    outermost, with the electrodes and fiducials of ``cap_path``'s cap, which ladder rungs carry
    none of."""
    if coil is None:
        coil = _coils.get(COIL) or _coils.setdefault(COIL, cunibs.Coil.load(COIL))
    sites = [
        cunibs.Placement(label, float(a), clearance_mm=CLEARANCE_MM)
        for label in labels
        for a in angles_deg
    ]
    poses, _ = place_sites(
        subject.context, coil, sites, read_cap(cap_path), read_fiducials(cap_path)
    )
    return poses


def solve(context, coil, placements, didt: float = DIDT, **kwargs) -> list:
    """``fem.solve_placements_block`` at the poses themselves."""
    from cunibs.fem import solve_placements_block

    return solve_placements_block(
        context,
        coil.positions_m,
        coil.moments,
        frames(None, placements),
        didt,
        **kwargs,
    )


def roi_centers(subject, cap_path: Path, labels=TARGETS) -> np.ndarray:
    """A point ``ROI_DEPTH_MM`` below the scalp point nearest each electrode of ``cap_path``'s
    cap, along the inward normal there.

    A target's ROI belongs to the electrode and not to a coil pose, so every coil and clearance
    at a target is read over the same elements, and a SimNIBS request that names the target
    outlives any change to how coils are placed."""
    cap = read_cap(cap_path)
    origins, inward = project_to_scalp(subject, np.stack([cap[label] for label in labels]))
    # Rounded to 10 um so the centre a SimNIBS request names does not hang on the projection's
    # last bits, which a GPU or a build may change: one answer then serves every machine.
    return np.round(origins + ROI_DEPTH_MM * inward, 2)


def rois(subject, cap_path: Path, labels=TARGETS) -> list:
    """Each target's ROI, resolved on ``subject``'s mesh."""
    return [
        subject.roi(c, radius_mm=ROI_RADIUS_MM) for c in roi_centers(subject, cap_path, labels)
    ]


def frames(_subject, placements) -> np.ndarray:
    """The ``(P, 4, 4)`` coil-to-head affines in mm of ``placements``."""
    return np.stack([np.asarray(p) for p in placements])
