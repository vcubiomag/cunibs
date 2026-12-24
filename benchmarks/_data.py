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
from functools import cache, cached_property
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np

from cunibs import Coil, CoilPose, HeadMesh, Placement, Subject
from cunibs.fem import solve_placements_block
from cunibs.fem.placement import compute_coil_transforms
from cunibs.head import project_to_scalp, read_cap, read_fiducials

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from contextlib import AbstractContextManager

    from benchmarks._run import Context
    from cunibs.adm import ResolvedTarget
    from cunibs.fem import SolverContext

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


@cache
def load_coil(name: str = COIL) -> Coil:
    """The bundled coil ``name``, loaded once so that every use shares its device arrays."""
    return Coil.load(name)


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

    def mesh(self, sid: str) -> Path:
        return self.root / "subjects" / f"{sid}.h5"

    def subject(self, sid: str) -> Subject:
        return Subject.from_mesh(self.mesh(sid))

    def remeshed(self, rung: Rung) -> Subject:
        """The head of ``rung`` with the landmarks of the subject it remeshes, since a ladder file
        carries none and both share their coordinates."""
        cap = self.mesh(rung.subject)
        return Subject(
            HeadMesh.load(rung.path),
            electrodes=read_cap(cap),
            fiducials=read_fiducials(cap),
        )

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


def reference(ctx: Context) -> tuple[str, Subject]:
    """The reference subject and its id."""
    sid = ctx.data.reference_subject
    return sid, ctx.data.subject(sid)


def placements(
    subject: Subject,
    labels: Iterable[str] = TARGETS,
    angles_deg: Iterable[float] = (HANDLE_ANGLE_DEG,),
    coil: Coil | None = None,
) -> list[CoilPose]:
    """The rest pose of ``coil`` (the benchmark coil by default) at each (label, angle), labels
    outermost."""
    angles = [float(a) for a in angles_deg]
    sites = [Placement(label, a, clearance_mm=CLEARANCE_MM) for label in labels for a in angles]
    return subject.place(load_coil() if coil is None else coil, sites)


def fixed_offset_frames(
    subject: Subject, labels: Iterable[str], poses: Sequence[CoilPose]
) -> np.ndarray:
    """The ``(P, 4, 4)`` fixed-offset frame at each electrode, with the handle direction of the
    pose resting there: the origin ``DISTANCE_MM`` out along the smoothed normal of the skin
    triangle under the electrode, SimNIBS's convention."""
    centers = np.stack([subject.electrodes[label] for label in labels])
    handles = centers + 20.0 * np.stack([p.rotation[:, 1] for p in poses])
    return compute_coil_transforms(subject.context, centers, handles, DISTANCE_MM)


def solve(context: SolverContext, coil: Coil, poses: Sequence[CoilPose], **kwargs) -> list:
    """``fem.solve_placements_block`` at ``DIDT``."""
    return solve_placements_block(
        context, coil.positions_m, coil.moments, frames(poses), DIDT, **kwargs
    )


def solving_to(subject: Subject, tolerance: float) -> AbstractContextManager[object]:
    """Within the block, solves on ``subject`` stop at ``tolerance``, which is not a public
    setting."""
    return mock.patch.object(subject.context.solver, "tolerance", tolerance)


def roi_centers(subject: Subject, labels: Iterable[str] = TARGETS) -> np.ndarray:
    """A point ``ROI_DEPTH_MM`` below the scalp point nearest each electrode, along the inward
    normal there.

    A target's ROI belongs to the electrode and not to a coil pose, so every coil and clearance
    at a target is read over the same elements, and a SimNIBS request that names the target
    outlives any change to how coils are placed."""
    electrodes = np.stack([subject.electrodes[label] for label in labels])
    origins, inward = project_to_scalp(subject, electrodes)
    # Rounded to 10 um so the centre a SimNIBS request names does not hang on the projection's
    # last bits, which a GPU or a build may change: one answer then serves every machine.
    return np.round(origins + ROI_DEPTH_MM * inward, 2)


def rois(subject: Subject, labels: Iterable[str] = TARGETS) -> list[ResolvedTarget]:
    """Each target's ROI, resolved on ``subject``'s mesh."""
    return [subject.roi(c, radius_mm=ROI_RADIUS_MM) for c in roi_centers(subject, labels)]


def frames(poses: Iterable[CoilPose]) -> np.ndarray:
    """The ``(P, 4, 4)`` coil-to-head affines in mm of ``poses``."""
    return np.stack([p.matrix for p in poses])
