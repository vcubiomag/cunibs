"""Resting placements against the placements an operator held under neuronavigation.

Backs the held-placement paragraph of the cuNIBS paper. The recorded coil poses are those of the
motor-mapping example of Weise et al. (2023), OSF project myrqn: one subject, a MagVenture
MCF-B65 over the primary motor cortex, 993 pulses. That protocol varies the coil's position and
orientation between pulses on purpose, so the spread of its poses is the protocol's and not an
operator's error. Every fifth pulse is used, since consecutive pulses are near repeats.

For each pulse three poses share the held site and handle direction: the held orientation, the
resting placement, and the coil axis along the scalp normal there without tilt. The dataset's
recorded heights had been moved onto the skin, so all three are set to the same clearance before
solving, the held and untilted ones by moving them along their own axes. Each is solved to
``REFERENCE_TOLERANCE`` and read as the objective over the gray matter within 10 mm of a point
20 mm below the site.

The data are not part of the benchmark dataset. ``CUNIBS_MYRQN`` names the extracted
``example_data/subject_0`` directory; the default is where this repository keeps it.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path

import numpy as np

from benchmarks import _data, _objective, _run

COIL = "MagVenture_MCF-B65"
STRIDE = 5
MESH = "mesh/mesh0_refinedM1_charm/m2m_subject_0_simnibs_3_4/subject_0_simnibs_3_4.msh"
POSES = "exp/m1/mesh0_refinedM1_charm/matsimnibs.hdf5"


def _root() -> Path:
    default = _run.REPO / "reference_data/myrqn/example_data/subject_0"
    root = Path(os.environ.get("CUNIBS_MYRQN", default))
    if not (root / POSES).exists():
        raise FileNotFoundError(
            f"{root} does not hold the myrqn example subject; download OSF project myrqn and "
            "point CUNIBS_MYRQN at its example_data/subject_0"
        )
    return root


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = u @ v / np.linalg.norm(u) / np.linalg.norm(v)
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def _spread(x) -> dict:
    x = np.asarray(x, float)
    return {
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
    }


def run(ctx: _run.Context) -> dict:
    import h5py

    from cunibs import Coil, CoilPose, Placement, Subject
    from cunibs.adm import Target, resolve_target
    from cunibs.head import project_to_scalp
    from cunibs.placement.contact import press_frames
    from cunibs.placement.rest import handle_axis

    root = _root()
    subject = Subject.from_mesh(root / MESH)
    coil = Coil.load(COIL)
    with h5py.File(root / POSES) as f:
        held = np.moveaxis(f["matsimnibs"][()], 2, 0)
    n_recorded = len(held)
    # The navigator's export is orthonormal only to about 1e-4; each rotation is replaced by the
    # nearest one.
    u, _, vt = np.linalg.svd(held[:, :3, :3])
    held[:, :3, :3] = u @ vt
    held = held[:: STRIDE * (10 if ctx.quick else 1)]

    sites = press_frames(subject.context, held[:, :3, 3])
    placements, untilted = [], []
    for pose, site in zip(held, sites, strict=True):
        handle = pose[:3, 1] - (pose[:3, 1] @ site.n0) * site.n0
        posterior = handle_axis(site, Placement(site.origin, 0.0), subject.fiducials)
        lateral = handle_axis(site, Placement(site.origin, 90.0), subject.fiducials)
        angle = math.degrees(math.atan2(float(handle @ lateral), float(handle @ posterior)))
        placements.append(Placement(site.origin, angle, clearance_mm=_data.CLEARANCE_MM))
        y, z = handle / np.linalg.norm(handle), -site.n0
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(y, z), y, z, site.origin
        untilted.append(CoilPose(m))

    rest = subject.place(coil, placements)
    with warnings.catch_warnings():
        # The recorded poses sit on the skin, inside the clearance, until they are moved out.
        warnings.simplefilter("ignore")
        held_out = subject.seat(coil, [CoilPose(m) for m in held], _data.CLEARANCE_MM)
        untilted = subject.seat(coil, untilted, _data.CLEARANCE_MM)
    frames = {
        name: np.stack([p.matrix for p in poses])
        for name, poses in (("held", held_out), ("rest", rest), ("untilted", untilted))
    }

    origin, inward = project_to_scalp(subject, held[:, :3, 3])
    rois = [
        resolve_target(subject, Target(c, region="gray_matter", radius_mm=_data.ROI_RADIUS_MM))
        for c in origin + _data.ROI_DEPTH_MM * inward
    ]

    def objective(stack: np.ndarray) -> np.ndarray:
        import cupy as cp

        fields = _objective.forward_fields(subject, coil, stack)
        return np.array(
            [
                float(cp.linalg.norm(roi.weights @ e[roi.elem_idx].astype(cp.float64)))
                for roi, e in zip(rois, fields, strict=True)
            ]
        )

    value = {name: objective(stack) for name, stack in frames.items()}
    subject.free()

    def tilt(name: str) -> list[float]:
        return [_angle_deg(-m[:3, 2], s.n0) for m, s in zip(frames[name], sites, strict=True)]

    axes = -frames["held"][:, :3, 2]
    apart = [_angle_deg(a, b) for a, b in zip(axes, -frames["rest"][:, :3, 2], strict=True)]
    apart = np.array(apart)
    rest_vs_held = value["rest"] / value["held"] - 1.0

    def mean_where(mask: np.ndarray) -> float | None:
        return float(rest_vs_held[mask].mean()) if mask.any() else None

    return {
        "coil": COIL,
        "n_recorded": n_recorded,
        "n_pulses": len(held),
        "clearance_mm": _data.CLEARANCE_MM,
        "forward_tolerance": _objective.REFERENCE_TOLERANCE,
        "handle_mismatch_deg": _spread(
            [
                _angle_deg(
                    r[:3, 1] - (r[:3, 1] @ s.n0) * s.n0, h[:3, 1] - (h[:3, 1] @ s.n0) * s.n0
                )
                for r, h, s in zip(frames["rest"], frames["held"], sites, strict=True)
            ]
        ),
        "held_tilt_deg": _spread(tilt("held")),
        "rest_tilt_deg": _spread(tilt("rest")),
        "held_scatter_about_mean_axis_deg": _spread(
            [_angle_deg(a, axes.mean(axis=0)) for a in axes]
        ),
        "rest_vs_held": {
            "abs": _spread(np.abs(rest_vs_held)),
            "mean": float(rest_vs_held.mean()),
            # How the gap grows with the angle between the held and resting axes.
            "mean_within_5_deg": mean_where(apart < 5.0),
            "mean_beyond_15_deg": mean_where(apart > 15.0),
        },
        "rest_vs_untilted": {"abs": _spread(np.abs(value["rest"] / value["untilted"] - 1.0))},
    }
