"""Scalp and casing sections of resting and fixed-offset placements for three coils on one head.

Backs fig_rigid(a-c) of the cuNIBS paper and the penetration depths labelled on it. The head is
the one of placement_rest's cohort, at C3, where the shallowest of the three coils' fixed-offset
placements enters the scalp deepest, so every panel shows its casing inside the head. For each
coil the resting and the fixed-offset placement are rebuilt exactly as placement_rest builds them
and measured for clearance. The plane through the fixed-offset origin that holds the coil axis and
the casing point lying deepest below the scalp cuts the scalp, the gray-matter surface and both
casings, and the sections are saved in its coordinates, horizontal toward that point and vertical
outward from the head, in ``rigid_sections.npz`` beside this machine's results.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from benchmarks import _data, _run
from benchmarks._surfaces import (
    GM_SURFACE_TAG,
    casing_world,
    deepest_direction,
    section,
    surface_section,
)
from cunibs.mesh import SKIN_SURFACE_TAG
from cunibs.placement.clearance import pose_clearances

TARGET = "C3"
COILS = ("MagStim_D70", "MagVenture_C-B70", "MagStim_DCC")
RADIUS_MM = 150.0


def _subject(cohort: dict) -> str:
    """The cohort subject at TARGET whose shallowest fixed-offset depth over COILS is largest."""
    depth = defaultdict(dict)
    for r in cohort["poses"]:
        if r["target"] == TARGET and r["coil"] in COILS:
            depth[r["subject"]][r["coil"]] = -r["rigid_clearance_mm"]
    complete = {s: min(d.values()) for s, d in depth.items() if len(d) == len(COILS)}
    return max(complete, key=complete.get)


def run(ctx: _run.Context) -> dict:
    cohort = ctx.latest("placement_rest")
    if cohort is None:
        raise RuntimeError("run placement_rest first")
    sid = _subject(cohort)
    subject = ctx.data.subject(sid)
    mesh = subject.mesh

    arrays: dict[str, np.ndarray] = {}
    values: dict = {"subject": sid, "target": TARGET, "coils": {}}
    for name in COILS:
        coil = _data.load_coil(name)
        (rest,) = _data.placements(subject, labels=(TARGET,), coil=coil)
        (rigid,) = _data.fixed_offset_frames(subject, [rest])
        clear = pose_clearances(subject.context, coil, np.stack([rest.matrix, rigid]))
        origin = rigid[:3, 3]
        e1, deep = deepest_direction(mesh, coil, rigid)
        e2 = -rigid[:3, 2]
        key = name.split("_", 1)[1].replace("-", "")
        for part, tag in (("skin", SKIN_SURFACE_TAG), ("gm", GM_SURFACE_TAG)):
            arrays[f"{key}_{part}"] = surface_section(mesh, tag, origin, e1, e2, RADIUS_MM)
        arrays[f"{key}_rest"] = section(casing_world(coil, rest.matrix), origin, e1, e2)
        arrays[f"{key}_rigid"] = section(casing_world(coil, rigid), origin, e1, e2)
        values["coils"][name] = {
            "key": key,
            "rest_clearance_mm": float(clear[0]),
            "rigid_clearance_mm": float(clear[1]),
            **deep,
        }
    subject.free()

    np.savez_compressed(ctx.artifact("rigid_sections.npz"), **arrays)
    return values
