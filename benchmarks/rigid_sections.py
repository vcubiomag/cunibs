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
    GM_SURFACE,
    SKIN_SURFACE,
    casing_world,
    section,
    surface_section,
)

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


def deepest_direction(mesh, coil, frame: np.ndarray) -> tuple[np.ndarray, dict]:
    """The in-plane direction, in world coordinates, from the coil axis toward the casing point
    that lies deepest below the scalp along the axis, and that point in the coil frame.

    The scalp is read as a height field along the coil axis: on a 1 mm grid across the axis, the
    outermost skin node in each cell. That is enough to say where the casing enters; the depth the
    figure reports is the exact clearance."""
    rot, t = frame[:3, :3], frame[:3, 3]
    skin = np.unique(mesh.surf_tris[mesh.surf_tags == SKIN_SURFACE])
    local = (mesh.nodes_mm[skin] - t) @ rot
    local = local[np.hypot(local[:, 0], local[:, 1]) <= RADIUS_MM]
    cell = np.floor(local[:, :2]).astype(np.int64)
    key = (cell[:, 0] + 1000) * 4000 + (cell[:, 1] + 1000)
    order = np.argsort(key)
    key, z = key[order], local[order, 2]
    first = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    outer = dict(zip(key[first].tolist(), np.minimum.reduceat(z, first).tolist(), strict=True))
    casing = ((casing_world(coil, frame).reshape(-1, 3)) - t) @ rot
    c = np.floor(casing[:, :2]).astype(np.int64)
    ck = ((c[:, 0] + 1000) * 4000 + (c[:, 1] + 1000)).tolist()
    depth = np.array([casing[i, 2] - outer.get(k, np.inf) for i, k in enumerate(ck)])
    i = int(np.argmax(depth))
    xy = casing[i, :2]
    if np.hypot(*xy) < 5.0:
        xy = np.array([1.0, 0.0])
    d = rot[:, :2] @ (xy / np.hypot(*xy))
    return d, {"deepest_local_mm": casing[i].tolist(), "deepest_grid_depth_mm": float(depth[i])}


def run(ctx: _run.Context) -> dict:
    from benchmarks.placement_rest import _rigid
    from cunibs import Coil, Subject
    from cunibs.placement.clearance import pose_clearances

    cohort = ctx.latest("placement_rest")
    if cohort is None:
        raise RuntimeError("run placement_rest first")
    sid = _subject(cohort)
    path = ctx.data.mesh(sid)
    subject = Subject.from_mesh(path)
    mesh = subject.mesh

    arrays: dict[str, np.ndarray] = {}
    values: dict = {"subject": sid, "target": TARGET, "coils": {}}
    for name in COILS:
        coil = Coil.load(name)
        (rest,) = _data.placements(subject, path, labels=(TARGET,), coil=coil)
        (rigid,) = _rigid(subject, path, [rest])
        clear = pose_clearances(subject.context, coil, np.stack([rest.matrix, rigid]))
        origin = rigid[:3, 3]
        e1, deep = deepest_direction(mesh, coil, rigid)
        e2 = -rigid[:3, 2]
        key = name.split("_", 1)[1].replace("-", "")
        arrays[f"{key}_skin"] = surface_section(mesh, SKIN_SURFACE, origin, e1, e2, RADIUS_MM)
        arrays[f"{key}_gm"] = surface_section(mesh, GM_SURFACE, origin, e1, e2, RADIUS_MM)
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
