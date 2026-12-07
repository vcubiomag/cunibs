"""Both codes and every recovery rule against the closed-form field in a layered sphere.

Backs the sphere results of both manuscripts: in the cuNIBS paper, the error of each code on the
finest mesh and their common first-order rate over the whole ball; in the recovery paper, the
error of each recovery rule over the inner shell on the finest mesh and the order of the element
field. The induced field of a coil outside a spherically symmetric conductor is known exactly
(Heller and van Hulsteyn 1992), so this is the one place a true error can be quoted rather than a
disagreement. The coil rests over the pole of a three-shell ball (brain, skull, scalp;
``_exact.ball_mesh``) refined over four levels, its casing 10 mm off the scalp.

Per level, cuNIBS is scored with each recovery rule at the default tolerance. SimNIBS solves the
same mesh and frame with its direct solver, so only its discretisation error is left. Errors are
volume-weighted relative L2 over the whole ball and over the inner shell, and a field's order is
the slope of its error against the mean edge length.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _exact, _fields, _measure, _run
from benchmarks._simnibs import mesh_arrays
from cunibs import RECOVERY_MODES as MODES

SUBDIVISIONS = (2, 3, 4, 5)
CLEARANCE_MM = 10.0


def _level(ctx: _run.Context, subdivisions: int, coil) -> dict:
    from cunibs import Placement, Subject

    radius = _exact.BALL_RADII_MM[-1]
    # The ball faces +y with its left at -x; the handle points anterior over the pole.
    fiducials = {"LPA": [-radius, 0.0, 0.0], "RPA": [radius, 0.0, 0.0]}
    subject = Subject(_exact.ball_mesh(subdivisions), fiducials=fiducials)
    mesh = subject.mesh
    nodes, tets, tags = mesh.nodes_mm, mesh.tet_nodes, mesh.tet_tags
    placement = subject.place(
        coil, Placement([0.0, 0.0, radius], 180.0, clearance_mm=CLEARANCE_MM)
    )
    frame = _data.frames(subject, [placement])[0]
    dipoles = coil.positions_m * 1e3 @ frame[:3, :3].T + frame[:3, 3]
    exact = _exact.induced_e(
        mesh.tet_barycenters_mm, dipoles, coil.moments @ frame[:3, :3].T, _data.DIDT
    )

    fields = {
        mode: subject.simulate(
            coil, placement, _data.DIDT, vectors=True, recovery=mode
        ).E.astype(np.float64)
        for mode in MODES
    }
    response = ctx.simnibs.call(
        "forward",
        {"coil": _data.COIL, "didt": _data.DIDT, "solver": "pardiso"},
        frames=frame[None],
        **mesh_arrays(mesh),
    )
    if response is not None:
        fields["simnibs"] = response[1]["E"][0].astype(np.float64)
    subject.free()

    vols = _fields.tet_volumes(nodes, tets)
    inner = tags == _exact.BALL_TAGS[0]
    regions = {"whole_ball": np.ones_like(inner), "inner_shell": inner}
    row = {
        "subdivisions": subdivisions,
        "h_mm": _exact.mean_edge_mm(nodes, tets),
        "n_tets": len(tets),
        "rel_l2": {
            region: {
                k: _fields.compare(f[m], exact[m], vols[m])["rel_l2"] for k, f in fields.items()
            }
            for region, m in regions.items()
        },
    }
    _measure.free_pools()
    return row


def run(ctx: _run.Context) -> dict:
    from cunibs import Coil

    coil = Coil.load(_data.COIL)
    rows = [_level(ctx, s, coil) for s in SUBDIVISIONS[: 3 if ctx.quick else None]]
    h = [r["h_mm"] for r in rows]
    return {
        "coil": _data.COIL,
        "levels": rows,
        # SimNIBS may have answered only some levels so far.
        "orders": {
            region: {
                k: {"order": _exact.order(h, [r["rel_l2"][region][k] for r in rows])["order"]}
                for k in fields
                if all(k in r["rel_l2"][region] for r in rows)
            }
            for region, fields in rows[0]["rel_l2"].items()
        },
    }
