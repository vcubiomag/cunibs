"""What the default solver tolerance leaves in the field, against a solve to 1e-12.

Backs the solver paragraph of the cuNIBS paper's appendix and the recovery paper's statement of
the same difference.

The raw gray-matter field of the reference subject at C3 is solved at the default tolerance and
at 1e-12, and the two are compared by their volume-weighted relative L2 difference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp

from benchmarks import _data, _fields, _run

if TYPE_CHECKING:
    import numpy as np

REFERENCE = 1e-12


def run(ctx: _run.Context) -> dict:
    sid, subject = _data.reference(ctx)
    coil = _data.load_coil()
    placements = _data.placements(subject, labels=("C3",))
    mesh = subject.mesh
    gm = mesh.tet_tags == _data.GRAY_MATTER
    vols = _fields.tet_volumes(mesh.nodes_mm, mesh.tet_nodes)[gm]

    def solve() -> np.ndarray:
        (result,) = _data.solve(subject.context, coil, placements)
        return cp.asnumpy(result["E"])[gm]

    e = solve()
    with _data.solving_to(subject, REFERENCE):
        e_ref = solve()
    return {
        "subject": sid,
        "target": "C3",
        "coil": _data.COIL,
        "default": {
            "tolerance": subject.context.solver.tolerance,
            "rel_l2": _fields.compare(e, e_ref, vols)["rel_l2"],
        },
        "reference": {"tolerance": REFERENCE},
    }
