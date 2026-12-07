"""What the default solver tolerance leaves in the field, against a solve to 1e-12.

Backs the solver paragraph of the cuNIBS paper's appendix and the recovery paper's statement of
the same difference.

The raw gray-matter field of the reference subject at C3 is solved at the default tolerance and
at 1e-12, and the two are compared by their volume-weighted relative L2 difference.
"""

from __future__ import annotations

from benchmarks import _data, _fields, _run

REFERENCE = 1e-12


def run(ctx: _run.Context) -> dict:
    import cupy as cp

    from cunibs import Coil

    sid, path, subject = _data.reference(ctx)
    coil = Coil.load(_data.COIL)
    (placement,) = _data.placements(subject, path, labels=("C3",))
    solver = subject.context.solver
    mesh = subject.mesh
    gm = mesh.tet_tags == _data.GRAY_MATTER
    vols = _fields.tet_volumes(mesh.nodes_mm, mesh.tet_nodes)[gm]

    def solve(tolerance: float):
        # The tolerance is not a public setting.
        solver.tolerance = tolerance
        return cp.asnumpy(_data.solve(subject.context, coil, [placement])[0]["E"])[gm]

    default = solver.tolerance
    e = solve(default)
    e_ref = solve(REFERENCE)
    solver.tolerance = default
    subject.free()
    return {
        "subject": sid,
        "target": "C3",
        "coil": _data.COIL,
        "default": {
            "tolerance": default,
            "rel_l2": _fields.compare(e, e_ref, vols)["rel_l2"],
        },
        "reference": {"tolerance": REFERENCE},
    }
