"""Whether the solver and the affine conductivity update hold with anisotropic white matter.

Backs the anisotropic white-matter paragraph of the cuNIBS solver appendix and the limitation
statement that rests on it: anisotropic white-matter tensors enter the element matrices without
changing the solver or the affine conductivity sampling. cuNIBS itself
assigns one isotropic conductivity per tissue; this stage builds the anisotropic stiffness matrix
outside the library and hands it to the library's grounded mixed-precision solver.

On the reference head, each white-matter element gets a volume-normalized tensor: eigenvalues
``sigma * (r**(2/3), r**(-1/3), r**(-1/3))``, whose geometric mean is the isotropic ``sigma``, as
in SimNIBS's volume-normalized mode. Fiber directions are either one fixed direction for every
element or drawn at random per element, which is far rougher than a diffusion tensor field and so
the harder case for the multigrid hierarchy. For each anisotropy ratio ``r`` and both direction
fields this records:

- how far each row of the stiffness matrix is from summing to zero, which is what the solver's
  difference-form operator assumes;
- the iterations and the relative residual of the production solve, the residual recomputed here
  in float64;
- how far the matrix assembled at a white-matter scale ``s`` departs from ``K_base + s * K_wm``
  built from the unit-scale tensor, which is the affine form the conductivity sampling uses.

The isotropic case (``r = 1``) is checked against the library's own forward solve of the same
placement, which validates the stiffness and load assembled here.
"""

from __future__ import annotations

import numpy as np

from benchmarks import _data, _run

WHITE_MATTER = 1
RATIOS = (1.0, 2.0, 5.0, 10.0)
AFFINE_SCALES = (0.1, 0.4)
SEED = 20261202


def _directions(n: int, mode: str):
    import cupy as cp

    if mode == "fixed":
        d = cp.zeros((n, 3))
        d[:, 0] = 1.0
        return d
    rng = cp.random.default_rng(SEED)
    d = rng.standard_normal((n, 3))
    return d / cp.linalg.norm(d, axis=1, keepdims=True)


def _tensors(cond, tags, ratio: float, directions, wm_scale: float | None = None):
    """Per-element conductivity tensors (n, 3, 3); ``wm_scale`` replaces the white-matter sigma."""
    import cupy as cp

    n = int(cond.shape[0])
    sigma = cond.copy()
    wm = tags == WHITE_MATTER
    if wm_scale is not None:
        sigma[wm] = wm_scale
    t = sigma[:, None, None] * cp.eye(3)[None]
    d = directions[wm]
    along, across = ratio ** (2.0 / 3.0), ratio ** (-1.0 / 3.0)
    shape = across * cp.eye(3)[None] + (along - across) * d[:, :, None] * d[:, None, :]
    t[wm] = sigma[wm][:, None, None] * shape
    assert t.shape == (n, 3, 3)
    return t


def _stiffness(g, vols, tensors, tet_nodes, n_nodes: int):
    """K_ab = sum_e V_e g_a . (T_e g_b), summed in float64."""
    import cupy as cp
    import cupyx.scipy.sparse as csp

    tg = cp.einsum("eij,ebj->ebi", tensors, g)
    ke = vols[:, None, None] * cp.einsum("eai,ebi->eab", g, tg)
    rows = cp.repeat(tet_nodes, 4, axis=1).ravel()
    cols = cp.tile(tet_nodes, (1, 4)).ravel()
    k = csp.coo_matrix((ke.ravel(), (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    k.sum_duplicates()
    return k


def _nodal_dadt(nodes_mm, coil, frame: np.ndarray):
    """dA/dt at every node in V/m, by direct summation over the coil's dipoles in float64."""
    import cupy as cp

    from cunibs.fem.placement import MU0_OVER_4PI

    pos = cp.asarray((coil.positions_m * 1e3 @ frame[:3, :3].T + frame[:3, 3]) * 1e-3)
    mom = cp.asarray(coil.moments @ frame[:3, :3].T)
    r = nodes_mm * 1e-3
    out = cp.zeros_like(r)
    for lo in range(0, int(pos.shape[0]), 32):
        d = r[:, None, :] - pos[None, lo : lo + 32, :]
        inv3 = cp.linalg.norm(d, axis=2) ** -3
        out += (cp.cross(mom[None, lo : lo + 32, :], d) * inv3[:, :, None]).sum(axis=1)
    return MU0_OVER_4PI * _data.DIDT * out


def _load(g, vols, tensors, tet_nodes, nodal_dadt, n_nodes: int):
    """b_a = -sum_e V_e (T_e dA/dt_e) . g_a, with the element source the mean of its nodes."""
    import cupy as cp

    elem = nodal_dadt[tet_nodes].mean(axis=1)
    td = cp.einsum("eij,ej->ei", tensors, elem)
    contrib = -vols[:, None] * cp.einsum("eai,ei->ea", g, td)
    b = cp.zeros(n_nodes)
    cp.add.at(b, tet_nodes.ravel(), contrib.ravel())
    return b


def _max_abs(m) -> float:
    import cupy as cp

    m.sum_duplicates()
    return float(cp.abs(m.data).max()) if m.nnz else 0.0


def _field(v, g, tet_nodes, nodal_dadt):
    import cupy as cp

    grad = cp.einsum("ea,eai->ei", v[tet_nodes], g)
    return -grad - nodal_dadt[tet_nodes].mean(axis=1)


def run(ctx: _run.Context) -> dict:
    import cupy as cp

    from cunibs import Coil
    from cunibs.fem.assembly import conductivity_per_tet, gradient_operator
    from cunibs.fem.solve import ground_node_of, prepare_grounded_solver, solve_grounded

    sid, path, subject = _data.reference(ctx)
    coil = Coil.load(_data.COIL)
    labels = _data.TARGETS[:1] if ctx.quick else _data.TARGETS
    poses = _data.placements(subject, path, labels=labels)
    sc = subject.context
    nodes, tets, tags, n = sc.nodes_mm, sc.tet_nodes, sc.tet_tags, sc.n_nodes
    g, vols = gradient_operator(nodes, tets)
    cond = conductivity_per_tet(tags)
    ground = ground_node_of(nodes)
    gm = tags == 2

    checks = []
    for mode in ("fixed", "random"):
        directions = _directions(int(tags.shape[0]), mode)
        for ratio in RATIOS if mode == "random" else RATIOS[1:]:
            tensors = _tensors(cond, tags, ratio, directions)
            k = _stiffness(g, vols, tensors, tets, n)
            row_sum = cp.abs(k @ cp.ones(n))
            row_sum[ground] = 0.0
            solver = prepare_grounded_solver(k, ground)

            # The affine form: assembled at a white-matter scale against base plus scale times
            # the unit-scale white-matter term.
            base = _stiffness(g, vols, _tensors(cond, tags, ratio, directions, 0.0), tets, n)
            unit = (
                _stiffness(g, vols, _tensors(cond, tags, ratio, directions, 1.0), tets, n)
                - base
            )
            affine = []
            for s in AFFINE_SCALES:
                direct = _stiffness(
                    g, vols, _tensors(cond, tags, ratio, directions, s), tets, n
                )
                gap = direct - (base + s * unit)
                affine.append(_max_abs(gap) / _max_abs(direct))

            for label, pose in zip(labels, poses, strict=True):
                dadt = _nodal_dadt(nodes, coil, pose.matrix)
                b = _load(g, vols, tensors, tets, dadt, n)
                v, telemetry = solve_grounded(solver, b)
                keep = solver.idx
                residual = float(cp.linalg.norm((b - k @ v)[keep]) / cp.linalg.norm(b[keep]))
                case = {
                    "directions": mode,
                    "ratio": ratio,
                    "target": label,
                    "iterations": telemetry.iterations,
                    "recomputed_residual": residual,
                    "max_row_sum_over_diag": float(row_sum.max() / cp.abs(k.diagonal()).max()),
                    "affine_gap": affine,
                }
                e = _field(v, g, tets, dadt)
                if ratio == 1.0:
                    ref = subject.simulate(
                        coil, pose, _data.DIDT, magnitude=True, vectors=True, recovery="raw"
                    )
                    assert np.array_equal(ref.tet_tags, cp.asnumpy(tags))
                    lib = cp.asarray(ref.E)[gm]
                    ours = e[gm]
                    case["rdm_vs_library"] = float(
                        cp.linalg.norm(ours / cp.linalg.norm(ours) - lib / cp.linalg.norm(lib))
                    )
                checks.append(case)
                print(
                    f"{mode} r={ratio:g} {label}: {telemetry.iterations} iterations, "
                    f"residual {residual:.2e}",
                    flush=True,
                )
            del solver, k

    isotropic = [c for c in checks if c["ratio"] == 1.0]
    anisotropic = [c["iterations"] for c in checks if c["ratio"] != 1.0]
    return {
        "subject": sid,
        "coil": _data.COIL,
        "ratios": list(RATIOS),
        "affine_scales": list(AFFINE_SCALES),
        "isotropic_iterations": {c["target"]: c["iterations"] for c in isotropic},
        "anisotropic_iterations": {"min": min(anisotropic), "max": max(anisotropic)},
        "max_rdm_vs_library": max(c["rdm_vs_library"] for c in isotropic),
        "max_recomputed_residual": max(c["recomputed_residual"] for c in checks),
        "max_row_sum_over_diag": max(c["max_row_sum_over_diag"] for c in checks),
        "max_affine_gap": max(max(c["affine_gap"]) for c in checks),
        "cases": checks,
    }
