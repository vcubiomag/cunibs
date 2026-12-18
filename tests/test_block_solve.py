"""Block-CG parity: a placement's field does not depend on the block it was solved in.

``simulate`` batches placements through ``solve_placements_block`` at ``MAX_BLOCK`` wide unless
memory runs short, so the lockstep k-RHS kernels and the RHS padding are what almost every caller
runs. Every width reaches the same arithmetic, so results across widths agree bitwise.
"""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from cunibs.fem import (
    MAX_BLOCK,
    compute_coil_transforms,
    solve_grounded,
    solve_placements_block,
)

pytestmark = pytest.mark.gpu

PARITY = 2e-5
DIDT = 1e6


def rel_l2(got, ref) -> float:
    got, ref = cp.asnumpy(got).astype(np.float64), cp.asnumpy(ref).astype(np.float64)
    denom = np.linalg.norm(ref)
    return float(np.linalg.norm(got - ref) / denom) if denom else float(np.linalg.norm(got))


def cube_sites(k: int):
    """``k`` distinct placements over the cube's top face, each with its own handle angle."""
    sites = []
    for i in range(k):
        angle = 2 * np.pi * i / max(k, 1)
        cx = 50.0 + 12.0 * np.cos(angle)
        cy = 50.0 + 12.0 * np.sin(angle)
        center = np.array([cx, cy, 100.0])
        handle = center + np.array([50.0 * np.cos(angle), 50.0 * np.sin(angle), 0.0])
        sites.append((center, handle, 4.0))
    return sites


@pytest.fixture(scope="session")
def patch_poses(patch_subject, patch_sites):
    """The rigid poses the patch's triples name."""
    from cunibs.placement import scalp_normal_poses

    centers, handles, distances = zip(*patch_sites, strict=True)
    return scalp_normal_poses(patch_subject, centers, handles, np.array(distances))


@pytest.fixture(scope="session")
def patch_sites(patch_mesh):
    """Eight well-separated scalp placements on the real patch."""
    centroids = patch_mesh.nodes_mm[patch_mesh.skin_tris].mean(axis=1)
    top = centroids[np.argsort(centroids[:, 2])[-400:]]
    picked = top[:: max(len(top) // 8, 1)][:8]
    return [
        (c, c + np.array([40.0 * np.cos(a), 40.0 * np.sin(a), 0.0]), 4.0)
        for c, a in zip(picked, np.linspace(0, 2 * np.pi, 8, endpoint=False), strict=False)
    ]


def block(ctx, coil, sites):
    centers, handles, distances = (np.array(a) for a in zip(*sites, strict=True))
    transforms = compute_coil_transforms(ctx, centers, handles, distances).get()
    return solve_placements_block(ctx, coil.positions_m, coil.moments, transforms, DIDT)


def test_a_zero_column_solves_to_zero_beside_a_live_one(cube_subject):
    """A zero right-hand side has the exact solution zero, and its column changes no other."""
    import cupy as cp

    solver = cube_subject.context.solver
    n = int(solver.idx.shape[0])
    stream = cp.cuda.get_current_stream().ptr
    b = cp.sin(cp.arange(n, dtype=cp.float64) * 0.5) + 2.0

    def solve(B):
        X = cp.empty_like(B)
        _, rels, iters = solver.pcg.solve_mixed_block(
            solver.precond, B, X, solver.tolerance, solver.max_iters, stream
        )
        return X, rels, iters

    alone, _, _ = solve(cp.ascontiguousarray(b[:, None]))
    mixed, rels, iters = solve(cp.ascontiguousarray(cp.stack([b, cp.zeros(n)], axis=1)))
    np.testing.assert_array_equal(cp.asnumpy(mixed[:, 0]), cp.asnumpy(alone[:, 0]))
    assert not bool(mixed[:, 1].any())
    assert rels[1] == 0.0
    assert iters[1] == 0


def test_block_k_above_max_raises(cube_subject, synthetic_coil):
    with pytest.raises(ValueError, match=f"MAX_BLOCK={MAX_BLOCK}"):
        block(cube_subject.context, synthetic_coil, cube_sites(MAX_BLOCK + 1))


@pytest.fixture
def magn(block_width):
    def run(subject, coil, placements, width):
        with block_width(width):
            return [
                r.magnE for r in subject.iter_simulate(coil, placements, DIDT, magnitude=True)
            ]

    return run


@pytest.mark.realmesh
@pytest.mark.parametrize("cut", [1, 2, 3, 5])
def test_batch_composition_does_not_change_results(
    patch_subject, d70_coil, patch_poses, cut, magn
):
    """Regrouping a sweep into different blocks must be bitwise invisible.

    The cuts are deliberately misaligned with the width. Splitting eight placements at four
    with a width of 4 rebuilds the same two chunks and so tests nothing; cutting at three
    puts placements 3..6 in a block that no chunk of the whole sweep contains, and leaves
    placement 7 alone in a block of one. This is what lets a caller batch however they like,
    or resume an interrupted sweep, without their numbers moving.
    """
    placements = patch_poses
    whole = magn(patch_subject, d70_coil, placements, 4)
    split = magn(patch_subject, d70_coil, placements[:cut], 4)
    split += magn(patch_subject, d70_coil, placements[cut:], 4)
    for i, (w, s) in enumerate(zip(whole, split, strict=True)):
        np.testing.assert_array_equal(s, w, err_msg=f"cut={cut}, placement {i}")


@pytest.mark.realmesh
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8])
def test_block_width_invariance(patch_subject, d70_coil, patch_poses, k, block_width):
    """The chunk width is a throughput and memory choice, never an accuracy one.

    Every compiled width shares one fp64 summation order and every column stops on its own
    residual, so the width cannot reach even the last bits. That is what lets a sweep narrow its
    chunks on a GPU short of memory without its numbers moving. The raw field is the one the
    block reconstruction writes, and the padded widths are in the list because a padded column
    bleeding into a live one would show up here first.
    """

    def sweep(width):
        with block_width(width):
            return list(
                patch_subject.iter_simulate(
                    d70_coil, patch_poses, DIDT, recovery="raw", magnitude=True, vectors=True,
                    potential=True,
                )
            )  # fmt: skip

    for i, (g, r) in enumerate(zip(sweep(k), sweep(1), strict=True)):
        for name in ("magnE", "E", "v"):
            np.testing.assert_array_equal(
                getattr(g, name), getattr(r, name), err_msg=f"width={k}, placement {i}, {name}"
            )
        assert (g.iterations, g.relative_residual) == (r.iterations, r.relative_residual), (
            f"width={k}, placement {i}"
        )


@pytest.mark.realmesh
def test_repeated_subjects_agree_bitwise(
    fresh_subject, patch_mesh, d70_coil, patch_poses, magn
):
    """The same mesh built into three subjects must give the same field.

    This is the end-to-end cover for stiffness assembly: an ULP of drift in a few percent of
    the nonzeros reaches |E| at ~1e-9 relative. Nothing about a placement changes between these
    runs, so nothing about its field may.
    """
    placements = patch_poses[:1]
    fields = [magn(fresh_subject(patch_mesh), d70_coil, placements, 8)[0] for _ in range(3)]
    for i, got in enumerate(fields[1:], 1):
        np.testing.assert_array_equal(got, fields[0], err_msg=f"subject {i}")


@pytest.mark.realmesh
def test_simulate_default_width_matches_serial(
    patch_subject, d70_coil, patch_poses, block_width
):
    """Through the public API: the default chunking agrees with one placement at a time."""
    placements = patch_poses * 2
    blocked = list(patch_subject.iter_simulate(d70_coil, placements, DIDT))
    with block_width(1):
        serialized = list(patch_subject.iter_simulate(d70_coil, placements, DIDT))
    assert len(blocked) == len(serialized) == len(placements)
    for b, s in zip(blocked, serialized, strict=True):
        assert b.iterations == s.iterations
        assert b.relative_residual == s.relative_residual
        assert b.peak_magnE() == s.peak_magnE()
        assert b.summary["focality_m3"] == s.summary["focality_m3"]
        assert b.summary["distribution"] == s.summary["distribution"]
        np.testing.assert_array_equal(b.peak_location_mm(), s.peak_location_mm())
        np.testing.assert_array_equal(b.center_of_gravity_mm(), s.center_of_gravity_mm())


def _solve_two(solver, cp, left, right):
    """Solve a k=2 block; returns its columns, the block's count, and each column's own."""
    b = cp.ascontiguousarray(cp.stack([left, right], axis=1))
    x = cp.empty_like(b)
    iters, _, col_iters = solver.pcg.solve_mixed_block(
        solver.precond,
        b,
        x,
        solver.tolerance,
        solver.max_iters,
        cp.cuda.get_current_stream().ptr,
    )
    return x, int(iters), [int(i) for i in col_iters]


@pytest.mark.realmesh
def test_a_column_stops_on_its_own_residual(cp, fresh_subject, patch_mesh):
    """Neither a column's answer nor its cost may depend on how fast its block-mates converge.

    A column carried past its own tolerance by a slower block-mate lands further inside the
    tolerance ball. That is over-convergence rather than error, but it makes the field a
    function of who else was in the batch, which a caller can neither control nor reproduce.

    Placements on the patch converge within an iteration of each other, so composition alone
    barely shows this. Two synthetic right-hand sides with different spectra can: the sine
    needs 12 iterations and the two-point source 10, and the extra steps move the fast column
    by ~1e-6, orders above anything the arithmetic contributes.
    """
    solver = fresh_subject(patch_mesh).context.solver
    n = int(solver.idx.shape[0])

    fast = cp.zeros(n, dtype=cp.float64)
    fast[n // 3] = 1.0
    fast[2 * n // 3] = -1.0
    slow = cp.sin(cp.arange(n, dtype=cp.float64) * (2 * np.pi / n))

    with_twin, twin_iters, twin_cols = _solve_two(solver, cp, fast, fast)
    with_slow, slow_iters, cols = _solve_two(solver, cp, fast, slow)
    assert slow_iters > twin_iters, "the companion must actually take longer"

    np.testing.assert_array_equal(cp.asnumpy(with_slow[:, 0]), cp.asnumpy(with_twin[:, 0]))
    assert twin_cols == [twin_iters, twin_iters]
    # The fast column is charged what it cost alone, and the block runs as long as its slowest.
    assert cols == [twin_iters, slow_iters]


def test_a_chunk_that_runs_out_of_memory_is_retried_narrower(
    cube_subject, synthetic_coil, cube_pose, monkeypatch
):
    """Running out of device memory halves the chunk and changes no result."""
    from cunibs import simulation

    placements = [cube_pose(*site) for site in cube_sites(8)]
    flags = {"magnitude": True, "vectors": True}
    reference = list(cube_subject.iter_simulate(synthetic_coil, placements, **flags))

    real = simulation.solve_placements_block
    widths = []

    def short_of_memory(ctx, pos, moment, transforms, didt, **kwargs):
        widths.append(len(transforms))
        if len(transforms) > 2:
            raise MemoryError("out of memory")
        return real(ctx, pos, moment, transforms, didt, **kwargs)

    monkeypatch.setattr(simulation, "solve_placements_block", short_of_memory)
    narrowed = list(cube_subject.iter_simulate(synthetic_coil, placements, **flags))
    assert widths[:3] == [MAX_BLOCK, MAX_BLOCK // 2, 2]
    assert set(widths[2:]) == {2}
    for got, want in zip(narrowed, reference, strict=True):
        np.testing.assert_array_equal(got.magnE, want.magnE)
        np.testing.assert_array_equal(got.E, want.E)


def test_running_out_of_memory_at_one_placement_still_raises(
    cube_subject, synthetic_coil, cube_pose, monkeypatch
):
    from cunibs import simulation

    def never(*_args, **_kwargs):
        raise MemoryError("out of memory")

    monkeypatch.setattr(simulation, "solve_placements_block", never)
    with pytest.raises(MemoryError):
        cube_subject.simulate(synthetic_coil, cube_pose(*cube_sites(1)[0]))


def test_a_native_allocation_failure_is_a_memory_error(
    cp, fresh_subject, cube_mesh, synthetic_coil, cube_pose
):
    """Out of memory is a MemoryError a caller can recover from, and leaves nothing behind."""
    from cuda.core import CUDAOutOfMemoryError

    from cunibs.solver import PcgAmgSolver

    subject = fresh_subject(cube_mesh)
    a = subject.context.solver.matrix()
    cp.get_default_memory_pool().free_all_blocks()
    # Take what the device has left, a shrinking piece at a time, straight from the driver.
    held = []
    piece = cp.cuda.runtime.memGetInfo()[0]
    while piece >= 1:
        try:
            held.append(cp.cuda.runtime.malloc(piece))
        except cp.cuda.runtime.CUDARuntimeError:
            piece //= 2
    try:
        with pytest.raises(MemoryError) as raised:
            PcgAmgSolver(a.indptr, a.indices, a.data, cp.cuda.get_current_stream().ptr)
        assert isinstance(raised.value, CUDAOutOfMemoryError)
        with pytest.raises(MemoryError):
            cp.empty(1 << 30, dtype=cp.uint8)
    finally:
        for ptr in held:
            cp.cuda.runtime.free(ptr)
    assert subject.simulate(synthetic_coil, cube_pose(*cube_sites(1)[0])).peak_magnE() > 0


@pytest.mark.realmesh
def test_unreachable_tolerance_raises(cp, fresh_subject, patch_mesh, d70_coil, patch_sites):
    """Reporting a converged solve that did not converge is the one outcome worse than raising.

    A merely tiny tolerance is not enough: the mixed solver reaches ~5e-17 relative residual on
    this system. Only a target of exactly zero is unreachable.
    """
    from cunibs.fem import SolverConvergenceError

    ctx = fresh_subject(patch_mesh).context
    b = cp.sin(cp.arange(ctx.n_nodes, dtype=cp.float64) * 0.5) + 2.0
    with pytest.raises(SolverConvergenceError) as excinfo:
        solve_grounded(ctx.solver, b, tolerance=0.0, max_iters=25)
    assert excinfo.value.relative_residual > 0.0
    assert excinfo.value.tolerance == 0.0
    assert excinfo.value.column is None, "there is no block to be a column of"

    sites = patch_sites[:4]
    block(ctx, d70_coil, sites)
    ctx.solver.tolerance = 0.0
    ctx.solver.max_iters = 25
    with pytest.raises(SolverConvergenceError) as excinfo:
        block(ctx, d70_coil, sites)
    assert excinfo.value.relative_residual > 0.0
    assert excinfo.value.tolerance == 0.0
    assert excinfo.value.column in range(len(sites)), "the failing column must be attributable"


@pytest.mark.realmesh
def test_another_hierarchy_reaches_the_same_field(
    cp, fresh_subject, patch_mesh, d70_coil, patch_sites
):
    """The preconditioner cannot move the fixed point: swapping the hierarchy changes the rate.

    The substitute is a hierarchy built from single pairwise passes rather than the composed
    pairs production uses, so on the patch it coarsens 9280 -> 2108 -> 519 where production goes
    straight to 505. Two coarsening levels against one over the same matrix: a different rate
    reaching the same answer. dense_rows=0 keeps the substitute coarsening past 2108. It also
    covers the multi-level recursion, which the patch's own hierarchy does not reach.
    """
    from cunibs.fem import solve_placement
    from cunibs.fem.solve import AggregationParams, build_native_vcycle

    ctx = fresh_subject(patch_mesh).context

    def solve():
        return solve_placement(
            ctx, d70_coil.positions_m, d70_coil.moments, *patch_sites[0], DIDT, vectors=False,
            potential=False,
        )  # fmt: skip

    reference = solve()
    a = ctx.solver.matrix()
    other = build_native_vcycle(
        a.indptr,
        a.indices,
        a.data.astype(cp.float32),
        AggregationParams(rounds=1, dense_rows=0),
    )
    assert other.n_levels() > ctx.solver.precond.n_levels() >= 1
    ctx.solver.precond = other

    swapped = solve()
    assert swapped["relative_residual"] <= ctx.solver.tolerance
    assert swapped["iterations"] != reference["iterations"]
    assert rel_l2(swapped["magnE"], reference["magnE"]) <= PARITY


@pytest.mark.realmesh
def test_a_block_solve_honours_its_own_tolerance(cp, fresh_subject, patch_mesh):
    """A solve must stop on its own tolerance whatever tolerance the solver last ran at.

    The iteration body is captured once and replayed, so anything it bakes in from one solve
    reaches the next, and ``build_reciprocity(tolerance=)`` shares the forward solver at any
    tolerance. Both orders matter: a loose capture replayed at a tight tolerance freezes columns
    the host still waits on and runs to max_iters, and a tight one replayed loose carries columns
    past their own crossing, which makes them depend on their block.
    """
    n = int(fresh_subject(patch_mesh).context.solver.idx.shape[0])
    b = cp.ascontiguousarray(
        cp.stack(
            [cp.sin(cp.arange(n, dtype=cp.float64) * 0.5) + 2.0, cp.cos(cp.arange(n) * 0.3)], 1
        )
    )
    stream = cp.cuda.get_current_stream().ptr

    def solve(solver, tol):
        x = cp.empty_like(b)
        iters, rels, _ = solver.pcg.solve_mixed_block(
            solver.precond, b, x, tol, solver.max_iters, stream
        )
        return x, int(iters), max(rels)

    for first, second in [(1e-3, 1e-9), (1e-9, 1e-3)]:
        shared = fresh_subject(patch_mesh).context.solver
        solve(shared, first)
        got, iters, rel = solve(shared, second)
        ref, ref_iters, _ = solve(fresh_subject(patch_mesh).context.solver, second)
        assert rel <= second, (
            f"after a solve at {first}, a solve at {second} ended at {rel:.2e}"
        )
        assert iters == ref_iters
        np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(ref))


@pytest.mark.realmesh
def test_retained_arrays_copied_behind_the_next_chunk_match_a_direct_copy(
    patch_subject, d70_coil, patch_poses
):
    """A multi-chunk sweep copies its arrays while the next chunk computes; nothing may differ."""
    placements = [*patch_poses, *patch_poses, patch_poses[0]]
    flags = {"magnitude": True, "vectors": True, "potential": True, "nodal": True}
    swept = list(patch_subject.iter_simulate(d70_coil, placements, 1e6, **flags))
    assert len(swept) == len(placements)
    for i, (placement, result) in enumerate(zip(placements, swept, strict=True)):
        alone = patch_subject.simulate(d70_coil, placement, 1e6, **flags)
        assert result.placement is placement
        for name in ("magnE", "E", "v", "E_slots"):
            np.testing.assert_array_equal(
                getattr(result, name), getattr(alone, name), err_msg=f"{name}, placement {i}"
            )


def test_block_solve_keeps_a_zero_column_with_a_zero_x0_at_zero(cp, refined_cube_subject):
    """A zero placement in a seeded sweep: its residual is exactly zero, and the first CG step of
    such a column would be 0/0."""
    solver = refined_cube_subject.context.solver
    n = solver.pcg.n
    stream = cp.cuda.get_current_stream().ptr
    b = np.zeros((n, 2))
    b[:, 1] = np.random.default_rng(0).standard_normal(n)
    x0 = cp.zeros((n, 2), dtype=cp.float64)

    x = cp.empty((n, 2), dtype=cp.float64)
    _, rels, col_iters = solver.pcg.solve_mixed_block(
        solver.precond, cp.asarray(b), x, 1e-6, 200, stream, x0
    )
    assert col_iters[0] == 0
    assert rels[0] == 0.0
    assert not bool(x[:, 0].any())

    alone = cp.empty((n, 1), dtype=cp.float64)
    solver.pcg.solve_mixed_block(
        solver.precond, cp.asarray(b[:, 1:]), alone, 1e-6, 200, stream, x0[:, 1:].copy()
    )
    np.testing.assert_array_equal(cp.asnumpy(x[:, 1]), cp.asnumpy(alone[:, 0]))


def test_block_solve_keeps_a_column_x0_already_solves_to_tolerance(cp, refined_cube_subject):
    """On a system of small magnitude its residual can square to zero in fp32, so stepping it
    would be 0/0. It is also what a sweep's warm start hands over when two poses coincide."""
    solver = refined_cube_subject.context.solver
    n = solver.pcg.n
    a = solver.matrix()
    stream = cp.cuda.get_current_stream().ptr
    b = 1e-10 * np.random.default_rng(0).standard_normal((n, 2))
    tight = cp.empty((n, 2), dtype=cp.float64)
    solver.pcg.solve_mixed_block(solver.precond, cp.asarray(b), tight, 1e-12, 200, stream)
    x0 = cp.asnumpy(tight)
    x0[:, 1] = 0.0

    x = cp.empty((n, 2), dtype=cp.float64)
    iters, rels, col_iters = solver.pcg.solve_mixed_block(
        solver.precond, cp.asarray(b), x, 1e-6, 200, stream, cp.asarray(x0)
    )
    true_rel = np.linalg.norm(b - cp.asnumpy(a @ x), axis=0) / np.linalg.norm(b, axis=0)
    assert col_iters[0] == 0 and 0 < col_iters[1] == iters < 200
    assert 0.0 < rels[0] <= 1e-11 and rels[0] == pytest.approx(true_rel[0], rel=1e-3)
    assert true_rel[1] <= 1e-6
    np.testing.assert_array_equal(cp.asnumpy(x[:, 0]), x0[:, 0])

    both = cp.empty((n, 2), dtype=cp.float64)
    iters, _, col_iters = solver.pcg.solve_mixed_block(
        solver.precond, cp.asarray(b), both, 1e-6, 200, stream, tight
    )
    assert iters == 0 and col_iters == [0, 0]
    np.testing.assert_array_equal(cp.asnumpy(both), cp.asnumpy(tight))


@pytest.mark.realmesh
def test_a_restart_is_a_warm_start_from_the_same_iterate(cp, fresh_subject, patch_mesh):
    """Below the fp32 stage a solve restarts from its fp64 residual, and that restart has to begin
    as a solve does. The deflation is a preconditioner only from its own start, and a stage begun
    without it stalled on a head mesh with degenerate elements.

    The two right-hand sides end their first stage at different iterations, so in the block each
    restarts while the other is mid-stage and must leave it alone.
    """
    solver = fresh_subject(patch_mesh).context.solver
    n = int(solver.idx.shape[0])
    b = np.zeros((n, 2))
    b[n // 3, 0] = 1.0
    b[2 * n // 3, 0] = -1.0
    b[:, 1] = np.sin(np.arange(n) * (2 * np.pi / n))
    stream = cp.cuda.get_current_stream().ptr

    def solve(columns, tolerance, x0=None):
        rhs = cp.asarray(np.ascontiguousarray(b[:, columns]))
        x = cp.empty_like(rhs)
        _, rels, col_iters = solver.pcg.solve_mixed_block(
            solver.precond, rhs, x, tolerance, solver.max_iters, stream, x0
        )
        return x, rels, col_iters

    block, _, block_iters = solve([0, 1], 1e-11)
    stage_ends = []
    for c in range(2):
        staged, rels, staged_iters = solve([c], 1e-11)
        assert rels[0] <= 1e-11
        first, _, first_iters = solve([c], 1e-6)
        resumed, _, resumed_iters = solve([c], 1e-11, first)
        assert staged_iters[0] == first_iters[0] + resumed_iters[0]
        np.testing.assert_array_equal(cp.asnumpy(staged), cp.asnumpy(resumed))
        assert block_iters[c] == staged_iters[0]
        np.testing.assert_array_equal(cp.asnumpy(block[:, c]), cp.asnumpy(staged[:, 0]))
        stage_ends.append(first_iters[0])
    assert stage_ends[0] != stage_ends[1], "the columns must restart at different iterations"
