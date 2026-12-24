"""ADM reciprocity backend, checked against forward solves, and the placement optimizer.

A coil's dipoles summed through the target's adjoint must give what a forward solve of the same
placement gives at the target, so the tests need no external oracle.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.fixture
def coil(figure8_coil):
    return figure8_coil


CENTER = [50.0, 50.0, 100.0]
HANDLE = [50.0, 150.0, 100.0]
DIST = 4.0
DIDT = 1e6


def _pose(subject, center, handle, distance=DIST):
    """The coil held along the scalp normal at ``center``, its origin ``distance`` out."""
    from cunibs.placement import scalp_normal_poses

    return scalp_normal_poses(subject, [center], [handle], distance)[0]


def _forward(cube_mesh, coil):
    """A forward solve on the cube: its context, the coil's frame, the element where the field
    peaks and ``E`` there."""
    import cupy as cp

    from cunibs.fem import build_context, solve_placement
    from cunibs.fem.placement import compute_coil_transform

    ctx = build_context(cube_mesh)
    res = solve_placement(ctx, coil.positions_m, coil.moments, CENTER, HANDLE, DIST, DIDT)
    elem = int(cp.argmax(res["magnE"]))
    frame = compute_coil_transform(ctx, CENTER, HANDLE, DIST)
    return ctx, frame, elem, cp.asnumpy(res["E"][elem]).astype(np.float64)


def test_reciprocity_matches_forward_directional(cp, cube_mesh, coil):
    """The functional of a direction equals the forward solve's component along it."""
    from cunibs.adm import Target, build_reciprocity, evaluate_frames, resolve_target

    ctx, frame, elem, field = _forward(cube_mesh, coil)
    point = cp.asnumpy(ctx.tet_barycenters_mm[elem])
    for direction in ([1, 0, 0], [0, 0, 1], [0.3, -0.7, 0.6]):
        roi = resolve_target(ctx, Target(point, direction))
        assert int(roi.elem_idx[0]) == elem
        e = evaluate_frames(build_reciprocity(ctx, roi), coil, frame, DIDT)
        assert e.shape == (1, 1)
        along = field @ np.asarray(direction, float) / np.linalg.norm(direction)
        assert e[0, 0] == pytest.approx(along, abs=1e-4 * np.linalg.norm(field))


def test_reciprocity_magnitude(cp, cube_mesh, coil):
    """Magnitude mode: three adjoint solves reconstruct the full target E-vector."""
    from cunibs.adm import Target, build_reciprocity, evaluate_frames

    ctx, frame, elem, field = _forward(cube_mesh, coil)
    recip = build_reciprocity(ctx, Target(cp.asnumpy(ctx.tet_barycenters_mm[elem])))
    assert recip.magnitude and recip.n_directions == 3
    e = evaluate_frames(recip, coil, frame, DIDT)[0]
    np.testing.assert_allclose(e, field, rtol=0, atol=1e-4 * np.linalg.norm(field))


def test_optimize_consistent_with_forward(cp, cube_mesh, coil):
    """The optimizer's reported optimum matches a forward solve at that placement."""
    from cunibs import adm
    from cunibs.adm.target import Target
    from cunibs.fem import build_context, solve_placement
    from cunibs.fem.placement import compute_coil_transform

    ctx = build_context(cube_mesh)
    res0 = solve_placement(ctx, coil.positions_m, coil.moments, CENTER, HANDLE, DIST, DIDT)
    tgt_elm = int(cp.argmax(res0["magnE"]))
    tgt_pt = cp.asnumpy(ctx.tet_barycenters_mm[tgt_elm])

    tf = compute_coil_transform(ctx, CENTER, HANDLE, DIST)
    x0, y0 = cp.asnumpy(tf[:3, 0]), cp.asnumpy(tf[:3, 1])
    centers = np.array(
        [CENTER + dx * x0 + dy * y0 for dx in (-10, 0, 10) for dy in (-10, 0, 10)]
    )

    result = adm.optimize(ctx, coil, Target(tgt_pt, region="gray_matter"), centers)
    fwd = solve_placement(
        ctx,
        coil.positions_m,
        coil.moments,
        result.best_center_mm,
        result.best_handle_mm,
        DIST,
        DIDT,
    )
    fwd_mag = float(cp.linalg.norm(fwd["E"][tgt_elm]))
    assert result.best_objective == pytest.approx(fwd_mag, rel=5e-3, abs=5e-3)


def test_directional_optimum_matches_a_brute_angle_sweep(cube_subject, coil):
    """A directional objective is signed, so the optimum is the largest E·ê, not the largest |E·ê|."""
    from cunibs.adm import build_reciprocity, evaluate, optimize_placement
    from cunibs.adm.target import Target

    center = np.array([[50.0, 50.0, 100.0]])
    recip = build_reciprocity(cube_subject, Target([50, 50, 60], [1, 0, 0]))
    result = optimize_placement(recip, coil, center, n_samples=17)

    proj = result.best_center_mm
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    sweep = [
        _pose(cube_subject, proj, proj + [50 * np.cos(a), 50 * np.sin(a), 0.0]) for a in angles
    ]
    brute = evaluate(recip, coil, sweep, DIDT)[:, 0]

    assert brute.min() < 0.0 < brute.max()
    assert result.best_objective == pytest.approx(float(brute.max()), rel=5e-3)
    np.testing.assert_allclose(
        evaluate(recip, coil, result.best_pose, DIDT), result.best_E, rtol=1e-12
    )


def test_resolve_target_empty_region_raises(cube_subject):
    """The cube is gray matter only, so any other region has no elements."""
    from cunibs.adm.target import Target, resolve_target

    with pytest.raises(ValueError, match="contains no elements"):
        resolve_target(cube_subject.context, Target([50, 50, 50], region="white_matter"))


def test_resolve_target_radius_zero_picks_nearest(cp, cube_subject):
    from cunibs.adm.target import Target, resolve_target

    point = np.array([10.0, 10.0, 10.0])
    rt = resolve_target(cube_subject.context, Target(point, radius_mm=0.0))
    barys = cube_subject.mesh.tet_barycenters_mm
    expected = int(np.argmin(np.linalg.norm(barys - point, axis=1)))
    assert cp.asnumpy(rt.elem_idx).tolist() == [expected]
    np.testing.assert_array_equal(cp.asnumpy(rt.weights), [1.0])


def test_resolve_target_weights_are_volume_fractions(cp, cube_subject):
    from cunibs.adm.target import Target, resolve_target

    ctx = cube_subject.context
    rt = resolve_target(ctx, Target([50, 50, 50], radius_mm=60.0))
    idx = cp.asnumpy(rt.elem_idx)
    assert idx.size > 1

    vols = cp.asnumpy(ctx.vols).astype(np.float64)[idx]
    np.testing.assert_allclose(cp.asnumpy(rt.weights), vols / vols.sum(), rtol=1e-14)
    assert float(rt.weights.sum()) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        cp.asnumpy(rt.barycenter_mm),
        cp.asnumpy(rt.weights) @ cube_subject.mesh.tet_barycenters_mm[idx],
        rtol=1e-12,
    )


def test_resolve_target_tiny_radius_falls_back_to_nearest(cp, cube_subject):
    """A ball containing no barycentre degrades to the nearest element(s).

    The cube's six tetrahedra are images of each other under its symmetry group, so a point on
    any symmetry element ties several of them: the main diagonal ties all six, and ``[1e4,0,0]``
    still ties two across the y=z mirror. This point lies on no symmetry element.
    """
    from cunibs.adm.target import Target, resolve_target

    point = np.array([1e4, 3e3, -7e3])
    with pytest.warns(UserWarning, match="outside gray_matter"):
        rt = resolve_target(cube_subject.context, Target(point, radius_mm=1e-6))
    barys = cube_subject.mesh.tet_barycenters_mm
    expected = int(np.argmin(np.linalg.norm(barys - point, axis=1)))
    assert cp.asnumpy(rt.elem_idx).tolist() == [expected]
    assert float(rt.weights.sum()) == pytest.approx(1.0, abs=1e-12)


def test_resolve_target_reports_how_far_outside_the_region_it_landed(cube_subject):
    """Inside the cube the offset is zero although every barycentre is tens of mm away."""
    import warnings

    from cunibs.adm.target import Target, resolve_target

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = resolve_target(cube_subject.context, Target([50, 50, 50]))
    assert inside.offset_mm == 0.0
    with pytest.warns(UserWarning, match="outside gray_matter"):
        outside = resolve_target(cube_subject.context, Target([50, 50, 400]))
    assert outside.offset_mm > 200.0


def test_a_resolved_target_is_accepted_wherever_a_target_is(cube_subject, coil):
    from cunibs.adm import build_reciprocity, evaluate
    from cunibs.adm.target import Target

    pl = _pose(cube_subject, [50, 50, 100], [50, 150, 100])
    by_target = build_reciprocity(cube_subject.context, Target([50, 50, 60]))
    by_roi = build_reciprocity(cube_subject.context, cube_subject.roi([50, 50, 60]))
    np.testing.assert_array_equal(
        evaluate(by_roi, coil, pl, DIDT), evaluate(by_target, coil, pl, DIDT)
    )


def test_target_direction_is_normalized():
    from cunibs.adm.target import Target

    given = np.array([0.0, 0.0, -7.5])
    t = Target([0, 0, 0], given)
    np.testing.assert_allclose(t.direction, [0.0, 0.0, -1.0])
    assert not np.shares_memory(t.direction, given)


def test_target_zero_direction_raises():
    from cunibs.adm.target import Target

    with pytest.raises(ValueError, match="non-zero"):
        Target([0, 0, 0], [0.0, 0.0, 0.0])


def test_optimize_rejects_bad_sampling(cube_subject, coil):
    from cunibs import adm
    from cunibs.adm.target import Target

    center = np.array([[50.0, 50.0, 100.0]])
    with pytest.raises(ValueError, match="odd"):
        adm.optimize(cube_subject, coil, Target([50, 50, 60]), center, n_samples=8)
    with pytest.raises(ValueError, match="resolution"):
        adm.optimize(cube_subject, coil, Target([50, 50, 60]), center, resolution=4)


@pytest.fixture
def cube_reciprocity(cube_subject):
    from cunibs.adm import Target, build_reciprocity

    return build_reciprocity(cube_subject, Target([50, 50, 60]))


def test_evaluate_of_no_poses_is_no_rows(cube_reciprocity, coil):
    from cunibs.adm import evaluate

    assert evaluate(cube_reciprocity, coil, [], DIDT).shape == (0, 3)


def test_optimize_placement_needs_a_scalp_position(cube_reciprocity, coil):
    from cunibs.adm import optimize_placement

    with pytest.raises(ValueError, match="at least one scalp position"):
        optimize_placement(cube_reciprocity, coil, np.zeros((0, 3)))
    with pytest.raises(ValueError, match="must be finite"):
        optimize_placement(cube_reciprocity, coil, [[50.0, np.nan, 100.0]])


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"directions": (0, 3)}, r"directions must be \(1, 3\) or \(3, 3\), got \(0, 3\)"),
        ({"directions": (2, 3)}, r"directions must be \(1, 3\) or \(3, 3\), got \(2, 3\)"),
        ({"elem_idx": 0}, "at least one element"),
    ],
    ids=["no-directions", "two-directions", "no-elements"],
)
def test_a_hand_built_target_no_solve_can_take_is_refused(cp, cube_subject, change, problem):
    import dataclasses

    from cunibs.adm import build_reciprocity

    roi = cube_subject.roi([50, 50, 60])
    if "directions" in change:
        broken = dataclasses.replace(roi, directions=cp.ones(change["directions"]))
    else:
        broken = dataclasses.replace(roi, elem_idx=roi.elem_idx[:0], weights=roi.weights[:0])
    with pytest.raises(ValueError, match=problem):
        build_reciprocity(cube_subject, broken)


def test_evaluate_batched_matches_single(cube_reciprocity, coil):
    from cunibs.adm import evaluate

    ctx = cube_reciprocity.ctx
    pls = [
        _pose(ctx, [50, 50, 100], [50, 150, 100]),
        _pose(ctx, [45, 55, 100], [90, 150, 100]),
        _pose(ctx, [55, 45, 100], [10, 150, 100], 6.0),
    ]
    batched = evaluate(cube_reciprocity, coil, pls, DIDT)
    assert batched.shape == (3, 3)
    for i, pl in enumerate(pls):
        np.testing.assert_array_equal(batched[i], evaluate(cube_reciprocity, coil, pl, DIDT))


def test_evaluate_frames_matches_the_pose_path(cp, cube_reciprocity, coil):
    """A raw frame must give what the same frame as a CoilPose gives."""
    from cunibs.adm import evaluate, evaluate_frames

    ctx = cube_reciprocity.ctx
    pls = [
        _pose(ctx, [50, 50, 100], [50, 150, 100]),
        _pose(ctx, [45, 55, 100], [90, 150, 100]),
        _pose(ctx, [55, 45, 100], [10, 150, 100], 6.0),
    ]
    frames = cp.asarray(np.stack([pl.matrix for pl in pls]))
    np.testing.assert_array_equal(
        evaluate_frames(cube_reciprocity, coil, frames, DIDT),
        evaluate(cube_reciprocity, coil, pls, DIDT),
    )


def test_evaluate_frames_ignores_the_scalp(cp, cube_reciprocity, coil):
    """The frame is used as given: translating it must move the coil, not re-project it."""
    from cunibs.adm import evaluate_frames

    base = cp.eye(4, dtype=cp.float64)[None]
    base[0, :3, 3] = cp.asarray([50.0, 50.0, 100.0])
    lifted = base.copy()
    lifted[0, 2, 3] += 6.0

    near = evaluate_frames(cube_reciprocity, coil, base, DIDT)
    far = evaluate_frames(cube_reciprocity, coil, lifted, DIDT)
    assert np.linalg.norm(far) < np.linalg.norm(near)


def test_a_target_compares_by_identity():
    from cunibs.adm import Target

    one = Target([1.0, 2.0, 3.0])
    assert one != Target([1.0, 2.0, 3.0])
    assert len({one, Target([1.0, 2.0, 3.0])}) == 2


def test_evaluate_is_linear_in_didt(cube_reciprocity, coil):
    from cunibs.adm import evaluate

    pl = _pose(cube_reciprocity.ctx, [50, 50, 100], [50, 150, 100])
    one = evaluate(cube_reciprocity, coil, pl, 1e6)
    two = evaluate(cube_reciprocity, coil, pl, 2e6)
    np.testing.assert_allclose(two, 2.0 * one, rtol=1e-9)


def test_optimize_result_fields_consistent(cube_subject, coil):
    from cunibs import adm
    from cunibs.adm.target import Target

    ctx = cube_subject.context
    centers = np.array(
        [[50.0 + dx, 50.0 + dy, 100.0] for dx in (-8, 0, 8) for dy in (-8, 0, 8)]
    )
    result = adm.optimize(ctx, coil, Target([50, 50, 60]), centers)

    objectives = result.center_objective
    assert isinstance(objectives, np.ndarray)
    assert isinstance(result.centers_mm, np.ndarray)
    assert objectives.shape == (len(centers),)
    assert result.best_objective == pytest.approx(float(objectives.max()), rel=1e-9)
    assert np.linalg.norm(result.best_handle_mm - result.best_center_mm) == pytest.approx(50.0)

    best = result.best_pose
    assert np.linalg.norm(best.center_mm - result.best_center_mm) == pytest.approx(4.0)
    y = (result.best_handle_mm - result.best_center_mm) / 50.0
    np.testing.assert_allclose(best.rotation[:, 1], y, atol=1e-12)


@pytest.fixture(scope="session")
def patch_target(patch_mesh):
    """A gray-matter point a little below the vertex, well inside the crop."""
    gm = patch_mesh.tet_barycenters_mm[patch_mesh.tet_tags == 2]
    return gm[np.argmax(gm[:, 2])] - np.array([0.0, 0.0, 4.0])


@pytest.fixture(scope="session")
def patch_reciprocity(patch_subject, patch_target):
    from cunibs.adm import Target, build_reciprocity

    return build_reciprocity(patch_subject, Target(patch_target))


@pytest.mark.realmesh
def test_reciprocity_matches_forward_on_patch(
    cp, patch_subject, patch_target, d70_coil, patch_placement, patch_top_mm
):
    """The adjoint functional against E from a forward solve, on multi-tissue geometry.

    The σ-weighted adjoint node weights only really matter once conductivity varies between
    elements, which the single-tissue cube cannot express. The adjoint is solved well past the
    default tolerance, so that what is compared is the weights and not where the solver stopped.
    """
    from cunibs.adm import Target, build_reciprocity, evaluate
    from cunibs.fem import solve_placement

    res = solve_placement(
        patch_subject.context,
        d70_coil.positions_m,
        d70_coil.moments,
        patch_top_mm,
        patch_top_mm + np.array([0.0, 50.0, 0.0]),
        DIST,
        DIDT,
    )
    recip = build_reciprocity(patch_subject, Target(patch_target), tolerance=1e-7)
    expected = cp.asnumpy(res["E"][int(recip.target.elem_idx[0])]).astype(np.float64)
    got = evaluate(recip, d70_coil, patch_placement, DIDT)
    assert np.linalg.norm(got - expected) <= 5e-5 * float(res["magnE"].max())


@pytest.mark.realmesh
def test_a_near_dipole_pair_matches_direct_summation(cp, patch_reciprocity, patch_top_mm):
    """An opposed pair of dipoles within 1 mm of a scalp node, against every source in turn.

    The pair cancels the smooth far field, as an auxiliary-dipole coil's do, so what is left is
    mostly the near field; the error is taken against one dipole's own.
    """
    from cunibs.adm import evaluate_frames
    from cunibs.coil import Coil

    tree = patch_reciprocity.tree
    source = patch_reciprocity.records[: len(tree.src)].astype(cp.float64)
    weights = source[:, 3:12].reshape(-1, 3, 3)

    def direct(coil, frame):
        p = coil.positions_m * 1e3 + frame[:3, 3] - tree.center_mm
        d = cp.asarray(p)[:, None] - source[None, :, :3]
        g = d / (cp.linalg.norm(d, axis=2) ** 3)[..., None]
        q = cp.cross(weights[None], g[:, :, None, :]).sum(1)
        return 0.1 * DIDT * cp.einsum("jk,jdk->d", cp.asarray(coil.moments), q).get()

    pair = Coil(
        np.array([[-1e-3, 0.0, 0.0], [1e-3, 0.0, 0.0]]),
        np.array([[0.6, -0.3, 0.74], [-0.6, 0.3, -0.74]]),
    )
    one = Coil(pair.positions_m[:1], pair.moments[:1])
    offsets = [(dx, dy, h) for dx in (-0.7, 0.0, 0.9) for dy in (-0.4, 0.5) for h in (0.6, 1.0)]
    frames = np.repeat(np.eye(4)[None], len(offsets), axis=0)
    frames[:, :3, 3] = patch_top_mm + np.asarray(offsets)
    got = evaluate_frames(patch_reciprocity, pair, frames, DIDT)
    for frame, e in zip(frames, got, strict=True):
        error = np.linalg.norm(e - direct(pair, frame))
        assert error <= 1e-3 * np.linalg.norm(direct(one, frame))


@pytest.mark.realmesh
def test_optimize_matches_brute_force_on_patch(
    patch_subject, patch_reciprocity, d70_coil, patch_top_mm
):
    """The closed-form rotation optimum against a 360-angle brute-force sweep on real scalp."""
    from cunibs.adm import evaluate, optimize_placement
    from cunibs.fem.placement import compute_coil_transform

    ctx = patch_subject.context
    result = optimize_placement(patch_reciprocity, d70_coil, patch_top_mm[None], n_samples=17)

    tf = compute_coil_transform(ctx, patch_top_mm, patch_top_mm + [0.0, 50.0, 0.0], 4.0)
    x0, y0 = tf[:3, 0], tf[:3, 1]
    proj = result.best_center_mm
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    sweep = [_pose(ctx, proj, proj + 50 * (np.cos(a) * y0 + np.sin(a) * x0)) for a in angles]
    brute = np.linalg.norm(evaluate(patch_reciprocity, d70_coil, sweep, DIDT), axis=1)

    assert result.best_objective == pytest.approx(float(brute.max()), rel=5e-3)
    # The optimizer measures its angle from a world axis chosen by the normal, not from y0, so the
    # two angles only agree where those references happen to coincide. Compare handles instead.
    handle = result.best_pose.rotation[:, 1]
    best_handle = sweep[int(brute.argmax())].rotation[:, 1]
    assert np.degrees(np.arccos(min(float(handle @ best_handle), 1.0))) <= 1.5


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_build_reciprocity_rejects_a_bad_tolerance(cube_subject, tolerance):
    from cunibs.adm import Target, build_reciprocity

    with pytest.raises(ValueError, match="tolerance must be"):
        build_reciprocity(cube_subject, Target([50, 50, 60]), tolerance=tolerance)


def test_evaluate_and_optimize_reject_what_they_cannot_answer(cube_reciprocity, coil):
    from cunibs.adm import evaluate, optimize_placement

    center = np.array([50.0, 50.0, 100.0])
    pose = _pose(cube_reciprocity.ctx, center, center + [0, 40.0, 0])
    with pytest.raises(ValueError, match="didt must be finite"):
        evaluate(cube_reciprocity, coil, pose, float("nan"))
    with pytest.raises(ValueError, match="resolution must be"):
        optimize_placement(cube_reciprocity, coil, center[None], n_samples=1, resolution=1)
    with pytest.raises(ValueError, match="distance_mm must be"):
        optimize_placement(cube_reciprocity, coil, center[None], distance_mm=-1.0)
