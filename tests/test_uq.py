from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

# Ranges around the two-tissue cube's nominal conductivities (0.275 and 1.654 S/m).
_RANGES = {2: (0.15, 0.40), 3: (1.2, 2.1)}


def _config(n, seed=0, tissues=(2, 3)):
    """Uniform draws over ``_RANGES`` for ``tissues``."""
    from cunibs import uq

    prior = uq.Prior({t: uq.Uniform(*_RANGES[t]) for t in tissues})
    return uq.ConductivityUQConfig(prior, n_samples=n, seed=seed)


def _nominal(tags=(2, 3)):
    from cunibs.fem.assembly import TISSUE_CONDUCTIVITY

    return np.array([TISSUE_CONDUCTIVITY[t] for t in tags])


def _coil():
    from cunibs.coil import Coil

    return Coil(
        positions_m=np.array([[-0.02, 0, 0], [0.02, 0, 0]]),
        moments=np.array([[0, 0, 1.0], [0, 0, -1.0]]),
        name="syn",
        didt_max=100e6,
    )


def _placement(handle=(0.0, 1.0, 0.0)):
    """The coil 4 mm above the centre of the cube's top face, its handle along ``handle``."""
    from cunibs import CoilPose

    y = np.asarray(handle, dtype=np.float64)
    z = np.array([0.0, 0.0, -1.0])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = np.cross(y, z), y, z
    m[:3, 3] = [50.0, 50.0, 104.0]
    return CoilPose(m)


def _direct_reduced_stiffness(ctx, sigma_by_tag):
    """Assemble the grounded stiffness from scratch at explicit per-tag conductivities."""
    import cupy as cp

    from cunibs.fem.assembly import assemble_stiffness, gradient_operator
    from cunibs.fem.solve import ground_node_of, grounded_index, reduce_matrix

    g64, vols = gradient_operator(ctx.nodes_mm, ctx.tet_nodes)
    cond = cp.zeros(int(ctx.tet_nodes.shape[0]), dtype=cp.float64)
    for tag, value in sigma_by_tag.items():
        cond[ctx.tet_tags == tag] = value
    k = assemble_stiffness(g64, vols, cond, ctx.n_nodes, ctx.tet_nodes)
    return reduce_matrix(k, grounded_index(ctx.n_nodes, ground_node_of(ctx.nodes_mm)))


def test_uq_precompute_matches_direct_nominal_assembly(cp, two_tissue_subject):
    """base + Σ σ_nom·K_t must equal an independently assembled nominal stiffness.

    The reference is rebuilt from ``gradient_operator``/``assemble_stiffness``. The forward
    solver the draws run on must hold that same matrix exactly.
    """
    from cunibs.fem.assembly import TISSUE_CONDUCTIVITY
    from cunibs.uq.assembly import build_conductivity_uq_precompute

    ctx = two_tissue_subject.context
    pre = build_conductivity_uq_precompute(ctx, (2, 3))
    ref = _direct_reduced_stiffness(ctx, {t: TISSUE_CONDUCTIVITY[t] for t in (2, 3)})

    forward = pre.solver.matrix()
    np.testing.assert_array_equal(cp.asnumpy(forward.indptr), cp.asnumpy(ref.indptr))
    np.testing.assert_array_equal(cp.asnumpy(forward.indices), cp.asnumpy(ref.indices))
    np.testing.assert_array_equal(cp.asnumpy(forward.data), cp.asnumpy(ref.data))
    recon = pre.values(_nominal())
    rel = float(cp.linalg.norm(recon - ref.data) / cp.linalg.norm(ref.data))
    assert rel <= 1e-12


@pytest.mark.parametrize("sigma", [(0.4, 2.1), (1e-3, 5.0), (1.0, 1.0)])
def test_uq_combine_matches_direct_assembly_at_nonnominal_sigma(cp, two_tissue_subject, sigma):
    """``values`` away from nominal."""
    from cunibs.uq.assembly import build_conductivity_uq_precompute

    ctx = two_tissue_subject.context
    pre = build_conductivity_uq_precompute(ctx, (2, 3))
    got = pre.values(np.asarray(sigma, dtype=np.float64))
    ref = _direct_reduced_stiffness(ctx, {2: sigma[0], 3: sigma[1]})
    rel = float(cp.linalg.norm(got - ref.data) / cp.linalg.norm(ref.data))
    assert rel <= 1e-12


def test_uq_values_are_affine_in_sigma(cp, two_tissue_subject):
    """K(σ) is affine, so values must satisfy K(a+b) - K(a) = K(b) - K(0)."""
    from cunibs.uq.assembly import build_conductivity_uq_precompute

    pre = build_conductivity_uq_precompute(two_tissue_subject.context, (2, 3))
    a = np.asarray([0.3, 1.7])
    b = np.asarray([1.1, 0.2])
    zero = np.zeros(2)
    lhs = pre.values(a + b) - pre.values(a)
    rhs = pre.values(b) - pre.values(zero)
    np.testing.assert_allclose(cp.asnumpy(lhs), cp.asnumpy(rhs), rtol=1e-12, atol=1e-18)


def test_uq_precompute_cached_per_tagset(two_tissue_subject):
    subj = two_tissue_subject
    both = subj._conductivity_uq_precompute((2, 3))
    again = subj._conductivity_uq_precompute((2, 3))
    csf_only = subj._conductivity_uq_precompute((3,))
    assert both is again
    assert csf_only is not both
    assert csf_only.perturbed_tags == (3,)


def _dense_gray_matter_peak(cp, ctx, coil, placement, sigma_by_tag):
    """The gray-matter peak ``|E|`` of a dense fp64 solve at explicit per-tag conductivities."""
    from cunibs.fem.assembly import gradient_operator
    from cunibs.fem.placement import coil_dadt_at_nodes
    from cunibs.fem.solve import ground_node_of, grounded_index

    transform = placement.matrix
    dadt = coil_dadt_at_nodes(coil.positions_m, coil.moments, transform, 1e6, ctx.nodes_mm)
    g, vols = (cp.asnumpy(a) for a in gradient_operator(ctx.nodes_mm, ctx.tet_nodes))
    tets, tags = cp.asnumpy(ctx.tet_nodes), cp.asnumpy(ctx.tet_tags)
    dadt_elm = cp.asnumpy(dadt).astype(np.float64)[tets].mean(axis=1)
    sigma = np.array([sigma_by_tag[int(t)] for t in tags])

    b = np.zeros(ctx.n_nodes)
    np.add.at(b, tets, -(vols * sigma)[:, None] * np.einsum("eik,ek->ei", g, dadt_elm))
    idx = cp.asnumpy(grounded_index(ctx.n_nodes, ground_node_of(ctx.nodes_mm)))
    stiffness = cp.asnumpy(_direct_reduced_stiffness(ctx, sigma_by_tag).toarray())
    v = np.zeros(ctx.n_nodes)
    v[idx] = np.linalg.solve(stiffness, b[idx])
    e = -np.einsum("ei,eik->ek", v[tets], g) - dadt_elm
    return float(np.linalg.norm(e, axis=1)[tags == 2].max())


@pytest.mark.parametrize("perturbed", [(2, 3), (3,)])
def test_every_draw_solves_at_its_own_conductivities(cp, two_tissue_subject, perturbed):
    """Each draw's peak against a dense solve assembled from scratch at that draw's sigma.

    This shares neither the affine operator, the per-tissue right-hand sides, the warm start nor
    the draw schedule with the run, and more draws than one block shows the per-draw arrays stay
    in draw order. A tissue the prior leaves out must stay at its nominal conductivity. The 100th
    percentile is the maximum.
    """
    from cunibs.fem.assembly import TISSUE_CONDUCTIVITY

    coil, placement = _coil(), _placement()
    r = two_tissue_subject.simulate_conductivity_uq(
        coil,
        placement,
        _config(11, seed=7, tissues=perturbed),
        recovery="raw",
        percentiles=(100,),
    )
    assert r.perturbed_tags == perturbed
    assert r.sigma_samples.shape == (11, len(perturbed))

    ctx = two_tissue_subject.context
    want = [
        _dense_gray_matter_peak(
            cp,
            ctx,
            coil,
            placement,
            TISSUE_CONDUCTIVITY | dict(zip(perturbed, sigma, strict=True)),
        )
        for sigma in r.sigma_samples.tolist()
    ]
    assert np.ptp(want) > 1e-3 * np.max(want), "the draws should move the peak"
    np.testing.assert_allclose(r.percentile_samples["p100"], want, rtol=1e-4)


def test_a_prior_varies_only_its_tissues(two_tissue_subject):
    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(), _placement(), _config(4, tissues=(3,))
    )
    assert r.perturbed_tags == (3,)


def test_run_conductivity_uq_rejects_a_precompute_for_other_tissues(two_tissue_subject):
    from cunibs.uq import build_conductivity_uq_precompute, run_conductivity_uq

    ctx = two_tissue_subject.context
    pre = build_conductivity_uq_precompute(ctx, (3,))
    draws = _config(4).draw([2, 3])
    with pytest.raises(ValueError, match="precompute was built for"):
        run_conductivity_uq(ctx, pre, _coil(), _placement(), draws)


def test_uq_degenerate_matches_forward(cube_subject):
    """Draws all at nominal: the mean field equals the deterministic solve, and std is zero."""
    from cunibs import uq

    coil, pl = _coil(), _placement()
    det = cube_subject.simulate(coil, pl, magnitude=True)
    draws = uq.ConductivityDraws({2: np.full(8, _nominal((2,))[0])})
    r = cube_subject.simulate_conductivity_uq(coil, pl, draws, moments=True)
    np.testing.assert_allclose(r.mean_magnE, det.magnE, atol=1e-6)
    assert float(r.std_magnE.max()) == 0.0


@pytest.mark.realmesh
def test_per_draw_focality_uses_the_same_anchor_as_the_summary(
    patch_subject, patch_placement, d70_coil
):
    """With no conductivity spread every draw is the mean field, so the two must agree.

    Needs the patch: the cube's six gray-matter elements make p99.9 saturate to the max, so
    both anchors would agree there whether or not they are the same.
    """
    from cunibs import uq

    draws = uq.ConductivityDraws({2: np.full(4, _nominal((2,))[0])})
    r = patch_subject.simulate_conductivity_uq(d70_coil, patch_placement, draws, moments=True)

    assert r.mean_field is not None
    expected = r.mean_field["focality_m3"]["0.5"]
    np.testing.assert_allclose(r.focality_samples, expected, rtol=1e-6)


def test_uq_homogeneous_has_no_sensitivity(cube_subject):
    """A single-tissue domain: scaling σ scales K and b equally, so |E| is σ-invariant."""
    r = cube_subject.simulate_conductivity_uq(
        _coil(), _placement(), _config(32, tissues=(2,)), moments=True
    )
    assert float(r.cov_magnE.max()) < 1e-5


def test_uq_two_tissue_has_variance(two_tissue_subject):
    """Distinct tissues make |E| depend on the conductivity ratio, so the ensemble has spread."""
    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(), _placement(), _config(200), moments=True
    )
    assert np.isfinite(r.cov_magnE).all()
    assert float(r.cov_magnE.max()) > 1e-3


def test_uq_deterministic_seed(two_tissue_subject):
    """A fixed seed reproduces identical moments."""
    subj = two_tissue_subject
    coil, pl = _coil(), _placement()
    cfg = _config(32, seed=5)
    r1 = subj.simulate_conductivity_uq(coil, pl, cfg, moments=True)
    r2 = subj.simulate_conductivity_uq(coil, pl, cfg, moments=True)
    np.testing.assert_array_equal(r1.mean_magnE, r2.mean_magnE)
    np.testing.assert_array_equal(r1.std_magnE, r2.std_magnE)


def test_uq_sequence_results_carry_their_mean_field(two_tissue_subject):
    subj = two_tissue_subject
    placements = [_placement(), _placement((1.0, 0.0, 0.0))]
    r = list(subj.iter_simulate_conductivity_uq(_coil(), placements, _config(8, seed=3)))
    assert len(r) == 2
    for item in r:
        assert item.mean_field["peak_magnE"] > 0.0
        assert item.mean_field_metrics() is item.mean_field


def test_mean_field_does_not_depend_on_retaining_the_moments(cp, two_tissue_subject):
    """Without moments the recovery covers only the summary's tissues; the rest must not leak in."""
    from cunibs._memory import release_scratch, scratch_pool

    subj = two_tissue_subject
    config = _config(8, seed=3)
    # The run's temporaries come from the scratch pool, so that is the pool to leave full of NaN
    # for an unwritten element to read back.
    release_scratch()
    with cp.cuda.using_allocator(scratch_pool().malloc):
        cp.full(1 << 24, cp.nan, dtype=cp.float32)
    lean = subj.simulate_conductivity_uq(_coil(), _placement(), config)
    full = subj.simulate_conductivity_uq(_coil(), _placement(), config, moments=True)
    assert lean.mean_field["peak_magnE"] == full.mean_field["peak_magnE"]
    np.testing.assert_array_equal(
        lean.mean_field["center_of_gravity_mm"], full.mean_field["center_of_gravity_mm"]
    )


@pytest.mark.parametrize("recovery", ["raw", "harmonic"])
def test_uq_of_a_zero_field_is_zero(cp, two_tissue_subject, recovery):
    """A forward solve returns zeros at didt=0, and an empty warm-start basis must do the same."""
    from cunibs._memory import release_scratch, scratch_pool

    release_scratch()
    with cp.cuda.using_allocator(scratch_pool().malloc):
        cp.full(1 << 24, cp.nan, dtype=cp.float32)
    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(),
        _placement(),
        _config(4),
        0.0,
        moments=True,
        recovery=recovery,
    )
    assert not r.mean_magnE.any()
    assert not r.percentile_samples["p99.9"].any()


@pytest.mark.realmesh
def test_uq_per_draw_scalars_do_not_depend_on_retaining_the_moments(
    cp, patch_subject, patch_placement, d70_coil
):
    """Without moments the recovery covers only what is read, which must include every ROI."""
    from cunibs._memory import release_scratch, scratch_pool

    mesh = patch_subject.mesh
    csf = mesh.tet_barycenters_mm[mesh.tet_tags == 3].mean(axis=0)
    rois = {
        "csf": patch_subject.roi(csf, radius_mm=4.0, region="csf"),
        "any_tissue": patch_subject.roi(csf, radius_mm=8.0, region="all"),
    }
    assert np.unique(mesh.tet_tags[cp.asnumpy(rois["any_tissue"].elem_idx)]).size > 1
    config = _config(4)

    def run(moments):
        return patch_subject.simulate_conductivity_uq(
            d70_coil, patch_placement, config, 1e6, moments=moments, record_rois=rois
        )

    full = run(True)
    # NaN in the pool stops an element the recovery skipped reading back the run above's value.
    release_scratch()
    with cp.cuda.using_allocator(scratch_pool().malloc):
        cp.full(1 << 24, cp.nan, dtype=cp.float32)
    lean = run(False)
    assert lean.mean_magnE is None
    for name in ("focality_samples", "center_of_gravity_samples"):
        np.testing.assert_array_equal(getattr(lean, name), getattr(full, name), err_msg=name)
    np.testing.assert_array_equal(
        lean.percentile_samples["p99.9"], full.percentile_samples["p99.9"]
    )
    for name in rois:
        np.testing.assert_array_equal(
            lean.roi_samples[name], full.roi_samples[name], err_msg=name
        )


def test_uq_streamed_sequence_results_are_host_backed(two_tissue_subject):
    subj = two_tissue_subject
    placements = [_placement(), _placement((1.0, 0.0, 0.0))]
    r = list(
        subj.iter_simulate_conductivity_uq(
            _coil(), placements, _config(8, seed=3), moments=True
        )
    )
    assert len(r) == 2
    for item in r:
        assert isinstance(item.mean_magnE, np.ndarray)
        assert isinstance(item.vols, np.ndarray)
    assert r[0].vols is r[1].vols


def test_record_rois_per_draw_arrays(cp, two_tissue_subject):
    """record_rois adds the per-draw distributional data a metric of the mean field cannot give."""
    subj = two_tissue_subject
    rois = {
        "centre": subj.roi([50, 50, 50], radius_mm=40.0),
        "top": subj.roi([50, 50, 90], radius_mm=40.0),
    }
    n = 64
    r = subj.simulate_conductivity_uq(
        _coil(),
        _placement(),
        _config(n, seed=2),
        moments=True,
        record_rois=rois,
    )
    assert set(r.roi_samples) == {"centre", "top"}
    for arr in r.roi_samples.values():
        assert arr.shape == (n,) and np.isfinite(arr).all() and (arr > 0).all()
    assert r.percentile_samples["p99.9"].shape == (n,)
    assert r.focality_samples.shape == (n,)
    assert r.center_of_gravity_samples.shape == (n, 3)
    assert np.isfinite(r.percentile_samples["p99.9"]).all()

    # The ROI mean over draws must track the same ROI on the mean field, to Monte Carlo error.
    idx = cp.asnumpy(rois["centre"].elem_idx)
    w = cp.asnumpy(rois["centre"].weights)
    on_mean_field = float(w @ cp.asnumpy(r.mean_magnE)[idx])
    samples = r.roi_samples["centre"]
    assert abs(samples.mean() - on_mean_field) < 5 * samples.std() / np.sqrt(n) + 1e-12


def test_per_draw_arrays_are_always_recorded(two_tissue_subject):
    """No flag gates them: a plain run still yields the whole-field per-draw metrics."""
    r = two_tissue_subject.simulate_conductivity_uq(_coil(), _placement(), _config(16, seed=4))
    assert r.roi_samples == {}
    assert list(r.percentile_samples) == ["p99.9"]
    assert r.percentile_samples["p99.9"].shape == (16,)
    assert r.focality_samples.shape == (16,)
    assert r.center_of_gravity_samples.shape == (16, 3)


def test_requested_percentiles_are_recorded_per_draw(two_tissue_subject):
    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(), _placement(), _config(8, seed=4), percentiles=(98, 99.9, 50)
    )
    assert list(r.percentile_samples) == ["p98", "p99.9", "p50"]
    assert (r.percentile_samples["p50"] <= r.percentile_samples["p98"]).all()


def test_sobol_identifies_the_varying_tissue(two_tissue_subject):
    """With gray matter nearly fixed, the first-order index must put the variance on CSF."""
    from cunibs import uq

    prior = uq.Prior({2: uq.Uniform(0.274, 0.276), 3: uq.Uniform(1.2, 2.1)})
    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(), _placement(), uq.ConductivityUQConfig(prior, n_samples=256, seed=6)
    )
    s = r.sobol("p99.9")
    assert s[3].first > 0.9
    assert s[2].first < 0.05


def test_sobol_maps_are_each_elements_own_fit(cp, two_tissue_subject):
    """The maps are the expansion's least-squares fit in every element. An element's own per-draw
    field, recorded as a one-element ROI, fitted on the host gives the same indices."""
    from cunibs.adm import Target, resolve_target
    from cunibs.uq.sobol import map_expansion

    subj = two_tissue_subject
    points = ([50, 50, 80], [30, 60, 60], [70, 40, 30])
    rois = {f"e{k}": resolve_target(subj, Target(p)) for k, p in enumerate(points)}
    config = _config(64, seed=5)
    r = subj.simulate_conductivity_uq(
        _coil(), _placement(), config, sobol_maps=True, record_rois=rois
    )
    maps = r.sobol_maps
    n_tet = int(subj.context.tet_tags.shape[0])
    assert maps.tissues == r.perturbed_tags == (2, 3)
    assert maps.first.shape == maps.total.shape == (2, n_tet)
    assert isinstance(maps.first, np.ndarray) and maps.first.dtype == np.float32
    assert r.mean_magnE is None and isinstance(r.tet_tags, np.ndarray)

    expansion = map_expansion(config.prior, r.perturbed_tags, r.sigma_samples)
    for name, roi in rois.items():
        (e,) = cp.asnumpy(roi.elem_idx)
        power = (expansion.weights @ r.roi_samples[name])[1:] ** 2
        first = expansion.first_order[1:].T @ power / power.sum()
        total = expansion.involved[1:].T @ power / power.sum()
        np.testing.assert_allclose(maps.first[:, e], first, atol=1e-4)
        np.testing.assert_allclose(maps.total[:, e], total, atol=1e-4)
        assert maps.interactions[e] == pytest.approx(1.0 - first.sum(), abs=2e-4)

    varies = maps.total.any(axis=0)
    assert varies.any()
    assert np.isfinite(maps.first).all() and np.isfinite(maps.total).all()
    assert (maps.first >= 0.0).all() and (maps.first <= maps.total).all()
    np.testing.assert_allclose(
        (maps.first.sum(axis=0) + maps.interactions)[varies], 1.0, atol=1e-5
    )
    assert not maps.interactions[~varies].any()
    np.testing.assert_array_equal(maps["gray_matter"].first, maps.first[0])
    np.testing.assert_array_equal(maps[3].total, maps.total[1])
    for missing in ("skull", 9):
        with pytest.raises(KeyError):
            maps[missing]


def test_sobol_maps_cover_the_tissues_the_recovery_writes(cp, two_tissue_subject):
    """A run that recovers one tissue maps that tissue as the full run does, and nothing else."""
    from cunibs.fem.recovery import ensure_recovery
    from cunibs.uq import build_conductivity_uq_precompute, run_conductivity_uq

    subj = two_tissue_subject
    ctx = subj.context
    config = _config(40, seed=7)
    whole = subj.simulate_conductivity_uq(_coil(), _placement(), config, sobol_maps=True)
    part = run_conductivity_uq(
        ctx,
        build_conductivity_uq_precompute(ctx, (2, 3)),
        _coil(),
        _placement(),
        config.draw([2, 3]),
        recovery=ensure_recovery(ctx, "harmonic", {2}),
        tissues={2},
        sobol_maps=True,
    ).sobol_maps
    gray = cp.asnumpy(ctx.tet_tags) == 2
    for name in ("first", "total"):
        got = cp.asnumpy(getattr(part, name))
        np.testing.assert_allclose(
            got[:, gray], getattr(whole.sobol_maps, name)[:, gray], atol=1e-5
        )
        assert not got[:, ~gray].any()


def test_sobol_maps_need_enough_draws_from_a_prior(two_tissue_subject):
    from cunibs import uq

    with pytest.raises(ValueError, match="at least 24 draws, got 16"):
        two_tissue_subject.simulate_conductivity_uq(
            _coil(), _placement(), _config(16), sobol_maps=True
        )
    rng = np.random.default_rng(0)
    supplied = uq.ConductivityDraws({t: rng.uniform(*_RANGES[t], 32) for t in (2, 3)})
    with pytest.raises(ValueError, match="supplied directly"):
        two_tissue_subject.simulate_conductivity_uq(
            _coil(), _placement(), supplied, sobol_maps=True
        )


@pytest.mark.parametrize(("small_n", "large_n"), [(8, 64), (32, 200)])
def test_uq_draws_do_not_depend_on_the_ensemble_size(two_tissue_subject, small_n, large_n):
    """A draw's field must be the same however many draws were asked for, to the last bit.

    Both runs share a seed, so the shorter one's draws are the same conductivities either way and
    only the initial guess could differ. It must not: the guess is built from the mesh, the
    placement and the prior's moments, and applied per draw from that draw's own σ, so
    ``n_samples`` reaches it nowhere.

    Bitwise, not ``allclose``. Anything that reaches x0 from the ensemble moves a draw by about
    the solve tolerance, which an ``allclose`` would wave through.
    """

    def run(n):
        return two_tissue_subject.simulate_conductivity_uq(
            _coil(), _placement(), _config(n, seed=9), moments=True
        )

    small, large = run(small_n), run(large_n)
    np.testing.assert_array_equal(small.sigma_samples, large.sigma_samples[:small_n])
    np.testing.assert_array_equal(
        small.percentile_samples["p99.9"], large.percentile_samples["p99.9"][:small_n]
    )


def test_uq_reduced_basis_guess_tracks_the_solution(cp, two_tissue_subject):
    """The warm start must be the Galerkin solve it claims, in the span it claims.

    Nothing downstream would notice a wrong basis or a mismatched tissue index: a bad guess only
    costs iterations, and every draw still converges to the right answer. This pins the guess
    against the solution itself. At nominal sigma the span holds x_nom, so the guess is x_nom. For
    a step in one tissue the span holds the first and second derivatives, so what the guess misses
    is third order in the step and far below the step's own effect.
    """
    from cunibs.fem.placement import coil_dadt_at_nodes
    from cunibs.uq.assembly import build_conductivity_uq_precompute
    from cunibs.uq.run import _dadt_node_to_elm, _placement_rhs, _ReducedBasis

    ctx = two_tissue_subject.context
    pre = build_conductivity_uq_precompute(ctx, (2, 3))
    n_red = int(pre.idx.shape[0])
    stream = cp.cuda.get_current_stream().ptr

    transform = _placement().matrix
    coil = _coil()
    dadt_elm = _dadt_node_to_elm(
        coil_dadt_at_nodes(coil.positions_m, coil.moments, transform, 1e6, ctx.nodes_mm),
        ctx.tet_nodes,
    )
    b_base, b_tissue = _placement_rhs(ctx, pre, dadt_elm)

    def solve_at(sigma):
        b = cp.ascontiguousarray(
            (b_base + cp.asarray(sigma, dtype=cp.float32) @ b_tissue)[pre.idx][:, None],
            dtype=cp.float64,
        )
        x = cp.empty((n_red, 1), dtype=cp.float64)
        pre.solver.pcg.solve_affine_block(
            pre.solver.precond,
            pre.terms,
            b,
            x,
            pre.affine_coefficients(sigma[None]),
            1e-11,
            pre.solver.max_iters,
            stream,
        )
        return x[:, 0]

    def guess_at(basis, sigma):
        y = basis.coefficients(pre.affine_coefficients(sigma[None]))
        out = cp.empty((n_red, 1), dtype=cp.float64)
        basis.guess_into(cp.asarray(y), out, stream)
        return out[:, 0]

    nominal = _nominal()
    x_nom = solve_at(nominal)
    basis = _ReducedBasis(
        pre,
        pre.solver.precond,
        b_base,
        b_tissue,
        x_nom,
        pre.affine_coefficients(nominal[None])[0],
        0.15 * nominal,
        stream,
    )

    rel = float(cp.linalg.norm(guess_at(basis, nominal) - x_nom) / cp.linalg.norm(x_nom))
    assert rel < 1e-6, f"the guess at nominal sigma is {rel:.2e} off x_nom"

    for t in range(len(pre.perturbed_tags)):
        sigma = nominal.copy()
        sigma[t] *= 1.1
        x = solve_at(sigma)
        moved = float(cp.linalg.norm(x - x_nom))
        missed = float(cp.linalg.norm(guess_at(basis, sigma) - x))
        assert moved > 0, f"tissue {pre.perturbed_tags[t]} had no effect on the solution"
        assert missed <= 1e-2 * moved, (
            f"tissue {pre.perturbed_tags[t]}: the guess missed {missed:.3e} of a {moved:.3e} move"
        )


def test_reduced_solve_does_not_depend_on_the_batch():
    """A draw's reduced coordinates must be bitwise the same whatever draws come with it."""
    from cunibs.uq.run import _cholesky_solve

    rng = np.random.default_rng(3)
    m, n = 12, 40
    q = rng.standard_normal((n, m, m))
    e = q @ q.transpose(0, 2, 1) + m * np.eye(m)
    rhs = rng.standard_normal((n, m))

    full = _cholesky_solve(e, rhs)
    np.testing.assert_allclose(full, np.linalg.solve(e, rhs[:, :, None])[:, :, 0], rtol=1e-10)
    for lo, hi in [(0, 1), (5, 6), (7, 23), (39, 40)]:
        np.testing.assert_array_equal(_cholesky_solve(e[lo:hi], rhs[lo:hi]), full[lo:hi])


def test_uq_unreachable_tolerance_rebuilds_then_raises(
    monkeypatch, fresh_subject, two_tissue_cube_mesh
):
    """An unreachable tolerance makes a draw build a matched preconditioner, then fail loudly."""
    from cunibs.fem import SolverConvergenceError

    subj = fresh_subject(two_tissue_cube_mesh)
    kw = {"conductivity": _config(16, seed=10), "moments": True}

    subj.simulate_conductivity_uq(_coil(), _placement(), **kw)
    pre = subj._conductivity_uq_precompute((2, 3))

    rebuilds = []
    build = pre.preconditioner_for
    monkeypatch.setattr(pre, "preconditioner_for", lambda s: rebuilds.append(s) or build(s))
    pre.solver.tolerance = 0.0
    pre.solver.max_iters = 5
    with pytest.raises(SolverConvergenceError):
        subj.simulate_conductivity_uq(_coil(), _placement(), **kw)
    assert len(rebuilds) == 1


@pytest.mark.realmesh
def test_draws_stop_by_the_solver_rule_in_force_when_they_run(
    fresh_subject, patch_mesh, d70_coil, patch_placement
):
    """The precompute is cached per tissue set, so it cannot keep the rule it was built under."""
    from cunibs import uq

    kw = {"conductivity": uq.ConductivityUQConfig(n_samples=8, seed=2), "moments": True}
    subj = fresh_subject(patch_mesh)
    loose = subj.simulate_conductivity_uq(d70_coil, patch_placement, **kw)
    subj.context.solver.tolerance = 1e-11
    tight = subj.simulate_conductivity_uq(d70_coil, patch_placement, **kw)
    assert tight.provenance["solver_tolerance"] == 1e-11
    assert not np.array_equal(tight.mean_magnE, loose.mean_magnE)

    reference = fresh_subject(patch_mesh)
    reference.context.solver.tolerance = 1e-11
    np.testing.assert_array_equal(
        reference.simulate_conductivity_uq(d70_coil, patch_placement, **kw).mean_magnE,
        tight.mean_magnE,
    )


def test_a_run_limited_to_tissues_refuses_statistics_outside_them(
    two_tissue_subject, synthetic_coil
):
    """The recovery writes nothing outside ``tissues``, so a statistic there has no field."""
    from cunibs import uq
    from cunibs.fem import ensure_recovery

    ctx = two_tissue_subject.context
    pre = uq.build_conductivity_uq_precompute(ctx, (2, 3))
    draws = _config(4).draw([2, 3])
    csf = two_tissue_subject.roi([50.0, 50.0, 80.0], radius_mm=200.0, region="csf")
    for tissues, rois in (([3], {}), ([2], {"csf": csf})):
        with pytest.raises(ValueError, match="tissues must include"):
            uq.run_conductivity_uq(
                ctx, pre, synthetic_coil, _placement(), draws,
                recovery=ensure_recovery(ctx, "harmonic", tissues),
                tissues=tissues, record_rois=rois,
            )  # fmt: skip


class _FirstBlockMisses:
    """A solver whose first block of draws reports every column short of tolerance.

    The solves that build the warm start come first and are full-width only below the draws'
    tolerance, so the first full-width solve at ``tolerance`` is the first block of draws.
    """

    def __init__(self, pcg, tolerance):
        self._pcg = pcg
        self._tolerance = tolerance
        self._first = True

    def __getattr__(self, name):
        return getattr(self._pcg, name)

    def solve_affine_block(self, *args):
        iters, rels, column_iters = self._pcg.solve_affine_block(*args)
        b, tolerance = args[2], args[5]
        if self._first and b.shape[1] == 8 and tolerance == self._tolerance:
            self._first = False
            rels = [float("inf")] * len(rels)
        return iters, rels, column_iters


def test_uq_retried_draws_solve_against_their_own_matrix(
    monkeypatch, fresh_subject, two_tissue_cube_mesh
):
    """The retry restarts a column from its iterate, so the wrong draw's sigma would move it.

    A converging ensemble never takes this path. The draws run in schedule order, so a retry that
    read a column index as a draw index would solve another draw's system.
    """
    subj = fresh_subject(two_tissue_cube_mesh)
    config = _config(11, seed=10)
    want = subj.simulate_conductivity_uq(_coil(), _placement(), config).percentile_samples

    pre = subj._conductivity_uq_precompute((2, 3))
    rebuilds = []
    build = pre.preconditioner_for
    monkeypatch.setattr(pre, "preconditioner_for", lambda s: rebuilds.append(s) or build(s))
    monkeypatch.setattr(
        pre.solver, "pcg", _FirstBlockMisses(pre.solver.pcg, pre.solver.tolerance)
    )
    got = subj.simulate_conductivity_uq(_coil(), _placement(), config).percentile_samples

    assert len(rebuilds) == 8
    np.testing.assert_allclose(got["p99.9"], want["p99.9"], rtol=1e-4)


def test_uq_draw_preconditioner_solves_its_own_sample(cp, fresh_subject, two_tissue_cube_mesh):
    """``preconditioner_for`` must produce a working hierarchy for an off-nominal draw.

    This is the retry path's payload, and it is never exercised by a converging ensemble.
    """
    subj = fresh_subject(two_tissue_cube_mesh)
    subj.simulate_conductivity_uq(_coil(), _placement(), _config(4, seed=10), moments=True)
    pre = subj._conductivity_uq_precompute((2, 3))

    # Apart in ratio, since a preconditioner is blind to a common scale.
    extreme = _nominal() * np.array([5.0, 0.2])
    n_red = int(pre.idx.shape[0])
    rng = cp.random.default_rng(0)
    b = cp.ascontiguousarray(rng.standard_normal((n_red, 1), dtype=cp.float64))

    def solve_with(precond):
        x = cp.empty((n_red, 1), dtype=cp.float64)
        iters, rels, _ = pre.solver.pcg.solve_affine_block(
            precond,
            pre.terms,
            b,
            x,
            pre.affine_coefficients(extreme[None]),
            pre.solver.tolerance,
            pre.solver.max_iters,
            cp.cuda.get_current_stream().ptr,
        )
        assert rels[0] <= pre.solver.tolerance
        return int(iters)

    assert solve_with(pre.preconditioner_for(extreme)) < solve_with(pre.solver.precond)


def test_uq_result_save_load(tmp_path, two_tissue_subject):
    from cunibs.uq import ConductivityUQResult

    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(), _placement(), _config(16, seed=3), moments=True
    )
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path)
    np.testing.assert_array_equal(loaded.mean_magnE, r.mean_magnE)
    np.testing.assert_array_equal(loaded.cov_magnE, r.cov_magnE)
    assert loaded.n_samples == r.n_samples
    assert loaded.perturbed_tags == r.perturbed_tags
    assert loaded.config == r.config
    assert loaded.recovery == r.recovery
    assert loaded.provenance == {k: v for k, v in r.provenance.items() if v is not None}
    assert loaded.sobol_maps is None


def test_uq_result_saves_its_sobol_maps(tmp_path, two_tissue_subject):
    from cunibs.uq import ConductivityUQResult

    r = two_tissue_subject.simulate_conductivity_uq(
        _coil(), _placement(), _config(32, seed=3), sobol_maps=True
    )
    path = tmp_path / "uq.h5"
    r.save(path)
    loaded = ConductivityUQResult.load(path).sobol_maps
    assert loaded.tissues == r.sobol_maps.tissues
    np.testing.assert_array_equal(loaded.first, r.sobol_maps.first)
    np.testing.assert_array_equal(loaded.total, r.sobol_maps.total)


def test_affine_block_solves_each_draw_against_its_own_matrix(cp, two_tissue_subject):
    """A column of the affine block solve is the draw's own system, and not its neighbours'.

    Every column carries a different A(sigma) built from the per-tissue parts on the fly, so it
    has to land where an ordinary solve of that column's assembled matrix does. And a column
    solved alone must come back bit for bit as it did inside a block: the draws only share reads.
    """
    from cunibs.solver import PcgAmgSolver
    from cunibs.uq import build_conductivity_uq_precompute

    ctx = two_tissue_subject.context
    pre = build_conductivity_uq_precompute(ctx, (2, 3))
    n_red = int(pre.idx.shape[0])
    stream = cp.cuda.get_current_stream().ptr
    rng = np.random.default_rng(3)
    sigmas = _nominal() * rng.lognormal(0.0, 0.3, size=(4, 2))
    b = cp.asarray(rng.standard_normal((n_red, 4)))

    pcg, precond = pre.solver.pcg, pre.solver.precond
    x = cp.empty_like(b)
    _, rels, _ = pcg.solve_affine_block(
        precond,
        pre.terms,
        b,
        x,
        pre.affine_coefficients(sigmas),
        1e-10,
        pre.solver.max_iters,
        stream,
    )
    assert max(rels) <= 1e-10

    pattern = pre.solver.matrix(values=False)
    for c in range(4):
        assembled = PcgAmgSolver(pattern.indptr, pattern.indices, pre.values(sigmas[c]), stream)
        ref = cp.empty((n_red, 1), dtype=cp.float64)
        assembled.solve_mixed_block(
            precond,
            cp.ascontiguousarray(b[:, c : c + 1]),
            ref,
            1e-12,
            pre.solver.max_iters,
            stream,
        )
        np.testing.assert_allclose(
            cp.asnumpy(x[:, c]), cp.asnumpy(ref[:, 0]), rtol=1e-7, atol=1e-12
        )

        alone = cp.empty((n_red, 1), dtype=cp.float64)
        pcg.solve_affine_block(
            precond,
            pre.terms,
            cp.ascontiguousarray(b[:, c : c + 1]),
            alone,
            pre.affine_coefficients(sigmas[c : c + 1]),
            1e-10,
            pre.solver.max_iters,
            stream,
        )
        np.testing.assert_array_equal(cp.asnumpy(alone[:, 0]), cp.asnumpy(x[:, c]))


@pytest.mark.parametrize("k", [1, 2])
def test_a_block_solve_after_a_wider_one_reads_the_current_buffers(cp, two_tissue_subject, k):
    """A wider solve reallocates the block buffers that a narrower solve's captured graph reads."""
    from cunibs.solver import PcgAmgSolver
    from cunibs.uq import build_conductivity_uq_precompute

    ctx = two_tissue_subject.context
    stream = cp.cuda.get_current_stream().ptr
    rng = np.random.default_rng(5)
    pre = build_conductivity_uq_precompute(ctx, (2, 3))
    n_red = int(pre.idx.shape[0])
    precond = pre.solver.precond

    def solve_narrow(pcg):
        b = cp.asarray(np.random.default_rng(6).standard_normal((n_red, k)))
        x = cp.empty_like(b)
        pcg.solve_mixed_block(precond, b, x, 1e-10, pre.solver.max_iters, stream)
        return cp.asnumpy(x)

    solve_narrow(pre.solver.pcg)
    sigmas = _nominal() * rng.lognormal(0.0, 0.3, size=(8, 2))
    wide = cp.asarray(rng.standard_normal((n_red, 8)))
    pre.solver.pcg.solve_affine_block(
        precond,
        pre.terms,
        wide,
        cp.empty_like(wide),
        pre.affine_coefficients(sigmas),
        1e-10,
        pre.solver.max_iters,
        stream,
    )
    after = solve_narrow(pre.solver.pcg)
    a = pre.solver.matrix()
    np.testing.assert_array_equal(
        after, solve_narrow(PcgAmgSolver(a.indptr, a.indices, a.data, stream))
    )


def test_affine_terms_only_solve_on_their_own_solver(cp, two_tissue_subject):
    from cunibs.solver import PcgAmgSolver
    from cunibs.uq import build_conductivity_uq_precompute

    pre = build_conductivity_uq_precompute(two_tissue_subject.context, (2, 3))
    stream = cp.cuda.get_current_stream().ptr
    a = pre.solver.matrix()
    other = PcgAmgSolver(a.indptr, a.indices, a.data, stream)
    b = cp.ones((a.shape[0], 1))
    with pytest.raises(ValueError, match="built for another solver"):
        other.solve_affine_block(
            pre.solver.precond,
            pre.terms,
            b,
            cp.empty_like(b),
            pre.affine_coefficients(_nominal()[None]),
            1e-10,
            pre.solver.max_iters,
            stream,
        )


def test_block_moments_and_guess_match_their_serial_forms(cp, accumulate_moments):
    from cunibs.solver import row_dot_f32

    rng = np.random.default_rng(4)
    stream = cp.cuda.get_current_stream().ptr
    magn = [cp.asarray(rng.random(1000).astype(np.float32)) for _ in range(5)]
    s1, q1 = cp.zeros(1000), cp.zeros(1000)
    for m in magn:
        accumulate_moments([m], s1, q1)
    s2, q2 = cp.zeros(1000), cp.zeros(1000)
    accumulate_moments(magn, s2, q2)
    np.testing.assert_array_equal(cp.asnumpy(s1), cp.asnumpy(s2))
    np.testing.assert_array_equal(cp.asnumpy(q1), cp.asnumpy(q2))

    a = cp.asarray(rng.standard_normal((1000, 9)), dtype=cp.float32)
    s = cp.asarray(rng.standard_normal((5, 9)), dtype=cp.float32)
    out = cp.empty((1000, 5))
    row_dot_f32(a, s, out, stream)
    ref = cp.asnumpy(a).astype(np.float64) @ cp.asnumpy(s).astype(np.float64).T
    np.testing.assert_allclose(cp.asnumpy(out), ref, rtol=1e-5, atol=1e-5)
    # Each column alone is bitwise the column formed beside the others.
    for c in range(5):
        alone = cp.empty((1000, 1))
        row_dot_f32(a, cp.ascontiguousarray(s[c : c + 1]), alone, stream)
        np.testing.assert_array_equal(cp.asnumpy(alone[:, 0]), cp.asnumpy(out[:, c]))


def _uq_arrays(result):
    return (
        result.mean_magnE.tobytes(),
        result.std_magnE.tobytes(),
        result.percentile_samples["p99.9"].tobytes(),
        result.focality_samples.tobytes(),
    )


@pytest.mark.realmesh
@pytest.mark.parametrize("recovery", ["raw", "harmonic"])
def test_uq_does_not_depend_on_the_block_width(
    fresh_subject, patch_mesh, d70_coil, patch_placement, recovery, block_width
):
    config = _config(19, seed=3)
    results = []
    for width in (8, 4, 2, 1):
        with block_width(width):
            results.append(
                _uq_arrays(
                    fresh_subject(patch_mesh).simulate_conductivity_uq(
                        d70_coil, patch_placement, config, 1e6, moments=True, recovery=recovery
                    )
                )
            )
    assert all(r == results[0] for r in results)


@pytest.mark.realmesh
def test_sobol_maps_do_not_depend_on_the_block_width(
    fresh_subject, patch_mesh, d70_coil, patch_placement, block_width
):
    config = _config(27, seed=3)
    results = []
    for width in (8, 2):
        with block_width(width):
            maps = (
                fresh_subject(patch_mesh)
                .simulate_conductivity_uq(
                    d70_coil, patch_placement, config, 1e6, sobol_maps=True
                )
                .sobol_maps
            )
        results.append((maps.first.tobytes(), maps.total.tobytes()))
    assert results[0] == results[1]


@pytest.mark.realmesh
def test_uq_halves_its_width_when_memory_runs_out(
    monkeypatch, fresh_subject, patch_mesh, d70_coil, patch_placement
):
    import cunibs.uq

    config = _config(9)
    placements = [patch_placement, patch_placement]
    subject = fresh_subject(patch_mesh)
    want = [
        _uq_arrays(r)
        for r in subject.iter_simulate_conductivity_uq(
            d70_coil, placements, config, 1e6, moments=True
        )
    ]

    real = cunibs.uq.run_conductivity_uq
    widths = []

    def out_of_memory_above_two(*args, **kwargs):
        widths.append(kwargs["width"])
        if kwargs["width"] > 2:
            raise MemoryError
        return real(*args, **kwargs)

    monkeypatch.setattr(cunibs.uq, "run_conductivity_uq", out_of_memory_above_two)
    got = [
        _uq_arrays(r)
        for r in subject.iter_simulate_conductivity_uq(
            d70_coil, placements, config, 1e6, moments=True
        )
    ]
    # The second placement starts at the width the first one settled on.
    assert widths == [8, 4, 2, 2]
    assert got == want


@pytest.mark.realmesh
def test_uq_raises_when_even_one_draw_at_a_time_does_not_fit(
    monkeypatch, fresh_subject, patch_mesh, d70_coil, patch_placement
):
    import cunibs.uq

    widths = []

    def always_out_of_memory(*args, **kwargs):  # noqa: ARG001
        widths.append(kwargs["width"])
        raise MemoryError

    subject = fresh_subject(patch_mesh)
    assert subject.context is not None
    monkeypatch.setattr(cunibs.uq, "run_conductivity_uq", always_out_of_memory)
    with pytest.raises(MemoryError):
        subject.simulate_conductivity_uq(d70_coil, patch_placement, _config(4), 1e6)
    assert widths == [8, 4, 2, 1]


def test_uq_with_no_placements_builds_nothing(
    fresh_subject, two_tissue_cube_mesh, synthetic_coil
):
    from cunibs import ConductivityUQConfig

    subject = fresh_subject(two_tissue_cube_mesh)
    results = subject.iter_simulate_conductivity_uq(synthetic_coil, [], ConductivityUQConfig())
    assert list(results) == []
    assert subject._ctx is None


def test_uq_on_a_mesh_without_gray_matter_records_no_summary(
    fresh_subject, two_tissue_cube_mesh, synthetic_coil
):
    """With no region to summarise, no ROI and no moments, a run reads no element at all."""
    from cunibs import HeadMesh, uq

    mesh = HeadMesh(
        nodes_mm=two_tissue_cube_mesh.nodes_mm,
        tet_nodes=two_tissue_cube_mesh.tet_nodes,
        tet_tags=np.array([1, 1, 1, 3, 3, 3], dtype=np.int32),
        surf_tris=two_tissue_cube_mesh.surf_tris,
        surf_tags=two_tissue_cube_mesh.surf_tags,
    )
    config = uq.ConductivityUQConfig(uq.Prior({3: uq.Uniform(*_RANGES[3])}), n_samples=8)
    result = fresh_subject(mesh).simulate_conductivity_uq(synthetic_coil, _placement(), config)
    assert result.mean_field is None
    assert result.percentile_samples == {}
    assert result.sigma_samples.shape == (8, 1)
