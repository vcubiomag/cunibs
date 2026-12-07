"""The conductivity-UQ block kernels against the references they replace or reproduce."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

N = 60_000


def _region(cp, seed=3):
    rng = np.random.default_rng(seed)
    vols = cp.asarray(rng.random(N) + 0.05)
    bary = cp.asarray(rng.standard_normal((N, 3)) * 30)
    tags = cp.asarray(rng.choice(np.array([2, 3], np.int32), N, p=[0.7, 0.3]))
    return rng, vols, bary, tags


def _draw_stats(cp, fields, gm, percentiles, mom_idx=None):
    from cunibs import metrics
    from cunibs.solver import draw_stats, draw_stats_work_size
    from cunibs.uq.run import _fixed_point_volumes

    qs, anchor = metrics.probe_quantiles(percentiles)
    wq, total, scale = _fixed_point_volumes(gm.vols)
    n_tet = int(fields[0].shape[0])
    position = cp.full(n_tet, -1, dtype=cp.int32)
    position[gm.index] = cp.arange(int(gm.index.shape[0]), dtype=cp.int32)
    gm_pos = position if mom_idx is None else position[mom_idx]
    n_mom = n_tet if mom_idx is None else int(mom_idx.shape[0])
    sum_e, sumsq_e = cp.zeros(n_mom), cp.zeros(n_mom)
    out = cp.empty((len(fields), len(percentiles) + 4))
    work = cp.empty(
        draw_stats_work_size(len(fields), len(qs), int(gm.index.shape[0])), dtype=cp.uint8
    )
    draw_stats(
        fields, mom_idx, gm_pos, sum_e, sumsq_e, gm.index, wq, gm.vols, gm.barycenters_mm,
        total, scale, list(qs), len(percentiles), anchor, 0.5, work, out,
        cp.cuda.get_current_stream().ptr,
    )  # fmt: skip
    return cp.asnumpy(out), cp.asnumpy(sum_e), cp.asnumpy(sumsq_e)


def _sorted_summary(cp, fields, gm, percentiles):
    from cunibs import metrics

    qs, anchor = metrics.probe_quantiles(percentiles)
    table = cp.asnumpy(gm.summary_table(fields, qs, anchor, [0.5]))
    _, _, cog, _, _, q0 = metrics.SUMMARY_LAYOUT
    n = len(percentiles)
    return table[:, q0 : q0 + n], table[:, q0 + len(qs)], table[:, cog : cog + 3]


@pytest.mark.parametrize(
    ("kind", "percentiles"),
    [
        ("pareto", (99.9,)),
        ("pareto", (0.0, 50.0, 98.0, 99.9, 100.0)),
        ("pareto", (25.0, 75.0)),
        ("ties", (10.0, 50.0, 90.0, 99.9)),
        ("constant", (50.0, 99.9, 100.0)),
    ],
)
def test_radix_select_matches_the_sorted_summary(cp, kind, percentiles):
    """Quantiles, the focality volume and its centre of gravity, as the sort computes them."""
    from cunibs import metrics

    rng, vols, bary, tags = _region(cp)
    if kind == "pareto":
        fields = [(rng.pareto(2.0, N) + 0.01) for _ in range(8)]
    elif kind == "ties":
        fields = [np.round(rng.random(N) * 4) for _ in range(4)]
    else:
        fields = [np.full(N, 1.5)]
    fields = [cp.asarray(f.astype(np.float32)) for f in fields]
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    out, _, _ = _draw_stats(cp, fields, gm, percentiles)
    quantiles, focality, cog = _sorted_summary(cp, fields, gm, percentiles)
    n = len(percentiles)
    np.testing.assert_allclose(out[:, :n], quantiles, rtol=1e-12)
    np.testing.assert_allclose(out[:, n], focality, rtol=1e-12)
    np.testing.assert_allclose(out[:, n + 1 :], cog, atol=1e-12)


def test_radix_select_of_a_zero_field(cp):
    from cunibs import metrics

    _, vols, bary, tags = _region(cp)
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    out, _, _ = _draw_stats(cp, [cp.zeros(N, dtype=cp.float32)], gm, (50.0, 99.9))
    assert not out[:, :2].any()
    assert out[0, 2] == pytest.approx(gm.volume_m3, rel=1e-12)
    assert np.isnan(out[0, 3:]).all()


def test_draw_stats_are_deterministic_and_per_field(cp):
    """Run to run the same bits, and a field's numbers do not depend on the fields beside it."""
    from cunibs import metrics

    rng, vols, bary, tags = _region(cp)
    fields = [cp.asarray((rng.pareto(2.0, N) + 0.01).astype(np.float32)) for _ in range(8)]
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    a, s, _ = _draw_stats(cp, fields, gm, (50.0, 99.9))
    b, s2, _ = _draw_stats(cp, fields, gm, (50.0, 99.9))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(s, s2)
    for c in (0, 5):
        alone, _, _ = _draw_stats(cp, [fields[c]], gm, (50.0, 99.9))
        np.testing.assert_array_equal(alone[0], a[c])


def test_draw_stats_at_two_widths_on_two_threads(cp):
    """A block of eight needs more shared memory than the kernel's default limit, which a
    narrower call on another thread must not lower before the wide one launches."""
    import threading

    from cunibs import metrics

    rng, vols, bary, tags = _region(cp)
    fields = [cp.asarray((rng.pareto(2.0, N) + 0.01).astype(np.float32)) for _ in range(8)]
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    expected = {k: _draw_stats(cp, fields[:k], gm, (99.9,))[0] for k in (1, 8)}
    failures = []

    def worker(k):
        try:
            for _ in range(200):
                np.testing.assert_array_equal(
                    _draw_stats(cp, fields[:k], gm, (99.9,))[0], expected[k]
                )
        except (RuntimeError, AssertionError) as exc:
            failures.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in (8, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures


def test_draw_stats_of_a_region_outside_the_moments_are_nan(cp):
    """With none of the region among the elements the pass covers, no element holds a quantile."""
    from cunibs import metrics

    rng, vols, bary, tags = _region(cp)
    fields = [cp.asarray((rng.random(N) + 0.1).astype(np.float32))]
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    out, _, _ = _draw_stats(
        cp, fields, gm, (50.0, 99.9), mom_idx=cp.flatnonzero(tags == 3).astype(cp.int32)
    )
    assert np.isnan(out[0, :2]).all() and out[0, 2] == 0.0


def test_draw_stats_rejects_a_quantile_outside_the_unit_interval(cp):
    from cunibs import metrics
    from cunibs.solver import draw_stats, draw_stats_work_size

    _, vols, bary, tags = _region(cp)
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    n = int(gm.index.shape[0])
    for q in (float("nan"), -0.1, 1.5):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            draw_stats(
                [cp.zeros(N, dtype=cp.float32)], None, cp.zeros(N, dtype=cp.int32), cp.zeros(N),
                cp.zeros(N), gm.index, cp.ones(n, dtype=cp.uint64), gm.vols, gm.barycenters_mm,
                n, 1.0, [q], 1, 0, 0.5, cp.empty(draw_stats_work_size(1, 1, n), dtype=cp.uint8),
                cp.empty((1, 5)), cp.cuda.get_current_stream().ptr,
            )  # fmt: skip


def test_draw_stats_moments_over_a_subset(cp):
    """The running sums at the elements named, each draw added in draw order."""
    from cunibs import metrics

    rng, vols, bary, tags = _region(cp)
    fields = [cp.asarray((rng.random(N) + 0.1).astype(np.float32)) for _ in range(3)]
    gm = metrics.region_slice(vols, bary, tags, "gray_matter")
    mom_idx = cp.flatnonzero(tags == 2).astype(cp.int32)
    full, _, _ = _draw_stats(cp, fields, gm, (99.9,))
    out, s, q = _draw_stats(cp, fields, gm, (99.9,), mom_idx=mom_idx)
    np.testing.assert_array_equal(out, full)
    idx = cp.asnumpy(mom_idx)
    ref = np.zeros(idx.size)
    ref_sq = np.zeros(idx.size)
    for f in fields:
        m = cp.asnumpy(f)[idx].astype(np.float64)
        ref = ref + m
        ref_sq = ref_sq + m * m
    np.testing.assert_array_equal(s, ref)
    np.testing.assert_allclose(q, ref_sq, rtol=1e-15)


def test_roi_means_match_numpy(cp):
    from cunibs.solver import roi_means

    rng = np.random.default_rng(7)
    fields = [cp.asarray(rng.random(N).astype(np.float32)) for _ in range(3)]
    rois = [
        cp.asarray(rng.choice(N, size, replace=False).astype(np.int32)) for size in (50, 3000)
    ]
    weights = [cp.asarray(rng.random(r.size)) for r in rois]
    weights = [w / w.sum() for w in weights]
    ptr = cp.asarray([0, rois[0].size, rois[0].size + rois[1].size], dtype=cp.int32)
    out = cp.empty((3, 2))
    roi_means(
        fields, ptr, cp.concatenate(rois), cp.concatenate(weights), out,
        cp.cuda.get_current_stream().ptr,
    )  # fmt: skip
    for c, f in enumerate(fields):
        for r in range(2):
            terms = cp.asnumpy(f)[cp.asnumpy(rois[r])].astype(np.float64) * cp.asnumpy(
                weights[r]
            )
            assert float(out[c, r]) == pytest.approx(terms.sum(), rel=1e-13)


def test_gram_matches_a_matrix_product(cp):
    from cunibs.uq.run import _gram

    rng = cp.random.default_rng(0)
    v = rng.standard_normal((20_011, 23))
    w = rng.standard_normal((20_011, 23))
    ref = cp.asnumpy(v.T @ w)
    got = _gram(
        v, [(cp.ascontiguousarray(w[:, :1].T), True), (w[:, 1:7], False), (w[:, 7:], False)]
    )
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(got, _gram(v, [(w, False)]))
    sym = _gram(v, [(v, False)], upper=True)
    np.testing.assert_array_equal(sym, sym.T)
    np.testing.assert_allclose(sym, cp.asnumpy(v.T @ v), rtol=1e-12, atol=1e-10)


def test_rhs_parts_are_the_masked_single_part_passes(cp, two_tissue_subject):
    """Every part's RHS from one pass is what a one-part pass masked to that part gives."""
    from cunibs.solver import rhs_assemble_parts

    ctx = two_tissue_subject.context
    rng = np.random.default_rng(1)
    n_tet = int(ctx.tet_nodes.shape[0])
    dadt = cp.asarray(rng.standard_normal((n_tet, 3)).astype(np.float32))
    neg_vc = cp.asarray(-(rng.random(n_tet) + 0.1).astype(np.float32))
    part = cp.asarray(rng.integers(0, 3, n_tet).astype(np.int8))
    stream = cp.cuda.get_current_stream().ptr
    out = cp.empty((3, ctx.n_nodes), dtype=cp.float32)
    rhs_assemble_parts(
        dadt, ctx.g, neg_vc, part, ctx.node2corner_ptr, ctx.node2corner_idx, out, stream
    )
    whole = cp.zeros(n_tet, dtype=cp.int8)
    for q in range(3):
        alone = cp.empty((1, ctx.n_nodes), dtype=cp.float32)
        masked = cp.where(part == q, neg_vc, cp.float32(0.0))
        rhs_assemble_parts(
            dadt, ctx.g, masked, whole, ctx.node2corner_ptr, ctx.node2corner_idx, alone, stream
        )
        np.testing.assert_allclose(
            cp.asnumpy(out[q]), cp.asnumpy(alone[0]), rtol=1e-6, atol=1e-6
        )
