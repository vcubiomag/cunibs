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
