#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/std/array>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

// The reciprocity field Q(p) = scale * sum_n W_n x (p - r_n) / |p - r_n|^3 at many points, by a
// tree code over the sources.
//
// Q is the curl of three Laplace potentials with charges W_n, so a source cell far enough from a
// group of points acts as its Chebyshev equivalents: weights at the p^3 Chebyshev nodes of the
// cell, the anterpolation of the cell's own (bbFMM), which the same kernel then sums as sources.
// A cell's equivalents come from its points if it is a leaf and from its children's equivalents
// otherwise, so building them reads each source once. A group of points takes a cell as far when
// the two bounding spheres fit within theta of the distance between their centres, recurses into
// the children of one that does not, and sums a leaf that does not directly.
//
// Every group is a fixed cube of space and its interaction lists depend on that cube alone, and
// every sum runs in list order, so a point's value depends neither on the other points sampled
// with it nor on the device.

namespace {

constexpr int kStack = 128;

// A source record: position, then D weight vectors, padded to whole float4s.
template <int D>
__host__ __device__ constexpr int record_floats() {
    return (3 + 3 * D + 3) / 4 * 4;
}

// Chebyshev node i of P on [-1, 1].
template <int P>
__device__ __forceinline__ float cheb_node(int i) {
    return cospif((2.0f * static_cast<float>(i) + 1.0f) / (2.0f * P));
}

// T_m(x) for m < P.
template <int P>
__device__ __forceinline__ void cheb_poly(float x, float (&t)[P]) {
    t[0] = 1.0f;
    if constexpr (P > 1) t[1] = x;
#pragma unroll
    for (int m = 2; m < P; ++m) t[m] = __fmaf_rn(2.0f * x, t[m - 1], -t[m - 2]);
}

// S_P(xi, u) = 1/P + 2/P sum_{m>=1} T_m(xi) T_m(u), with T_m(xi) given.
template <int P>
__device__ __forceinline__ float cheb_s(const float (&txi)[P], float u) {
    float tu[P];
    cheb_poly<P>(u, tu);
    float acc = 0.0f;
#pragma unroll
    for (int m = 1; m < P; ++m) acc = fmaf(txi[m], tu[m], acc);
    return (2.0f * acc + 1.0f) * (1.0f / static_cast<float>(P));
}

// Equivalents exist only for cells of more than K = P^3 points: the traversal sums a smaller cell
// through its points, so nothing reads its equivalents, and slot[c] places a cell's K records after
// the n_src point records (-1 for a small cell). A cell anterpolates each small child's points
// directly and each other child's equivalents. The two agree: S_P(xi, .) has degree P - 1, which
// interpolation at the child's nodes reproduces.
//
// One block per cell, warp w taking child w (or, for a leaf, the w-th share of its points), and
// the warps' sums added in warp order. In a warp, lane l < P^2 owns the line of P nodes
// (l / P, l % P, 0..P-1). Points are staged a lane per point, as S_P(xi_i, u) on every axis and
// the weights, so a lane's work per point is P W FMAs against a few shared loads. A child's
// equivalents lie on its tensor grid of nodes, so their anterpolation is a P x P contraction along
// z in each lane's own line, then along y and x across lanes by shuffles.
constexpr int kEquivWarps = 8;

template <int P, int D>
__host__ __device__ constexpr int equiv_stage_floats() {
    return kWarp * (3 * P + 3 * D);
}

// S_P(xi_k, u) for every node k of P, into s[k * stride].
template <int P>
__device__ __forceinline__ void cheb_s_row(float u, float* s, int stride) {
    float tu[P];
    cheb_poly<P>(u, tu);
#pragma unroll
    for (int k = 0; k < P; ++k) {
        float txi[P];
        cheb_poly<P>(cheb_node<P>(k), txi);
        float acc = 0.0f;
#pragma unroll
        for (int m = 1; m < P; ++m) acc = fmaf(txi[m], tu[m], acc);
        s[k * stride] = (2.0f * acc + 1.0f) * (1.0f / static_cast<float>(P));
    }
}

template <int D>
__device__ __forceinline__ void load_record(const float* rec, std::int64_t j,
                                            float (&v)[record_floats<D>()]) {
    constexpr int R = record_floats<D>();
    const float4* r = reinterpret_cast<const float4*>(rec + j * R);
#pragma unroll
    for (int q = 0; q < R / 4; ++q) {
        const float4 x = r[q];
        v[4 * q] = x.x;
        v[4 * q + 1] = x.y;
        v[4 * q + 2] = x.z;
        v[4 * q + 3] = x.w;
    }
}

template <int P, int D>
__device__ __forceinline__ void anterpolate_points(const float* rec, std::int64_t lo,
                                                   std::int64_t hi, float4 b, float inv,
                                                   int lane, int kx, int ky, float* buf,
                                                   float (&acc)[P][3 * D]) {
    constexpr int W = 3 * D;
    float (*s_s)[3 * P] = reinterpret_cast<float (*)[3 * P]>(buf);
    float (*s_w)[W] = reinterpret_cast<float (*)[W]>(buf + kWarp * 3 * P);
    for (std::int64_t base = lo; base < hi; base += kWarp) {
        const std::int64_t j = base + lane;
        if (j < hi) {
            float r[record_floats<D>()];
            load_record<D>(rec, j, r);
            cheb_s_row<P>((r[0] - b.x) * inv, &s_s[lane][0], 1);
            cheb_s_row<P>((r[1] - b.y) * inv, &s_s[lane][P], 1);
            cheb_s_row<P>((r[2] - b.z) * inv, &s_s[lane][2 * P], 1);
#pragma unroll
            for (int t = 0; t < W; ++t) s_w[lane][t] = r[3 + t];
        }
        __syncwarp();
        const int n = static_cast<int>(min(static_cast<std::int64_t>(kWarp), hi - base));
        for (int i = 0; i < n; ++i) {
            const float sxy = s_s[i][kx] * s_s[i][P + ky];
            float w[W];
#pragma unroll
            for (int t = 0; t < W; ++t) w[t] = s_w[i][t];
#pragma unroll
            for (int z = 0; z < P; ++z) {
                const float sk = sxy * s_s[i][2 * P + z];
#pragma unroll
                for (int t = 0; t < W; ++t) acc[z][t] = fmaf(sk, w[t], acc[z][t]);
            }
        }
        __syncwarp();
    }
}

// The anterpolation of a child's equivalents (K records at child_rec, child box bc) onto the
// cell's nodes, one direction's three weights at a time. sm holds S_P(xi_k, u_a(j)) at
// sm[(a * P + k) * P + j] for the child's node j on axis a.
template <int P, int D>
__device__ __forceinline__ void anterpolate_child(const float* child_rec, float4 bc, float4 b,
                                                  float inv, int lane, int kx, int ky,
                                                  float* sm, float (&acc)[P][3 * D]) {
    constexpr int R = record_floats<D>();
    if (lane < 3 * P) {
        const int a = lane / P, j = lane % P;
        const float c = a == 0 ? bc.x : (a == 1 ? bc.y : bc.z);
        const float p = a == 0 ? b.x : (a == 1 ? b.y : b.z);
        cheb_s_row<P>((__fmaf_rn(bc.w, cheb_node<P>(j), c) - p) * inv, sm + a * P * P + j, P);
    }
    __syncwarp();
    // Lane (kx, ky) first holds the child's line (jx, jy) = (kx, ky), then (jx, ky), then its own.
    const float* line = child_rec + static_cast<std::int64_t>((kx * P + ky) * P) * R;
#pragma unroll
    for (int d = 0; d < D; ++d) {
        float t1[P][3] = {};
#pragma unroll
        for (int jz = 0; jz < P; ++jz) {
            const float* r = line + jz * R + 3 + 3 * d;
            const float w[3] = {r[0], r[1], r[2]};
#pragma unroll
            for (int kz = 0; kz < P; ++kz) {
                const float s = sm[(2 * P + kz) * P + jz];
#pragma unroll
                for (int t = 0; t < 3; ++t) t1[kz][t] = fmaf(s, w[t], t1[kz][t]);
            }
        }
        float t2[P][3] = {};
#pragma unroll
        for (int jy = 0; jy < P; ++jy) {
            const float s = sm[(P + ky) * P + jy];
            const int from = kx * P + jy;
#pragma unroll
            for (int kz = 0; kz < P; ++kz) {
#pragma unroll
                for (int t = 0; t < 3; ++t)
                    t2[kz][t] = fmaf(s, __shfl_sync(kFullWarp, t1[kz][t], from), t2[kz][t]);
            }
        }
        float t3[P][3] = {};
#pragma unroll
        for (int jx = 0; jx < P; ++jx) {
            const float s = sm[kx * P + jx];
            const int from = jx * P + ky;
#pragma unroll
            for (int kz = 0; kz < P; ++kz) {
#pragma unroll
                for (int t = 0; t < 3; ++t)
                    t3[kz][t] = fmaf(s, __shfl_sync(kFullWarp, t2[kz][t], from), t3[kz][t]);
            }
        }
#pragma unroll
        for (int kz = 0; kz < P; ++kz) {
#pragma unroll
            for (int t = 0; t < 3; ++t) acc[kz][3 * d + t] += t3[kz][t];
        }
    }
    __syncwarp();
}

template <int P, int D>
__global__ void __launch_bounds__(kEquivWarps * kWarp)
    qtree_equiv_kernel(const int* __restrict__ cells, const float4* __restrict__ box,
                       const int* __restrict__ pt_lo, const int* __restrict__ pt_hi,
                       const int* __restrict__ child_lo, const int* __restrict__ child_hi,
                       const int* __restrict__ slot, int n_src, float* __restrict__ rec) {
    constexpr int K = P * P * P;
    constexpr int W = D * 3;
    constexpr int R = record_floats<D>();
    constexpr int kStage = equiv_stage_floats<P, D>();
    constexpr int kSum = (kEquivWarps - 1) * P * P * P * W;
    static_assert(P * P <= kWarp, "a lane per (x, y) node line");
    static_assert(R % 4 == 0, "records are whole float4s");
    static_assert(3 * P * P <= kStage, "a warp's S table fits its staging");
    __shared__ float scratch[kEquivWarps * kStage > kSum ? kEquivWarps * kStage : kSum];
    const int warp = static_cast<int>(threadIdx.x / kWarp);
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    float* buf = scratch + warp * kStage;
    const int c = cells[blockIdx.x];
    const float4 b = box[c];
    const int line = min(lane, P * P - 1);
    const int kx = line / P, ky = line % P;
    float acc[P][W] = {};
    const float inv = 1.0f / b.w;
    const int ch_lo = child_lo[c];
    if (ch_lo < 0) {
        const std::int64_t lo = pt_lo[c], n = pt_hi[c] - lo;
        const std::int64_t share = (n + kEquivWarps - 1) / kEquivWarps;
        const std::int64_t a = lo + min(n, share * warp), e = lo + min(n, share * (warp + 1));
        anterpolate_points<P, D>(rec, a, e, b, inv, lane, kx, ky, buf, acc);
    } else if (ch_lo + warp < child_hi[c]) {
        const int ch = ch_lo + warp;
        const int lo = pt_lo[ch], hi = pt_hi[ch];
        if (hi - lo <= K)
            anterpolate_points<P, D>(rec, lo, hi, b, inv, lane, kx, ky, buf, acc);
        else
            anterpolate_child<P, D>(rec + (n_src + static_cast<std::int64_t>(slot[ch]) * K) * R,
                                    box[ch], b, inv, lane, kx, ky, buf, acc);
    }
    __syncthreads();
    if (warp > 0 && lane < P * P) {
        float* out = scratch + (warp - 1) * K * W + lane;
#pragma unroll
        for (int z = 0; z < P; ++z) {
#pragma unroll
            for (int t = 0; t < W; ++t) out[(z * W + t) * P * P] = acc[z][t];
        }
    }
    __syncthreads();
    if (warp != 0 || lane >= P * P) return;
    for (int w = 0; w < kEquivWarps - 1; ++w) {
        const float* in = scratch + w * K * W + lane;
#pragma unroll
        for (int z = 0; z < P; ++z) {
#pragma unroll
            for (int t = 0; t < W; ++t) acc[z][t] += in[(z * W + t) * P * P];
        }
    }
    float4* out = reinterpret_cast<float4*>(
        rec + (n_src + static_cast<std::int64_t>(slot[c]) * K + (kx * P + ky) * P) * R);
#pragma unroll
    for (int z = 0; z < P; ++z) {
        float v[R];
        v[0] = __fmaf_rn(b.w, cheb_node<P>(kx), b.x);
        v[1] = __fmaf_rn(b.w, cheb_node<P>(ky), b.y);
        v[2] = __fmaf_rn(b.w, cheb_node<P>(z), b.z);
#pragma unroll
        for (int t = 0; t < W; ++t) v[3 + t] = acc[z][t];
#pragma unroll
        for (int t = 3 + W; t < R; ++t) v[t] = 0.0f;
#pragma unroll
        for (int q = 0; q < R / 4; ++q)
            out[z * (R / 4) + q] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
    }
}

// Interaction lists, one block per group, as (first record, count) entries. The block pops up to a
// cell per thread off its stack at once and tests them together: a far cell is summed through its K
// equivalents, or through its points when it has no more than K of them; a near leaf through its
// points; an internal cell that is neither pushes its children. Entries and pushes are placed by
// thread order, so a group's list depends on its cube alone. With entries == nullptr only each
// group's entry and source counts are written. A stack that would overflow sets *overflow. The walk
// is a chain of dependent steps, so a group is given a block to make them few.
constexpr int kTraverseWarps = 4;
constexpr int kTraverseBlock = kTraverseWarps * kWarp;
constexpr int kTraverseStack = 6144;

__global__ void __launch_bounds__(kTraverseBlock)
    qtree_traverse_kernel(const float4* __restrict__ groups, int n_groups,
                          const float4* __restrict__ box, const int* __restrict__ pt_lo,
                          const int* __restrict__ pt_hi, const int* __restrict__ child_lo,
                          const int* __restrict__ child_hi, const int* __restrict__ slot,
                          float theta, int n_src, int k_equiv,
                          int* __restrict__ n_entries, int* __restrict__ n_sources,
                          const int* __restrict__ entry_ptr, int2* __restrict__ entries,
                          int* __restrict__ overflow, const int* __restrict__ n_groups_dev) {
    __shared__ int stack[kTraverseStack];
    __shared__ int per_warp[kTraverseWarps][3];
    const int warp = static_cast<int>(threadIdx.x / kWarp);
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    const int tid = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x);
    // A count the device made is read here, so the host need not wait for it.
    if (n_groups_dev != nullptr) n_groups = *n_groups_dev;
    if (g >= n_groups) return;
    const float4 gb = groups[g];
    const unsigned below = (1u << lane) - 1u;
    if (tid == 0) stack[0] = 0;
    int top = 1;
    int n = 0;
    int n_src_g = 0;
    const int e0 = entries != nullptr ? entry_ptr[g] : 0;
    __syncthreads();
    while (top > 0) {
        const int take = min(top, kTraverseBlock);
        top -= take;
        const int c = tid < take ? stack[top + tid] : -1;
        bool emit = false, push = false;
        int first = 0, count = 0, kids_lo = 0, kids = 0;
        if (c >= 0) {
            const float4 b = __ldg(box + c);
            const float dx = b.x - gb.x, dy = b.y - gb.y, dz = b.z - gb.z;
            const float dist = sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
            const int lo = __ldg(pt_lo + c), pts = __ldg(pt_hi + c) - lo;
            const int ch = __ldg(child_lo + c);
            // A cube of half-width h fits in a sphere of radius h sqrt(3).
            if (__fmaf_rn(1.7320508f, b.w, gb.w) <= theta * dist) {
                emit = true;
                first = pts <= k_equiv ? lo : n_src + __ldg(slot + c) * k_equiv;
                count = pts <= k_equiv ? pts : k_equiv;
            } else if (ch < 0) {
                emit = true;
                first = lo;
                count = pts;
            } else {
                push = true;
                kids_lo = ch;
                kids = __ldg(child_hi + c) - ch;
            }
        }
        const unsigned em = __ballot_sync(kFullWarp, emit);
        int offset = kids, c_sum = emit ? count : 0;
        for (int o = 1; o < kWarp; o *= 2) {
            const int x = __shfl_up_sync(kFullWarp, offset, o);
            if (lane >= o) offset += x;
        }
        for (int o = kWarp / 2; o > 0; o /= 2) c_sum += __shfl_xor_sync(kFullWarp, c_sum, o);
        const int total = __shfl_sync(kFullWarp, offset, kWarp - 1);
        offset -= kids;
        if (lane == 0) {
            per_warp[warp][0] = __popc(em);
            per_warp[warp][1] = total;
            per_warp[warp][2] = c_sum;
        }
        __syncthreads();
        int emitted = 0, pushed = 0, at = n + __popc(em & below);
        for (int w = 0; w < kTraverseWarps; ++w) {
            if (w < warp) {
                at += per_warp[w][0];
                offset += per_warp[w][1];
            }
            emitted += per_warp[w][0];
            pushed += per_warp[w][1];
            n_src_g += per_warp[w][2];
        }
        if (emit && entries != nullptr) entries[e0 + at] = make_int2(first, count);
        n += emitted;
        if (top + pushed > kTraverseStack) {
            if (tid == 0) atomicAdd(overflow, 1);
            break;
        }
        if (push) {
            // Pushed last-first, so that the first child comes off first.
            for (int k = 0; k < kids; ++k) stack[top + pushed - 1 - (offset + k)] = kids_lo + k;
        }
        top += pushed;
        __syncthreads();
    }
    if (entries == nullptr && tid == 0) {
        n_entries[g] = n;
        n_sources[g] = n_src_g;
    }
}

// One warp per slice of kSliceSources of a group's sources, kPointsPerLane points per lane
// (striding when a group holds more), a block holding kWarpsPerBlock slices. A warp packs its
// group's entries into its own shared tile, each source staged with W x (s - o) about the group
// centre o, so a pair costs six FMAs per weight set: Q = (sum g W) x (p - o) - sum g W x (s - o).
// Each staged source serves every point of the warp, so its shared loads are spread over 64 pairs.
constexpr int kWarpsPerBlock = 4;
// A group's sources are cut into slices of this many, one warp each: how many slices a group has
// depends on its list alone, so its value does not depend on its company, while a call of a few
// groups still spreads over the device and groups of uneven lists balance.
constexpr int kSliceSources = 2048;
constexpr int kPointsPerLane = 2;
constexpr int kWarpTile = 32;
constexpr int kFlushSources = 512;

template <int D>
__global__ void __launch_bounds__(kWarpsPerBlock * kWarp)
    qtree_eval_kernel(const int* __restrict__ group_lo, const int* __restrict__ group_hi,
                      const float4* __restrict__ groups, int n_groups,
                      const float* __restrict__ points, const float* __restrict__ rec,
                      const int* __restrict__ entry_ptr, const int2* __restrict__ entries,
                      const int* __restrict__ slice_ptr, const std::int64_t* __restrict__ part_off,
                      int n_slices, float* __restrict__ part) {
    constexpr int W = D * 3;
    constexpr int R = record_floats<D>();
    constexpr int PPL = kPointsPerLane;
    // A staged source packs its position, W and W x (s - o) into V float4s, read as V broadcast
    // loads. Rows are padded to an odd number of float4s so that the warp's stores into them stay
    // free of bank conflicts.
    constexpr int V = (3 + 2 * W + 3) / 4;
    constexpr int VS = V | 1;
    __shared__ float4 tile[kWarpsPerBlock][kWarpTile][VS];
    const int warp = static_cast<int>(threadIdx.x / kWarp);
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    const int gw = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (gw >= n_slices) return;
    int g = 0;
    for (int span = n_groups; span > 0;) {
        const int half = span / 2;
        if (slice_ptr[g + half + 1] <= gw) {
            g += half + 1;
            span -= half + 1;
        } else {
            span = half;
        }
    }
    const int slice = gw - slice_ptr[g];
    float4 (*st)[VS] = tile[warp];
    const float4 gb = groups[g];
    const int lo = group_lo[g], hi = group_hi[g];
    const std::int64_t n_part = static_cast<std::int64_t>(hi - lo) * W;
    float* const out = part + part_off[g] + slice * n_part;
    // This warp's sources start kSliceSources * slice into the group's list: find the entry that
    // holds that one, 32 entries at a time.
    const int e_hi = entry_ptr[g + 1];
    int e_first = entry_ptr[g], at_first = 0;
    {
        const int skip = kSliceSources * slice;
        int base = 0;
        for (int e = e_first; e < e_hi; e += kWarp) {
            const int c = e + lane < e_hi ? entries[e + lane].y : 0;
            int incl = c;
            for (int o = 1; o < kWarp; o *= 2) {
                const int x = __shfl_up_sync(kFullWarp, incl, o);
                if (lane >= o) incl += x;
            }
            const unsigned past = __ballot_sync(kFullWarp, base + incl > skip);
            if (past) {
                const int l = __ffs(past) - 1;
                e_first = e + l;
                at_first = skip - (base + __shfl_sync(kFullWarp, incl - c, l));
                break;
            }
            base += __shfl_sync(kFullWarp, incl, kWarp - 1);
        }
    }
    for (int first = lo; first < hi; first += kWarp * PPL) {
        float px[PPL], py[PPL], pz[PPL];
#pragma unroll
        for (int k = 0; k < PPL; ++k) {
            const int i = first + k * kWarp + lane;
            const bool live = i < hi;
            px[k] = live ? points[3 * i] - gb.x : 0.0f;
            py[k] = live ? points[3 * i + 1] - gb.y : 0.0f;
            pz[k] = live ? points[3 * i + 2] - gb.z : 0.0f;
        }
        float aw[PPL][W] = {}, am[PPL][W] = {};
        float sum[PPL][W] = {};
        int since = 0;
        auto flush = [&]() {
#pragma unroll
            for (int k = 0; k < PPL; ++k) {
#pragma unroll
                for (int d = 0; d < D; ++d) {
                    const float* a = aw[k] + 3 * d;
                    const float* m = am[k] + 3 * d;
                    // Keep the cross products unfused: fusing one would round only the other.
                    sum[k][3 * d] += a[1] * pz[k] - a[2] * py[k] - m[0];
                    sum[k][3 * d + 1] += a[2] * px[k] - a[0] * pz[k] - m[1];
                    sum[k][3 * d + 2] += a[0] * py[k] - a[1] * px[k] - m[2];
                }
#pragma unroll
                for (int t = 0; t < W; ++t) aw[k][t] = am[k][t] = 0.0f;
            }
            since = 0;
        };
        // A cursor into the group's entries: entry e, from its source `at` on, until the slice's
        // sources are spent.
        int e = e_first, at = at_first, left = kSliceSources;
        while (e < e_hi && left > 0) {
            int filled = 0;
            while (e < e_hi && filled < kWarpTile && left > 0) {
                const int2 en = entries[e];
                const int take = min(min(en.y - at, kWarpTile - filled), left);
                for (int t = lane; t < take; t += kWarp) {
                    // A record is R / 4 whole float4s, so each lane's is a few vector loads.
                    const float4* r4 = reinterpret_cast<const float4*>(rec) +
                                       (static_cast<std::int64_t>(en.x) + at + t) * (R / 4);
                    float r[R];
#pragma unroll
                    for (int c = 0; c < R / 4; ++c) {
                        const float4 x = __ldg(r4 + c);
                        r[4 * c] = x.x;
                        r[4 * c + 1] = x.y;
                        r[4 * c + 2] = x.z;
                        r[4 * c + 3] = x.w;
                    }
                    const float sx = r[0] - gb.x, sy = r[1] - gb.y, sz = r[2] - gb.z;
                    float v[4 * V] = {};
                    v[0] = sx;
                    v[1] = sy;
                    v[2] = sz;
                    constexpr int mo = 3 + W;
#pragma unroll
                    for (int d = 0; d < D; ++d) {
                        const float wx = r[3 + 3 * d], wy = r[4 + 3 * d], wz = r[5 + 3 * d];
                        v[3 + 3 * d] = wx;
                        v[4 + 3 * d] = wy;
                        v[5 + 3 * d] = wz;
                        v[mo + 3 * d] = wy * sz - wz * sy;
                        v[mo + 3 * d + 1] = wz * sx - wx * sz;
                        v[mo + 3 * d + 2] = wx * sy - wy * sx;
                    }
#pragma unroll
                    for (int c = 0; c < V; ++c) {
                        st[filled + t][c] = make_float4(v[4 * c], v[4 * c + 1], v[4 * c + 2],
                                                        v[4 * c + 3]);
                    }
                }
                filled += take;
                at += take;
                left -= take;
                if (at == en.y) {
                    ++e;
                    at = 0;
                }
            }
            __syncwarp();
#pragma unroll 2
            for (int j = 0; j < filled; ++j) {
                float v[4 * V];
#pragma unroll
                for (int c = 0; c < V; ++c) {
                    const float4 x = st[j][c];
                    v[4 * c] = x.x;
                    v[4 * c + 1] = x.y;
                    v[4 * c + 2] = x.z;
                    v[4 * c + 3] = x.w;
                }
                const float4 sp = make_float4(v[0], v[1], v[2], 0.0f);
                const float* sw = v + 3;
                const float* sm = v + 3 + W;
#pragma unroll
                for (int k = 0; k < PPL; ++k) {
                    const float dx = px[k] - sp.x, dy = py[k] - sp.y, dz = pz[k] - sp.z;
                    const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    // A lattice block can reach into the head, where a node might sit on a source.
                    const float inv = rsqrtf(fmaxf(d2, 1e-6f));
                    const float gw = inv * inv * inv;
#pragma unroll
                    for (int t = 0; t < W; ++t) {
                        aw[k][t] = fmaf(gw, sw[t], aw[k][t]);
                        am[k][t] = fmaf(gw, sm[t], am[k][t]);
                    }
                }
            }
            __syncwarp();
            since += filled;
            if (since >= kFlushSources) flush();
        }
        flush();
#pragma unroll
        for (int k = 0; k < PPL; ++k) {
            const int i = first + k * kWarp + lane;
            if (i < hi) {
#pragma unroll
                for (int t = 0; t < W; ++t) {
                    out[static_cast<std::int64_t>(i - lo) * W + t] = sum[k][t];
                }
            }
        }
    }
}

// out = scale * each group's slices' partials summed in slice order, a block per group: a group's
// slices are read one after another, so few lanes per group would wait on them.
__global__ void qtree_reduce_kernel(const float* __restrict__ part,
                                    const std::int64_t* __restrict__ part_off,
                                    const int* __restrict__ slice_ptr,
                                    const int* __restrict__ group_lo,
                                    const int* __restrict__ group_hi, int n_groups, int w,
                                    double scale, float* __restrict__ out) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= n_groups) return;
    const std::int64_t n = static_cast<std::int64_t>(group_hi[g] - group_lo[g]) * w;
    const int ns = slice_ptr[g + 1] - slice_ptr[g];
    const float* p = part + part_off[g];
    float* o = out + static_cast<std::int64_t>(group_lo[g]) * w;
    for (std::int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        double acc = 0.0;
        for (int s = 0; s < ns; ++s) acc += static_cast<double>(p[s * n + i]);
        o[i] = static_cast<float>(scale * acc);
    }
}

// The adjoint current of every element for every weight set, w_e = -neg_vc[e] (G_e lambda_d) less
// alpha_e direction_d on the ROI, (n_tet, D) float4s with w = 0: the weights feed the fp32 tree, so
// the fp64 work is the potential differences, where the common level of lambda would otherwise eat
// the digits, and the ROI term on the few elements that have one. One thread per element reads its
// corners once for every set.
template <int D>
__global__ void adjoint_element_kernel(const double* __restrict__ lam, int n_nodes,
                                       const int* __restrict__ tet_nodes,
                                       const float* __restrict__ g,
                                       const float* __restrict__ neg_vc, int n_tet,
                                       const int* __restrict__ roi_slot,
                                       const double* __restrict__ roi_alpha,
                                       const double* __restrict__ dirs, float4* __restrict__ w) {
    const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_tet) return;
    const int4 tn = __ldg(reinterpret_cast<const int4*>(tet_nodes) + e);
    const int nodes[4] = {tn.x, tn.y, tn.z, tn.w};
    float gr[3][3];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            gr[i - 1][c] = __ldg(g + (static_cast<std::int64_t>(e) * 4 + i) * 3 + c);
        }
    }
    const float s = -__ldg(neg_vc + e);
    const int r = __ldg(roi_slot + e);
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const double* l = lam + static_cast<std::int64_t>(d) * n_nodes;
        const double l0 = __ldg(l + nodes[0]);
        float diff[3];
#pragma unroll
        for (int i = 1; i < 4; ++i) diff[i - 1] = static_cast<float>(__ldg(l + nodes[i]) - l0);
        float out[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
            out[c] = s * fmaf(diff[0], gr[0][c], fmaf(diff[1], gr[1][c], diff[2] * gr[2][c]));
        if (r >= 0) {
            const double a = roi_alpha[r];
#pragma unroll
            for (int c = 0; c < 3; ++c)
                out[c] = static_cast<float>(
                    __fma_rn(-a, dirs[3 * d + c], static_cast<double>(out[c])));
        }
        w[static_cast<std::int64_t>(e) * D + d] = make_float4(out[0], out[1], out[2], 0.0f);
    }
}

// Record p of the tree: node order[p]'s position src[p], then for every set 1/4 the sum of its
// elements' weights, zero-padded. kRecordLanes lanes per record gather its ~22 corners at once,
// which a thread walking them in turn would wait on one by one, and add them by a fixed butterfly.
constexpr int kRecordWarps = 8;
constexpr int kRecordLanes = 8;

template <int D>
__global__ void __launch_bounds__(kRecordWarps * kWarp)
    adjoint_record_kernel(const float4* __restrict__ w, const int* __restrict__ ptr,
                          const int* __restrict__ idx, const std::int64_t* __restrict__ order,
                          const float* __restrict__ src, int n_src, float* __restrict__ rec) {
    constexpr int R = record_floats<D>();
    const int p = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kRecordLanes);
    const int lane = static_cast<int>(threadIdx.x % kRecordLanes);
    // Whole warps stay to the butterfly; a group past the end adds nothing.
    const int n = p < n_src ? static_cast<int>(__ldg(order + p)) : 0;
    const int k_hi = p < n_src ? __ldg(ptr + n + 1) : 0;
    float v[3 * D] = {};
    for (int k = (p < n_src ? __ldg(ptr + n) : 0) + lane; k < k_hi; k += kRecordLanes) {
        const float4* we = w + static_cast<std::int64_t>(__ldg(idx + k) >> 2) * D;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const float4 x = __ldg(we + d);
            v[3 * d] += x.x;
            v[3 * d + 1] += x.y;
            v[3 * d + 2] += x.z;
        }
    }
#pragma unroll
    for (int o = kRecordLanes / 2; o > 0; o /= 2) {
#pragma unroll
        for (int t = 0; t < 3 * D; ++t) v[t] += __shfl_xor_sync(kFullWarp, v[t], o);
    }
    if (p >= n_src || lane >= R / 4) return;
    float r[R] = {};
#pragma unroll
    for (int c = 0; c < 3; ++c) r[c] = __ldg(src + static_cast<std::int64_t>(p) * 3 + c);
#pragma unroll
    for (int t = 0; t < 3 * D; ++t) r[3 + t] = 0.25f * v[t];
    float4* out = reinterpret_cast<float4*>(rec + static_cast<std::int64_t>(p) * R);
#pragma unroll
    for (int q = 0; q < R / 4; ++q) {
        if (q == lane) out[q] = make_float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
    }
}

// Graded lattices: level l has nx x ny x nz nodes from node offset off (lv, int64 (L, 4)) at
// origin (x0, y0, z0) and spacing s in a map frame (lf, fp64 (L, 4)), and is cut into blocks of
// up to G nodes a side from block offset boff (blk, int64 (L, 4): nbx, nby, nbz, boff). A block's
// nodes are one group, so a node's group, and with it its value, depends on its block
// alone, and no sort is needed to find it.
__device__ __forceinline__ int lattice_level(std::int64_t i, const std::int64_t* t, int n_levels) {
    int l = 0;
    while (l + 1 < n_levels && i >= t[4 * (l + 1) + 3]) ++l;
    return l;
}

// want[i] for an unsampled node a corner of a marked cell (need marks a cell by its lowest
// corner), or within r nodes of one.
__global__ void lattice_want_kernel(const unsigned char* __restrict__ need,
                                    const unsigned char* __restrict__ sampled,
                                    const std::int64_t* __restrict__ lv, int n_levels,
                                    std::int64_t n, int r, unsigned char* __restrict__ want) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (sampled[i]) {
        want[i] = 0;
        return;
    }
    const int l = lattice_level(i, lv, n_levels);
    const std::int64_t nx = lv[4 * l], ny = lv[4 * l + 1], nz = lv[4 * l + 2], off = lv[4 * l + 3];
    const std::int64_t k = i - off, ix = k / (ny * nz), iy = (k / nz) % ny, iz = k % nz;
    unsigned char v = 0;
    for (std::int64_t x = max(ix - 1 - r, std::int64_t{0}); x <= min(ix + r, nx - 1); ++x)
        for (std::int64_t y = max(iy - 1 - r, std::int64_t{0}); y <= min(iy + r, ny - 1); ++y)
            for (std::int64_t z = max(iz - 1 - r, std::int64_t{0}); z <= min(iz + r, nz - 1); ++z)
                v |= need[off + (x * ny + y) * nz + z];
    want[i] = v;
}

struct LatticeBlock {
    int l;
    std::int64_t x0, y0, z0, x1, y1, z1;
};

__device__ __forceinline__ LatticeBlock lattice_block(std::int64_t b, const std::int64_t* lv,
                                                     const std::int64_t* blk, int n_levels,
                                                     int G) {
    const int l = lattice_level(b, blk, n_levels);
    const std::int64_t nby = blk[4 * l + 1], nbz = blk[4 * l + 2], k = b - blk[4 * l + 3];
    LatticeBlock o;
    o.l = l;
    o.x0 = k / (nby * nbz) * G;
    o.y0 = (k / nbz) % nby * G;
    o.z0 = k % nbz * G;
    o.x1 = min(o.x0 + G, lv[4 * l]);
    o.y1 = min(o.y0 + G, lv[4 * l + 1]);
    o.z1 = min(o.z0 + G, lv[4 * l + 2]);
    return o;
}

// packed[b] = (1 << 32 | nodes) for a block with a wanted node, else 0; packed[n_blocks] = 0, so
// that its exclusive sum ends in the totals of groups and nodes. A block is sampled whole: its
// warp sums every source for all of them at once, and a search soon reads the rest.
__global__ void lattice_count_kernel(const unsigned char* __restrict__ want,
                                     const std::int64_t* __restrict__ lv,
                                     const std::int64_t* __restrict__ blk, int n_levels,
                                     std::int64_t n_blocks, int G,
                                     std::int64_t* __restrict__ packed) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b > n_blocks) return;
    if (b == n_blocks) {
        packed[b] = 0;
        return;
    }
    const LatticeBlock o = lattice_block(b, lv, blk, n_levels, G);
    const std::int64_t ny = lv[4 * o.l + 1], nz = lv[4 * o.l + 2], off = lv[4 * o.l + 3];
    bool any = false;
    for (std::int64_t x = o.x0; x < o.x1; ++x)
        for (std::int64_t y = o.y0; y < o.y1; ++y)
            for (std::int64_t z = o.z0; z < o.z1; ++z)
                any |= want[off + (x * ny + y) * nz + z] != 0;
    const std::int64_t count = (o.x1 - o.x0) * (o.y1 - o.y0) * (o.z1 - o.z0);
    packed[b] = any ? (std::int64_t{1} << 32) | count : 0;
}

// Each block to sample becomes group packed_sum[b] >> 32: its bounding sphere about the
// tree centre, and its nodes from packed_sum[b] & 0xffffffff, in block order, as lattice indices
// and positions about the tree centre (fp32). Thread n_blocks writes the totals.
__global__ void lattice_group_kernel(const std::int64_t* __restrict__ lv,
                                     const double* __restrict__ lf,
                                     const std::int64_t* __restrict__ blk, int n_levels,
                                     std::int64_t n_blocks, int G,
                                     const std::int64_t* __restrict__ packed_sum,
                                     const double* __restrict__ origin,
                                     const double* __restrict__ basis,
                                     const double* __restrict__ center,
                                     int* __restrict__ idx, float* __restrict__ pts,
                                     float4* __restrict__ groups, int* __restrict__ group_lo,
                                     int* __restrict__ group_hi, int* __restrict__ totals) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b > n_blocks) return;
    const std::int64_t here = packed_sum[b];
    if (b == n_blocks) {
        totals[0] = static_cast<int>(here >> 32);
        totals[1] = static_cast<int>(here & 0xffffffff);
        return;
    }
    if (packed_sum[b + 1] == here) return;
    const int g = static_cast<int>(here >> 32);
    const int lo = static_cast<int>(here & 0xffffffff);
    const LatticeBlock o = lattice_block(b, lv, blk, n_levels, G);
    const std::int64_t ny = lv[4 * o.l + 1], nz = lv[4 * o.l + 2], off = lv[4 * o.l + 3];
    const double s = lf[4 * o.l + 3];
    auto world = [&](double px, double py, double pz, int c) {
        return __fma_rn(basis[3 * c + 2], pz,
                        __fma_rn(basis[3 * c + 1], py, __fma_rn(basis[3 * c], px, origin[c]))) -
               center[c];
    };
    // The block's centre, and the radius of a full block's nodes, G - 1 spacings a side.
    const double half = 0.5 * (G - 1);
    const double cx = __fma_rn(s, static_cast<double>(o.x0) + half, lf[4 * o.l]);
    const double cy = __fma_rn(s, static_cast<double>(o.y0) + half, lf[4 * o.l + 1]);
    const double cz = __fma_rn(s, static_cast<double>(o.z0) + half, lf[4 * o.l + 2]);
    groups[g] = make_float4(static_cast<float>(world(cx, cy, cz, 0)),
                            static_cast<float>(world(cx, cy, cz, 1)),
                            static_cast<float>(world(cx, cy, cz, 2)),
                            static_cast<float>(1.7320508075688772 * half * s * (1.0 + 1e-6)));
    int j = lo;
    for (std::int64_t x = o.x0; x < o.x1; ++x)
        for (std::int64_t y = o.y0; y < o.y1; ++y)
            for (std::int64_t z = o.z0; z < o.z1; ++z) {
                const std::int64_t i = off + (x * ny + y) * nz + z;
                const double px = __fma_rn(s, static_cast<double>(x), lf[4 * o.l]);
                const double py = __fma_rn(s, static_cast<double>(y), lf[4 * o.l + 1]);
                const double pz = __fma_rn(s, static_cast<double>(z), lf[4 * o.l + 2]);
                idx[j] = static_cast<int>(i);
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    pts[3 * j + c] = static_cast<float>(world(px, py, pz, c));
                }
                ++j;
            }
    group_lo[g] = lo;
    group_hi[g] = j;
}

// Per group up to n_bound: its slices of the evaluation and their partials' size, zero past the
// device's group count so that the sums end in the totals.
__global__ void lattice_plan_kernel(const int* __restrict__ totals, int n_bound,
                                    const int* __restrict__ n_entries,
                                    const int* __restrict__ n_sources,
                                    const int* __restrict__ group_lo,
                                    const int* __restrict__ group_hi, int w,
                                    int* __restrict__ entries_in, int* __restrict__ slices,
                                    std::int64_t* __restrict__ part) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g > n_bound) return;
    if (g >= totals[0]) {
        entries_in[g] = 0;
        slices[g] = 0;
        part[g] = 0;
        return;
    }
    const int ns = max((n_sources[g] + kSliceSources - 1) / kSliceSources, 1);
    entries_in[g] = n_entries[g];
    slices[g] = ns;
    part[g] = static_cast<std::int64_t>(ns) * (group_hi[g] - group_lo[g]) * w;
}

// What the host must know to size the rest: groups, nodes, entries, slices, partials, overflow.
__global__ void lattice_totals_kernel(const int* __restrict__ totals,
                                      const int* __restrict__ entry_ptr,
                                      const int* __restrict__ slice_ptr,
                                      const std::int64_t* __restrict__ part_off,
                                      const int* __restrict__ overflow,
                                      std::int64_t* __restrict__ out) {
    const int ng = totals[0];
    out[0] = ng;
    out[1] = totals[1];
    out[2] = entry_ptr[ng];
    out[3] = slice_ptr[ng];
    out[4] = part_off[ng];
    out[5] = *overflow;
}

// The sampled values, rotated into the map frame (q_map = q_world . basis), into their nodes of
// q (nf floats a node), each node then marked sampled.
__global__ void lattice_store_kernel(const float* __restrict__ res, const int* __restrict__ idx,
                                     int n, int D, int nf, const double* __restrict__ basis,
                                     float* __restrict__ q, unsigned char* __restrict__ sampled) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n * D) return;
    const int node = j / D, d = j % D;
    const float* v = res + static_cast<std::int64_t>(node) * 3 * D + 3 * d;
    const std::int64_t i = idx[node];
    float* o = q + i * nf + 3 * d;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        double acc = 0.0;
#pragma unroll
        for (int c = 0; c < 3; ++c)
            acc = __fma_rn(static_cast<double>(v[c]), basis[3 * c + k], acc);
        o[k] = static_cast<float>(acc);
    }
    if (d == 0) sampled[i] = 1;
}

// The cubic's weights of nodes -1, 0, 1, 2 at a fine node beside node 0: on it, or halfway to 1.
__device__ __forceinline__ float midpoint_weight(int odd, int k) {
    if (!odd) return k == 1 ? 1.0f : 0.0f;
    return k == 0 || k == 3 ? -0.0625f : 0.5625f;
}

// Once the 64 nodes about a lattice cell are sampled, its eight nodes of the lattice of half the
// spacing, a lane each, by the tensor cubic through them. The cell's far nodes are its neighbours',
// whose stencils a marked cell's dilation takes in. Blocks are sampled whole, so the stencil's
// corners stand for it.
__global__ void lattice_refine_kernel(const unsigned char* __restrict__ sampled,
                                      const std::int64_t* __restrict__ lv,
                                      const std::int64_t* __restrict__ fine_off, int n_levels,
                                      std::int64_t n, int nf, const float* __restrict__ q,
                                      float* __restrict__ fine) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = t / 8;
    if (i >= n) return;
    const int l = lattice_level(i, lv, n_levels);
    const std::int64_t nx = lv[4 * l], ny = lv[4 * l + 1], nz = lv[4 * l + 2], off = lv[4 * l + 3];
    const std::int64_t k = i - off, cx = k / (ny * nz), cy = (k / nz) % ny, cz = k % nz;
    if (cx < 1 || cy < 1 || cz < 1 || cx > nx - 3 || cy > ny - 3 || cz > nz - 3) return;
    auto node = [&](std::int64_t x, std::int64_t y, std::int64_t z) {
        return off + (x * ny + y) * nz + z;
    };
    for (int c = 0; c < 8; ++c) {
        if (!sampled[node(cx - 1 + 3 * (c & 1), cy - 1 + 3 * ((c >> 1) & 1),
                          cz - 1 + 3 * (c >> 2))]) {
            return;
        }
    }
    const int ox = static_cast<int>(t & 1), oy = static_cast<int>((t >> 1) & 1),
              oz = static_cast<int>((t >> 2) & 1);
    float4* o = reinterpret_cast<float4*>(
        fine + (fine_off[l] + ((2 * cx + ox) * (2 * ny - 1) + 2 * cy + oy) * (2 * nz - 1) + 2 * cz +
                oz) * nf);
    if (!isnan(o[0].x)) return;
    const int R = nf / 4;
    float sum[12] = {};
    for (int a = 1 - ox; a < 2 + 2 * ox; ++a) {
        const float wa = midpoint_weight(ox, a);
        for (int b = 1 - oy; b < 2 + 2 * oy; ++b) {
            const float wb = wa * midpoint_weight(oy, b);
            for (int c = 1 - oz; c < 2 + 2 * oz; ++c) {
                const float w = wb * midpoint_weight(oz, c);
                const float4* v = reinterpret_cast<const float4*>(q) +
                                  node(cx + a - 1, cy + b - 1, cz + c - 1) * R;
                for (int j = 0; j < R; ++j) {
                    const float4 r = __ldg(v + j);
                    sum[4 * j] = fmaf(w, r.x, sum[4 * j]);
                    sum[4 * j + 1] = fmaf(w, r.y, sum[4 * j + 1]);
                    sum[4 * j + 2] = fmaf(w, r.z, sum[4 * j + 2]);
                    sum[4 * j + 3] = fmaf(w, r.w, sum[4 * j + 3]);
                }
            }
        }
    }
    for (int j = 0; j < R; ++j) {
        o[j] = make_float4(sum[4 * j], sum[4 * j + 1], sum[4 * j + 2], sum[4 * j + 3]);
    }
}

constexpr std::array kTreeOrders = {4, 5};
constexpr std::array kTreeDirections = {1, 3};

}  // namespace

int qtree_record_floats(int n_dir) {
    int r = 0;
    dispatch<kTreeDirections>(n_dir, "qtree: n_dir must be 1 or 3",
                              [&]<int D>() { r = record_floats<D>(); });
    return r;
}

void launch_qtree_equiv(const int* cells, int n_cells, const float* box, const int* pt_lo,
                        const int* pt_hi, const int* child_lo, const int* child_hi,
                        const int* slot, int n_src, int order, int n_dir, float* rec,
                        cudaStream_t stream) {
    if (n_cells <= 0) return;
    dispatch<kTreeOrders>(order, "qtree: order must be 4 or 5", [&]<int P>() {
        dispatch<kTreeDirections>(n_dir, "qtree: n_dir must be 1 or 3", [&]<int D>() {
            qtree_equiv_kernel<P, D><<<n_cells, kEquivWarps * kWarp, 0, stream>>>(
                cells, reinterpret_cast<const float4*>(box), pt_lo, pt_hi, child_lo, child_hi,
                slot, n_src, rec);
        });
    });
}

void launch_adjoint_records(const double* lam, int n_nodes, const int* tet_nodes, const float* g,
                            const float* neg_vc, int n_tet, const int* roi_slot,
                            const double* roi_alpha, const double* dirs, int n_dir,
                            const int* ptr, const int* idx, const std::int64_t* order,
                            const float* src, int n_src, float* rec, cudaStream_t stream) {
    dispatch<kTreeDirections>(n_dir, "adjoint_records: n_dir must be 1 or 3", [&]<int D>() {
        const ScratchBuffer<float4> w = scratch_alloc<float4>(
            static_cast<std::size_t>(n_tet) * D, stream, "adjoint_records", "elements");
        launch_threads(n_tet, adjoint_element_kernel<D>, stream, lam, n_nodes, tet_nodes, g,
                       neg_vc, n_tet, roi_slot, roi_alpha, dirs, w.get());
        adjoint_record_kernel<D>
            <<<grid_for(static_cast<std::int64_t>(n_src) * kRecordLanes, kRecordWarps * kWarp),
               kRecordWarps * kWarp, 0, stream>>>(w.get(), ptr, idx, order, src, n_src, rec);
    });
}

namespace {

// The tree field at points grouped by the caller: groups (center, radius) with points
// [group_lo, group_hi) of pts (about the tree centre), at most n_bound groups, the device's own
// counts of groups and points in totals[0], totals[1]. Traverses, waits once for the sizes,
// evaluates; res holds scale * Q, 3 n_dir floats a point in group order.
struct GroupedField {
    ScratchBuffer<float> res;
    int n_groups = 0;
    int n_points = 0;
};

GroupedField grouped_field(const float4* groups, const int* group_lo, const int* group_hi,
                           int n_bound, const int* totals, const float* pts, const float* box,
                           const int* pt_lo, const int* pt_hi, const int* child_lo,
                           const int* child_hi, const int* slot, float theta, int n_src,
                           int order, const float* rec, int n_dir, double scale,
                           cudaStream_t stream, const char* kOrigin, const int* fault = nullptr) {
    const int w = 3 * n_dir;
    const ScratchBuffer<int> entries_in =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "entries_in");
    const ScratchBuffer<int> slices = scratch_alloc<int>(n_bound + 1, stream, kOrigin, "slices");
    const ScratchBuffer<std::int64_t> part =
        scratch_alloc<std::int64_t>(n_bound + 1, stream, kOrigin, "part");
    const ScratchBuffer<int> entry_ptr =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "entry_ptr");
    const ScratchBuffer<int> slice_ptr =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "slice_ptr");
    const ScratchBuffer<std::int64_t> part_off =
        scratch_alloc<std::int64_t>(n_bound + 1, stream, kOrigin, "part_off");
    std::size_t temp_bytes = 0;
    {
        std::size_t b = 0;
        check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, b, entries_in.get(), entry_ptr.get(),
                                                 n_bound + 1, stream),
                   kOrigin, "scan size");
        temp_bytes = std::max(temp_bytes, b);
        check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, b, part.get(), part_off.get(),
                                                 n_bound + 1, stream),
                   kOrigin, "scan size");
        temp_bytes = std::max(temp_bytes, b);
    }
    const ScratchBuffer<std::byte> temp =
        scratch_alloc<std::byte>(temp_bytes, stream, kOrigin, "temp");
    const ScratchBuffer<int> n_entries =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "n_entries");
    const ScratchBuffer<int> n_sources =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "n_sources");
    const ScratchBuffer<int> overflow = scratch_alloc<int>(1, stream, kOrigin, "overflow");
    zero_async(overflow.get(), 1, stream, kOrigin, "overflow");
    const int k_equiv = order * order * order;
    qtree_traverse_kernel<<<static_cast<unsigned>(n_bound), kTraverseBlock, 0, stream>>>(
        groups, n_bound, reinterpret_cast<const float4*>(box), pt_lo, pt_hi, child_lo,
        child_hi, slot, theta, n_src, k_equiv, n_entries.get(), n_sources.get(), nullptr, nullptr,
        overflow.get(), totals);
    lattice_plan_kernel<<<grid_for(n_bound + 1), kBlock, 0, stream>>>(
        totals, n_bound, n_entries.get(), n_sources.get(), group_lo, group_hi, w,
        entries_in.get(), slices.get(), part.get());
    check_cuda(cub::DeviceScan::ExclusiveSum(temp.get(), temp_bytes, entries_in.get(),
                                             entry_ptr.get(), n_bound + 1, stream),
               kOrigin, "entry scan");
    check_cuda(cub::DeviceScan::ExclusiveSum(temp.get(), temp_bytes, slices.get(), slice_ptr.get(),
                                             n_bound + 1, stream),
               kOrigin, "slice scan");
    check_cuda(cub::DeviceScan::ExclusiveSum(temp.get(), temp_bytes, part.get(), part_off.get(),
                                             n_bound + 1, stream),
               kOrigin, "part scan");
    const ScratchBuffer<std::int64_t> sizes =
        scratch_alloc<std::int64_t>(6, stream, kOrigin, "sizes");
    lattice_totals_kernel<<<1, 1, 0, stream>>>(totals, entry_ptr.get(), slice_ptr.get(),
                                               part_off.get(), overflow.get(), sizes.get());
    std::int64_t host[6];
    int host_fault = 0;
    copy_async(host, sizes.get(), 6, stream, kOrigin, "sizes");
    if (fault != nullptr) copy_async(&host_fault, fault, 1, stream, kOrigin, "fault");
    sync_stream(stream, kOrigin, "sizes");
    if (host_fault != 0)
        throw std::runtime_error(std::string(kOrigin) +
                                 ": a point lies outside the grouping's range.");
    const int ng = static_cast<int>(host[0]);
    const int nn = static_cast<int>(host[1]);
    const std::int64_t total = host[2];
    const int n_slices = static_cast<int>(host[3]);
    const std::int64_t n_part = host[4];
    if (host[5] != 0)
        throw std::runtime_error("lattice_sample: tree traversal outgrew its stack for " +
                                 std::to_string(host[5]) + " groups.");
    GroupedField out;
    out.n_groups = ng;
    out.n_points = nn;
    if (nn == 0) return out;

    const ScratchBuffer<int2> entries = scratch_alloc<int2>(total, stream, kOrigin, "entries");
    qtree_traverse_kernel<<<static_cast<unsigned>(ng), kTraverseBlock, 0, stream>>>(
        groups, ng, reinterpret_cast<const float4*>(box), pt_lo, pt_hi, child_lo, child_hi,
        slot, theta, n_src, k_equiv, n_entries.get(), n_sources.get(), entry_ptr.get(),
        entries.get(), overflow.get(), nullptr);
    out.res = scratch_alloc<float>(static_cast<std::size_t>(nn) * w, stream, kOrigin, "res");
    dispatch<kTreeDirections>(n_dir, "lattice_sample: n_dir must be 1 or 3", [&]<int D>() {
        const ScratchBuffer<float> partials = scratch_alloc<float>(n_part, stream, kOrigin, "part");
        qtree_eval_kernel<D><<<grid_for(n_slices, kWarpsPerBlock), kWarpsPerBlock * kWarp, 0,
                               stream>>>(group_lo, group_hi, groups, ng,
                                         pts, rec, entry_ptr.get(), entries.get(),
                                         slice_ptr.get(), part_off.get(), n_slices,
                                         partials.get());
        qtree_reduce_kernel<<<static_cast<unsigned>(ng), kBlock, 0, stream>>>(
            partials.get(), part_off.get(), slice_ptr.get(), group_lo, group_hi, ng, w,
            scale, out.res.get());
    });
    return out;
}

}  // namespace

std::int64_t launch_lattice_sample(unsigned char* need, unsigned char* sampled, std::int64_t n_all,
                                   const std::int64_t* lv, const double* lf,
                                   const std::int64_t* blk, int n_levels, std::int64_t n_blocks,
                                   int group_nodes, int dilate, const double* origin,
                                   const double* basis, const double* center, const float* box,
                                   const int* pt_lo, const int* pt_hi, const int* child_lo,
                                   const int* child_hi, const int* slot, float theta, int n_src,
                                   int order, const float* rec, int n_dir, double scale, float* q,
                                   int nf, const std::int64_t* fine_off, float* fine,
                                   cudaStream_t stream) {
    constexpr const char* kOrigin = "lattice_sample";
    if (n_all <= 0 || n_blocks <= 0) return 0;
    const int n_bound = static_cast<int>(n_blocks);
    const ScratchBuffer<unsigned char> want =
        scratch_alloc<unsigned char>(n_all, stream, kOrigin, "want");
    lattice_want_kernel<<<grid_for(n_all), kBlock, 0, stream>>>(need, sampled, lv, n_levels, n_all,
                                                                dilate, want.get());
    zero_async(need, static_cast<std::size_t>(n_all), stream, kOrigin, "need");

    const ScratchBuffer<std::int64_t> packed =
        scratch_alloc<std::int64_t>(n_blocks + 1, stream, kOrigin, "packed");
    const ScratchBuffer<std::int64_t> packed_sum =
        scratch_alloc<std::int64_t>(n_blocks + 1, stream, kOrigin, "packed_sum");
    std::size_t temp_bytes = 0;
    check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, packed.get(), packed_sum.get(),
                                             n_blocks + 1, stream),
               kOrigin, "scan size");
    const ScratchBuffer<std::byte> temp =
        scratch_alloc<std::byte>(temp_bytes, stream, kOrigin, "temp");

    lattice_count_kernel<<<grid_for(n_blocks + 1), kBlock, 0, stream>>>(
        want.get(), lv, blk, n_levels, n_blocks, group_nodes, packed.get());
    check_cuda(cub::DeviceScan::ExclusiveSum(temp.get(), temp_bytes, packed.get(), packed_sum.get(),
                                             n_blocks + 1, stream),
               kOrigin, "block scan");

    const ScratchBuffer<int> idx = scratch_alloc<int>(n_all, stream, kOrigin, "idx");
    const ScratchBuffer<float> pts = scratch_alloc<float>(3 * n_all, stream, kOrigin, "pts");
    const ScratchBuffer<float4> groups =
        scratch_alloc<float4>(n_bound + 1, stream, kOrigin, "groups");
    const ScratchBuffer<int> group_lo =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "group_lo");
    const ScratchBuffer<int> group_hi =
        scratch_alloc<int>(n_bound + 1, stream, kOrigin, "group_hi");
    const ScratchBuffer<int> totals = scratch_alloc<int>(2, stream, kOrigin, "totals");
    lattice_group_kernel<<<grid_for(n_blocks + 1), kBlock, 0, stream>>>(
        lv, lf, blk, n_levels, n_blocks, group_nodes, packed_sum.get(), origin, basis,
        center, idx.get(), pts.get(), groups.get(), group_lo.get(), group_hi.get(), totals.get());

    const GroupedField f =
        grouped_field(groups.get(), group_lo.get(), group_hi.get(), n_bound, totals.get(),
                      pts.get(), box, pt_lo, pt_hi, child_lo, child_hi, slot, theta, n_src, order,
                      rec, n_dir, scale, stream, kOrigin);
    const int nn = f.n_points;
    if (nn == 0) return 0;
    lattice_store_kernel<<<grid_for(static_cast<std::int64_t>(nn) * n_dir), kBlock, 0, stream>>>(
        f.res.get(), idx.get(), nn, n_dir, nf, basis, q, sampled);
    launch_threads(n_all * 8, lattice_refine_kernel, stream, sampled, lv, fine_off, n_levels,
                   n_all, nf, q, fine);
    return nn;
}

namespace {

// Each point's group key: its set, then its cube of side group_mm about the tree centre, 16 bits
// a coordinate, so that sorting the keys gathers every group.
constexpr std::int64_t kKeyBias = 1 << 15;

__global__ void at_key_kernel(const double* __restrict__ points, const double* __restrict__ gmm,
                              const std::int64_t* __restrict__ set_id, int n,
                              const double* __restrict__ center,
                              unsigned long long* __restrict__ key, int* __restrict__ index,
                              int* __restrict__ fault) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    unsigned long long k = static_cast<unsigned long long>(set_id[i]);
    bool bad = set_id[i] < 0 || set_id[i] >= kKeyBias;
    for (int c = 0; c < 3; ++c) {
        const std::int64_t cell =
            static_cast<std::int64_t>(floor((points[3 * i + c] - center[c]) / gmm[i])) + kKeyBias;
        bad |= cell < 0 || cell >= 2 * kKeyBias;
        k = (k << 16) | static_cast<unsigned long long>(cell & 0xffff);
    }
    key[i] = k;
    index[i] = i;
    if (bad) *fault = 1;
}

// head[j] = 1 where sorted key j starts a group; head[n] = 0.
__global__ void at_head_kernel(const unsigned long long* __restrict__ key, int n,
                               int* __restrict__ head) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j > n) return;
    head[j] = j < n && (j == 0 || key[j] != key[j - 1]);
}

// Points in sorted order about the tree centre (fp32), and each group's cube (centre, radius)
// and range; totals = (groups, points).
__global__ void at_group_kernel(const double* __restrict__ points, const double* __restrict__ gmm,
                                const int* __restrict__ perm, const int* __restrict__ head,
                                const int* __restrict__ gid, int n,
                                const double* __restrict__ center, float* __restrict__ pts,
                                float4* __restrict__ groups, int* __restrict__ group_lo,
                                int* __restrict__ group_hi, int* __restrict__ totals) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j > n) return;
    if (j == n) {
        totals[0] = gid[n];
        totals[1] = n;
        if (n > 0) group_hi[gid[n] - 1] = n;
        return;
    }
    const int i = perm[j];
    double rel[3];
    for (int c = 0; c < 3; ++c) {
        rel[c] = points[3 * i + c] - center[c];
        pts[3 * j + c] = static_cast<float>(rel[c]);
    }
    if (!head[j]) return;
    const int g = gid[j];
    const double s = gmm[i];
    groups[g] = make_float4(static_cast<float>((floor(rel[0] / s) + 0.5) * s),
                            static_cast<float>((floor(rel[1] / s) + 0.5) * s),
                            static_cast<float>((floor(rel[2] / s) + 0.5) * s),
                            static_cast<float>(0.5 * sqrt(3.0) * s));
    group_lo[g] = j;
    if (g > 0) group_hi[g - 1] = j;
}

__global__ void at_scatter_kernel(const float* __restrict__ res, const int* __restrict__ perm,
                                  int n, int w, float* __restrict__ out) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= static_cast<std::int64_t>(n) * w) return;
    const std::int64_t j = k / w;
    out[static_cast<std::int64_t>(perm[j]) * w + k % w] = res[k];
}

}  // namespace

void launch_qtree_at(const double* points, const double* group_mm, const std::int64_t* set_id,
                     int n, const double* center, const float* box, const int* pt_lo,
                     const int* pt_hi, const int* child_lo, const int* child_hi, const int* slot,
                     float theta, int n_src, int order, const float* rec, int n_dir,
                     double scale, float* out, cudaStream_t stream) {
    constexpr const char* kOrigin = "qtree_at";
    if (n <= 0) return;
    const ScratchBuffer<unsigned long long> key =
        scratch_alloc<unsigned long long>(n, stream, kOrigin, "key");
    const ScratchBuffer<unsigned long long> key_sorted =
        scratch_alloc<unsigned long long>(n, stream, kOrigin, "key_sorted");
    const ScratchBuffer<int> index = scratch_alloc<int>(n, stream, kOrigin, "index");
    const ScratchBuffer<int> perm = scratch_alloc<int>(n, stream, kOrigin, "perm");
    const ScratchBuffer<int> head = scratch_alloc<int>(n + 1, stream, kOrigin, "head");
    const ScratchBuffer<int> gid = scratch_alloc<int>(n + 1, stream, kOrigin, "gid");
    const ScratchBuffer<int> fault = scratch_alloc<int>(1, stream, kOrigin, "fault");
    zero_async(fault.get(), 1, stream, kOrigin, "fault");
    std::size_t sort_bytes = 0, scan_bytes = 0;
    check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, key.get(), key_sorted.get(),
                                               index.get(), perm.get(), n, 0, 64, stream),
               kOrigin, "sort size");
    check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, head.get(), gid.get(), n + 1,
                                             stream),
               kOrigin, "scan size");
    const ScratchBuffer<std::byte> temp =
        scratch_alloc<std::byte>(std::max(sort_bytes, scan_bytes), stream, kOrigin, "temp");
    at_key_kernel<<<grid_for(n), kBlock, 0, stream>>>(points, group_mm, set_id, n, center,
                                                      key.get(), index.get(), fault.get());
    check_cuda(cub::DeviceRadixSort::SortPairs(temp.get(), sort_bytes, key.get(), key_sorted.get(),
                                               index.get(), perm.get(), n, 0, 64, stream),
               kOrigin, "sort");
    at_head_kernel<<<grid_for(n + 1), kBlock, 0, stream>>>(key_sorted.get(), n, head.get());
    check_cuda(cub::DeviceScan::ExclusiveSum(temp.get(), scan_bytes, head.get(), gid.get(), n + 1,
                                             stream),
               kOrigin, "scan");
    const ScratchBuffer<float> pts =
        scratch_alloc<float>(3 * static_cast<std::size_t>(n), stream, kOrigin, "pts");
    const ScratchBuffer<float4> groups = scratch_alloc<float4>(n + 1, stream, kOrigin, "groups");
    const ScratchBuffer<int> group_lo = scratch_alloc<int>(n + 1, stream, kOrigin, "group_lo");
    const ScratchBuffer<int> group_hi = scratch_alloc<int>(n + 1, stream, kOrigin, "group_hi");
    const ScratchBuffer<int> totals = scratch_alloc<int>(2, stream, kOrigin, "totals");
    at_group_kernel<<<grid_for(n + 1), kBlock, 0, stream>>>(
        points, group_mm, perm.get(), head.get(), gid.get(), n, center, pts.get(), groups.get(),
        group_lo.get(), group_hi.get(), totals.get());
    const GroupedField f = grouped_field(groups.get(), group_lo.get(), group_hi.get(), n,
                                         totals.get(), pts.get(), box, pt_lo, pt_hi, child_lo,
                                         child_hi, slot, theta, n_src, order, rec, n_dir, scale,
                                         stream, kOrigin, fault.get());
    const int w = 3 * n_dir;
    at_scatter_kernel<<<grid_for(static_cast<std::int64_t>(n) * w), kBlock, 0, stream>>>(
        f.res.get(), perm.get(), n, w, out);
}
