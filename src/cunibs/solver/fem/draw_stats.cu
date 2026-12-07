// What a conductivity draw's field contributes, for a block of up to kMaxStageBlock draws, in three
// passes over the fields: the running |E| moments, the weighted quantiles of a region, the volume at
// or above a fraction of one of them, and that volume's centre of gravity.
//
// A quantile is found by radix select rather than a sort. Weights are fixed-point integers, so
// every weight sum is exact whatever order it is added in, and the histograms can be built with
// integer atomics and still give the same bits on every run. Pass A accumulates the moments and
// histograms the top kL1Bits of each key. Pass B copies out the elements in each target's bucket
// and its two nonempty neighbours, a small list, on which the remaining 22 key bits are resolved
// and the elements on either side of the target's key are found. The value is then interpolated
// as the sorted summary (summary.cu) does: positions are the midpoints (cw - w / 2) / W of the
// elements in key order, ties in region order. Pass C sums the volume and the centre of gravity at
// or above the threshold, the latter in fp64 over a fixed grid so its order depends on the region
// size alone.
#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cuda/std/array>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

using u64 = unsigned long long;

constexpr int kL1Bits = 10;
constexpr int kL1Buckets = 1 << kL1Bits;
constexpr int kL1Words = kL1Buckets / 32;
constexpr int kLBits = 11;
constexpr int kLBuckets = 1 << kLBits;
constexpr int kPickThreads = 1024;
// The level-one histogram fills most of an SM's shared memory, so one block a SM carries all the
// warps.
constexpr int kPassAThreads = 1024;
// Fixed, so the fp64 centre-of-gravity sums take an order set by the region size alone.
constexpr int kStatsGrid = 512;
constexpr int kCogSums = 4;

using Fields = ConstPtrPack;

struct Fractions {
    double x[kMaxSelectTargets];
};

struct Target {
    unsigned prefix;  // the key bits chosen so far
    int bits;         // how many
    u64 before;       // weight of the keys below the chosen prefix
    u64 group;        // weight of the keys with the chosen prefix
    u64 prev;         // largest (key << 32 | position) below the key, 0 when none
    u64 next;         // smallest (key << 32 | position) above the key, ~0 when none
    unsigned first;   // positions of the first and last element with the key
    unsigned last;
};

// float -> uint in the order a radix sort gives floats: -0 below +0, NaN last.
__device__ __forceinline__ unsigned ordered(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ double unordered(unsigned k) {
    return static_cast<double>(__uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k));
}

__global__ void stats_init_kernel(Target* __restrict__ targets, int n_targets) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_targets) targets[i] = Target{0u, 0, 0ull, 0ull, 0ull, ~0ull, 0xffffffffu, 0u};
}

// Adds `run` to the warp's shared bucket. When all of the warp's contributing lanes are in one
// bucket, the warp adds its total once rather than once per lane into one address.
__device__ __forceinline__ void flush_run(u64* __restrict__ sh, unsigned bucket, u64 run) {
    const unsigned live = __ballot_sync(kFullWarp, run != 0ull);
    if (live == 0u) return;
    const unsigned lead = __shfl_sync(kFullWarp, bucket, __ffs(live) - 1);
    if (__all_sync(kFullWarp, run == 0ull || bucket == lead)) {
        for (int off = kWarp / 2; off > 0; off >>= 1) run += __shfl_down_sync(kFullWarp, run, off);
        if (threadIdx.x % kWarp == 0) atomicAdd(&sh[lead], run);
    } else if (run != 0ull) {
        atomicAdd(&sh[bucket], run);
    }
}

// Pass A over the elements the moments cover (mom_idx, or every element when null): the running
// sums of every draw in draw order, and for those in the region (gm_pos >= 0) the level-one
// histogram. Each lane walks a run of kRun elements a warp apart, so the warp's loads stay
// coalesced, and adds a bucket's weight once per run of it rather than once per element. Integer
// sums, so the order does not matter.
constexpr int kRun = 16;

__global__ void __launch_bounds__(kPassAThreads)
    stats_pass_a_kernel(const __grid_constant__ Fields f, int k, int n_mom,
                        const int* __restrict__ mom_idx, const int* __restrict__ gm_pos,
                        const u64* __restrict__ wq, double* __restrict__ sum_e,
                        double* __restrict__ sumsq_e, bool histogram, u64* __restrict__ hist) {
    extern __shared__ u64 sh[];
    if (histogram) {
        for (int q = threadIdx.x; q < k * kL1Buckets; q += blockDim.x) sh[q] = 0;
        __syncthreads();
    }
    const int lane = threadIdx.x % kWarp;
    const std::int64_t warps = static_cast<std::int64_t>(gridDim.x) * (blockDim.x / kWarp);
    constexpr int kChunk = kWarp * kRun;
    for (std::int64_t chunk = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
         chunk * kChunk < n_mom; chunk += warps) {
        unsigned bucket[kMaxStageBlock];
        u64 run[kMaxStageBlock];
#pragma unroll
        for (int c = 0; c < kMaxStageBlock; ++c) {
            bucket[c] = 0u;
            run[c] = 0ull;
        }
        for (int j = 0; j < kRun; ++j) {
            const std::int64_t i = chunk * kChunk + j * kWarp + lane;
            if (i >= n_mom) break;
            const int e = mom_idx ? mom_idx[i] : static_cast<int>(i);
            const int pos = histogram ? gm_pos[i] : -1;
            const u64 w = pos >= 0 ? wq[pos] : 0ull;
            double s = sum_e[i];
            double q = sumsq_e[i];
#pragma unroll
            for (int c = 0; c < kMaxStageBlock; ++c) {
                if (c >= k) break;
                const float mf = f[c][e];
                const double m = static_cast<double>(mf);
                s += m;
                q = __fma_rn(m, m, q);
                if (pos >= 0) {
                    const unsigned b = ordered(mf) >> (32 - kL1Bits);
                    if (b != bucket[c] && run[c] != 0ull) {
                        atomicAdd(&sh[c * kL1Buckets + bucket[c]], run[c]);
                        run[c] = 0ull;
                    }
                    bucket[c] = b;
                    run[c] += w;
                }
            }
            sum_e[i] = s;
            sumsq_e[i] = q;
        }
        if (histogram) {
#pragma unroll
            for (int c = 0; c < kMaxStageBlock; ++c) {
                if (c < k) flush_run(sh + c * kL1Buckets, bucket[c], run[c]);
            }
        }
    }
    if (histogram) {
        __syncthreads();
        for (int q = threadIdx.x; q < k * kL1Buckets; q += blockDim.x) {
            if (sh[q] != 0) atomicAdd(&hist[q], sh[q]);
        }
    }
}

// One block per target: the bucket holding the target's cumulative weight T = x W, as the last
// nonempty bucket whose weight below it does not pass T, appended to the target's prefix. At level
// one it also marks the bucket and its nearest nonempty neighbours for pass B to copy out.
__global__ void __launch_bounds__(kPickThreads)
    stats_pick_kernel(const u64* __restrict__ hist, int buckets, int bits, bool level_one, int nt,
                      const __grid_constant__ Fractions x, u64 total,
                      Target* __restrict__ targets, unsigned* __restrict__ marks) {
    __shared__ u64 scan[kPickThreads];
    __shared__ int chosen, below_nb, above_nb;
    const int q = blockIdx.x;
    const u64* __restrict__ h = hist + static_cast<std::int64_t>(level_one ? q / nt : q) * buckets;
    const int per = buckets / kPickThreads;
    const int b0 = threadIdx.x * per;
    u64 own = 0;
    for (int j = 0; j < per; ++j) own += h[b0 + j];
    scan[threadIdx.x] = own;
    if (threadIdx.x == 0) {
        chosen = -1;
        below_nb = -1;
        above_nb = buckets;
    }
    __syncthreads();
    // Inclusive Hillis-Steele scan of the per-thread totals; integer sums, so exact.
    for (int off = 1; off < kPickThreads; off <<= 1) {
        const u64 v = threadIdx.x >= off ? scan[threadIdx.x - off] : 0ull;
        __syncthreads();
        scan[threadIdx.x] += v;
        __syncthreads();
    }
    const Target tg = targets[q];
    const double target = x.x[q % nt] * static_cast<double>(total);
    u64 below = tg.before + scan[threadIdx.x] - own;
    int mine = -1;
    for (int j = 0; j < per; ++j) {
        if (h[b0 + j] != 0 && static_cast<double>(below) <= target) mine = b0 + j;
        below += h[b0 + j];
    }
    if (mine >= 0) atomicMax(&chosen, mine);
    __syncthreads();
    if (level_one) {
        for (int j = 0; j < per; ++j) {
            const int b = b0 + j;
            if (h[b] == 0) continue;
            if (b < chosen) atomicMax(&below_nb, b);
            if (b > chosen) atomicMin(&above_nb, b);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned* m = marks + static_cast<std::int64_t>(q / nt) * kL1Words;
            for (const int b : {below_nb, chosen, above_nb}) {
                if (b >= 0 && b < buckets) atomicOr(&m[b / 32], 1u << (b % 32));
            }
        }
    }
    if (mine >= 0 && mine == chosen) {
        u64 at = tg.before + scan[threadIdx.x] - own;
        for (int j = b0; j < mine; ++j) at += h[j];
        Target out = tg;
        out.prefix = (tg.prefix << bits) | static_cast<unsigned>(mine);
        out.bits = tg.bits + bits;
        out.before = at;
        out.group = h[mine];
        targets[q] = out;
    }
}

// Pass B, block row c over the region: the elements of field c whose level-one bucket is marked,
// as (key << 32 | position), appended to the field's list a warp at a time.
__global__ void __launch_bounds__(kBlock)
    stats_pass_b_kernel(const __grid_constant__ Fields f, int n, const int* __restrict__ index,
                        const unsigned* __restrict__ marks, unsigned* __restrict__ count,
                        u64* __restrict__ list) {
    const int c = blockIdx.y;
    __shared__ unsigned m[kL1Words];
    for (int w = threadIdx.x; w < kL1Words; w += blockDim.x) m[w] = marks[c * kL1Words + w];
    __syncthreads();
    const int lane = threadIdx.x % kWarp;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t base = blockIdx.x * static_cast<std::int64_t>(blockDim.x); base < n;
         base += stride) {
        const std::int64_t i = base + threadIdx.x;
        unsigned key = 0u;
        bool keep = false;
        if (i < n) {
            key = ordered(f[c][index[i]]);
            const unsigned b = key >> (32 - kL1Bits);
            keep = (m[b / 32] >> (b % 32)) & 1u;
        }
        const unsigned ballot = __ballot_sync(kFullWarp, keep);
        unsigned at = 0u;
        if (lane == 0 && ballot) at = atomicAdd(&count[c], __popc(ballot));
        at = __shfl_sync(kFullWarp, at, 0);
        if (keep) {
            list[static_cast<std::int64_t>(c) * n + at + __popc(ballot & ((1u << lane) - 1u))] =
                (static_cast<u64>(key) << 32) | static_cast<unsigned>(i);
        }
    }
}

// Levels two and three over the list: an item carrying a target's prefix adds its weight to the
// bucket of its next kLBits bits.
__global__ void __launch_bounds__(kBlock)
    stats_list_hist_kernel(int n, int nt, const unsigned* __restrict__ count,
                           const u64* __restrict__ list, const u64* __restrict__ wq,
                           const Target* __restrict__ targets, u64* __restrict__ hist) {
    const int q = blockIdx.y;
    const int c = q / nt;
    const unsigned prefix = targets[q].prefix;
    const int shift = 32 - targets[q].bits;
    const unsigned len = count[c];
    const u64* __restrict__ items = list + static_cast<std::int64_t>(c) * n;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        const u64 item = items[i];
        const unsigned key = static_cast<unsigned>(item >> 32);
        if ((key >> shift) != prefix) continue;
        const unsigned digit = (key >> (shift - kLBits)) & (kLBuckets - 1);
        atomicAdd(&hist[static_cast<std::int64_t>(q) * kLBuckets + digit],
                  wq[static_cast<unsigned>(item)]);
    }
}

// For each target's key, over the list: the nearest items below and above it and the first and last
// item with it, in (key, position) order. The list holds the key's bucket and both nonempty
// neighbours, so the nearest elements on either side are in it. Max and min combine in any order.
__global__ void __launch_bounds__(kBlock)
    stats_list_neighbors_kernel(int n, int nt, const unsigned* __restrict__ count,
                                const u64* __restrict__ list, Target* __restrict__ targets) {
    const int q = blockIdx.y;
    const int c = q / nt;
    const unsigned key = targets[q].prefix;
    const unsigned len = count[c];
    const u64* __restrict__ items = list + static_cast<std::int64_t>(c) * n;
    u64 prev = 0ull, next = ~0ull;
    unsigned first = 0xffffffffu, last = 0u;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        const u64 item = items[i];
        const unsigned kk = static_cast<unsigned>(item >> 32);
        const unsigned at = static_cast<unsigned>(item);
        if (kk < key) prev = max(prev, item);
        if (kk > key) next = min(next, item);
        if (kk == key) {
            first = min(first, at);
            last = max(last, at);
        }
    }
    for (int off = kWarp / 2; off > 0; off >>= 1) {
        prev = max(prev, __shfl_down_sync(kFullWarp, prev, off));
        next = min(next, __shfl_down_sync(kFullWarp, next, off));
        first = min(first, __shfl_down_sync(kFullWarp, first, off));
        last = max(last, __shfl_down_sync(kFullWarp, last, off));
    }
    if (threadIdx.x % kWarp == 0) {
        if (prev != 0ull) atomicMax(&targets[q].prev, prev);
        if (next != ~0ull) atomicMin(&targets[q].next, next);
        if (first != 0xffffffffu) {
            atomicMin(&targets[q].first, first);
            atomicMax(&targets[q].last, last);
        }
    }
}

// One thread per target: j, the last element whose position does not pass x, is the last element
// before the key, inside the key's group, or its last element, and the value is interpolated
// between j and j + 1 as summary_quantiles_kernel does. The anchor target also sets its field's
// threshold, narrowed to float as the field is.
__global__ void stats_resolve_kernel(const Target* __restrict__ targets, int k, int nt,
                                     const __grid_constant__ Fractions x,
                                     const u64* __restrict__ wq, u64 total, int n_q, int anchor,
                                     double frac, float* __restrict__ threshold,
                                     double* __restrict__ out, int n_out) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= k * nt) return;
    const int c = q / nt;
    const int t = q % nt;
    const Target tg = targets[q];
    // No element carries the key when none of the region is among the elements pass A covers.
    if (tg.first == 0xffffffffu) {
        if (t < n_q) out[static_cast<std::int64_t>(c) * n_out + t] = CUDART_NAN;
        if (t == anchor) threshold[c] = CUDART_NAN_F;
        return;
    }
    const double xq = x.x[t];
    const double total_d = static_cast<double>(total);
    const double target = xq * total_d;
    const double kappa = unordered(tg.prefix);
    const double before = static_cast<double>(tg.before);
    const double end = static_cast<double>(tg.before + tg.group);
    const double w_first = static_cast<double>(wq[tg.first]);
    const double w_last = static_cast<double>(wq[tg.last]);
    double kj = kappa, kj1 = kappa, pj = 0.0, pj1 = 0.0;
    bool interpolate = false;
    if (target < before + 0.5 * w_first) {
        if (tg.prev != 0ull) {
            const unsigned at = static_cast<unsigned>(tg.prev & 0xffffffffu);
            kj = unordered(static_cast<unsigned>(tg.prev >> 32));
            pj = (before - 0.5 * static_cast<double>(wq[at])) / total_d;
            pj1 = (before + 0.5 * w_first) / total_d;
            interpolate = true;
        }
    } else if (target >= end - 0.5 * w_last && tg.next != ~0ull) {
        const unsigned at = static_cast<unsigned>(tg.next & 0xffffffffu);
        kj1 = unordered(static_cast<unsigned>(tg.next >> 32));
        pj = (end - 0.5 * w_last) / total_d;
        pj1 = (end + 0.5 * static_cast<double>(wq[at])) / total_d;
        interpolate = true;
    }
    double v = kj;
    if (interpolate && pj != xq) v = __fma_rn((kj1 - kj) / (pj1 - pj), xq - pj, kj);
    if (t < n_q) out[static_cast<std::int64_t>(c) * n_out + t] = v;
    if (t == anchor) threshold[c] = static_cast<float>(frac * v);
}

// Pass C, per (block, field): the volume at or above the field's threshold (fixed point) and the
// |E|- and volume-weighted barycentre sums over it.
__global__ void __launch_bounds__(kBlock)
    stats_pass_c_kernel(const __grid_constant__ Fields f, int n, const int* __restrict__ index,
                        const u64* __restrict__ wq, const double* __restrict__ w,
                        const double* __restrict__ bary, const float* __restrict__ threshold,
                        u64* __restrict__ volume, double* __restrict__ part) {
    const int c = blockIdx.y;
    const float thr = threshold[c];
    u64 vol = 0ull;
    cuda::std::array<double, kCogSums> s{};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float m = f[c][index[i]];
        if (m >= thr) {
            vol += wq[i];
            const double wm = w[i] * static_cast<double>(m);
            s[0] += wm;
            for (int a = 0; a < 3; ++a) {
                s[1 + a] = fma(wm, bary[3 * static_cast<std::int64_t>(i) + a], s[1 + a]);
            }
        }
    }
    for (int off = kWarp / 2; off > 0; off >>= 1) vol += __shfl_down_sync(kFullWarp, vol, off);
    if (threadIdx.x % kWarp == 0 && vol != 0ull) atomicAdd(&volume[c], vol);
    warp_reduce_sum<kWarp>(s);
    __shared__ double ws[kBlock / kWarp][kCogSums];
    if (threadIdx.x % kWarp == 0) {
        for (int a = 0; a < kCogSums; ++a) ws[threadIdx.x / kWarp][a] = s[a];
    }
    __syncthreads();
    if (threadIdx.x < kCogSums) {
        double v = 0.0;
        for (int wp = 0; wp < kBlock / kWarp; ++wp) v += ws[wp][threadIdx.x];
        part[(static_cast<std::int64_t>(c) * kCogSums + threadIdx.x) * gridDim.x + blockIdx.x] = v;
    }
}

__global__ void __launch_bounds__(kBlock)
    stats_finish_kernel(const u64* __restrict__ volume, const double* __restrict__ part,
                        double scale, int n_q, double* __restrict__ out, int n_out) {
    const int c = blockIdx.x;
    __shared__ double sdata[kBlock];
    double t[kCogSums];
    for (int a = 0; a < kCogSums; ++a) {
        double v = 0.0;
        for (int b = threadIdx.x; b < kStatsGrid; b += kBlock) {
            v += part[(static_cast<std::int64_t>(c) * kCogSums + a) * kStatsGrid + b];
        }
        t[a] = block_tree_sum(v, sdata);
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    double* o = out + static_cast<std::int64_t>(c) * n_out;
    o[n_q] = static_cast<double>(volume[c]) / scale;
    for (int a = 0; a < 3; ++a) o[n_q + 1 + a] = t[1 + a] / t[0];
}

// One block per (ROI, draw): the volume-weighted mean of the draw's field over the ROI, summed by
// each thread in element order and then by a fixed tree, so it depends on the ROI alone.
__global__ void __launch_bounds__(kBlock)
    roi_means_kernel(const __grid_constant__ Fields f, const int* __restrict__ roi_ptr,
                     const int* __restrict__ elem, const double* __restrict__ weight, int n_roi,
                     double* __restrict__ out) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    __shared__ double sdata[kBlock];
    double s = 0.0;
    for (int i = roi_ptr[r] + threadIdx.x; i < roi_ptr[r + 1]; i += kBlock) {
        s = fma(static_cast<double>(f[c][elem[i]]), weight[i], s);
    }
    s = block_tree_sum(s, sdata);
    if (threadIdx.x == 0) out[static_cast<std::int64_t>(c) * n_roi + r] = s;
}

struct Workspace {
    u64* hist1;
    unsigned* marks;
    unsigned* count;
    u64* list;
    u64* hist;
    Target* targets;
    u64* volume;
    double* part;
    float* threshold;
};

Workspace lay_out(Bump& bump, int k, int nt, int n) {
    const auto ks = static_cast<std::size_t>(k);
    return {
        .hist1 = bump.take<u64>(ks * kL1Buckets),
        .marks = bump.take<unsigned>(ks * kL1Words),
        .count = bump.take<unsigned>(ks),
        .list = bump.take<u64>(ks * n),
        .hist = bump.take<u64>(ks * nt * kLBuckets),
        .targets = bump.take<Target>(ks * nt),
        .volume = bump.take<u64>(ks),
        .part = bump.take<double>(ks * kCogSums * kStatsGrid),
        .threshold = bump.take<float>(ks),
    };
}

}  // namespace

std::size_t draw_stats_work_size(int k, int n_targets, int n) {
    Bump sizing(nullptr);
    lay_out(sizing, k, n_targets, n);
    return sizing.bytes();
}

void launch_draw_stats(const float* const* fields, int k, int n_mom, const int* mom_idx,
                       const int* gm_pos, double* sum_e, double* sumsq_e, int n,
                       const int* index, const std::uint64_t* wq, const double* w,
                       const double* bary, std::uint64_t total, double scale, const double* qs,
                       int nt, int n_q, int anchor, double frac, void* work,
                       std::size_t work_bytes, double* out, cudaStream_t stream) {
    if (k < 1 || k > kMaxStageBlock) throw std::invalid_argument("draw_stats: bad k");
    const bool region = n > 0;
    if (region && (n_q < 1 || n_q > nt || nt > kMaxSelectTargets || anchor < 0 || anchor >= nt)) {
        throw std::invalid_argument("draw_stats: between 1 and " +
                                    std::to_string(kMaxSelectTargets) +
                                    " quantiles, counting the anchor");
    }
    // Written to reject NaN, for which no bucket would be chosen.
    if (region && !std::all_of(qs, qs + nt, [](double q) { return q >= 0.0 && q <= 1.0; })) {
        throw std::invalid_argument("draw_stats: quantiles must lie in [0, 1]");
    }
    Bump bump(static_cast<std::byte*>(work));
    const Workspace ws = lay_out(bump, k, region ? nt : 0, n);
    if (work_bytes < bump.bytes()) throw std::invalid_argument("draw_stats: workspace too small");
    const auto [hist1, marks, count, list, hist, targets, volume, part, threshold] = ws;
    const auto* wq_u = reinterpret_cast<const u64*>(wq);
    const Fields f = ptr_pack(fields, k);

    const std::size_t smem = region ? sizeof(u64) * k * kL1Buckets : 0;
    if (region) {
        // hist1 through count are laid out back to back, so one memset clears them.
        check_cuda(cudaMemsetAsync(hist1, 0, sizeof(u64) * (list - hist1), stream), "draw_stats",
                   "zero");
        check_cuda(cudaMemsetAsync(volume, 0, sizeof(u64) * k, stream), "draw_stats", "zero");
        launch_threads(k * nt, stats_init_kernel, stream, targets, k * nt);
        // The limit belongs to the kernel, not the call, so every call sets the widest block's:
        // threads at different widths then never lower it under one another's launch.
        check_cuda(cudaFuncSetAttribute(stats_pass_a_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(sizeof(u64) * kMaxStageBlock * kL1Buckets)),
                   "draw_stats", "shared memory");
    }
    if (n_mom > 0) {
        stats_pass_a_kernel<<<kStatsGrid, kPassAThreads, smem, stream>>>(
            f, k, n_mom, mom_idx, gm_pos, wq_u, sum_e, sumsq_e, region, hist1);
    }
    if (!region) return;
    Fractions x{};
    for (int t = 0; t < nt; ++t) x.x[t] = qs[t];
    const int n_out = n_q + 4;
    stats_pick_kernel<<<k * nt, kPickThreads, 0, stream>>>(hist1, kL1Buckets, kL1Bits, true, nt, x,
                                                           total, targets, marks);
    stats_pass_b_kernel<<<dim3(kStatsGrid, k), kBlock, 0, stream>>>(f, n, index, marks, count,
                                                                    list);
    for (int level = 0; level < 2; ++level) {
        check_cuda(cudaMemsetAsync(hist, 0, sizeof(u64) * k * nt * kLBuckets, stream),
                   "draw_stats", "zero");
        stats_list_hist_kernel<<<dim3(kStatsGrid / 4, k * nt), kBlock, 0, stream>>>(
            n, nt, count, list, wq_u, targets, hist);
        stats_pick_kernel<<<k * nt, kPickThreads, 0, stream>>>(hist, kLBuckets, kLBits, false, nt,
                                                               x, total, targets, marks);
    }
    stats_list_neighbors_kernel<<<dim3(kStatsGrid / 4, k * nt), kBlock, 0, stream>>>(
        n, nt, count, list, targets);
    launch_threads(k * nt, stats_resolve_kernel, stream, targets, k, nt, x, wq_u, total, n_q,
                   anchor, frac, threshold, out, n_out);
    stats_pass_c_kernel<<<dim3(kStatsGrid, k), kBlock, 0, stream>>>(f, n, index, wq_u, w, bary,
                                                                   threshold, volume, part);
    stats_finish_kernel<<<k, kBlock, 0, stream>>>(volume, part, scale, n_q, out, n_out);
}

void launch_roi_means(const float* const* fields, int k, const int* roi_ptr, const int* elem,
                      const double* weight, int n_roi, double* out, cudaStream_t stream) {
    if (k < 1 || k > kMaxStageBlock) throw std::invalid_argument("roi_means: bad k");
    if (n_roi < 1) return;
    const Fields f = ptr_pack(fields, k);
    roi_means_kernel<<<dim3(n_roi, k), kBlock, 0, stream>>>(f, roi_ptr, elem, weight, n_roi, out);
}
