// Volume-weighted statistics of |E| over one region, for up to kMaxStageBlock fields per call, and
// the running moments of a sequence of fields.
//
// A quantile is the smallest value that, with everything below it, holds the volume asked for:
// np.quantile's "inverted_cdf", the one it defines for weights. A radix select finds it, by a
// histogram of volume over each digit of the elements that carry the digits already chosen. The
// volumes are integers, so the atomics give the same bits in any order. The floating-point sums
// run over a fixed grid instead, which makes their order the region's alone.
#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cub/block/block_scan.cuh>
#include <cuda/functional>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

using u64 = unsigned long long;

// Three digits cover a key's 33 bits.
constexpr int kDigitBits = 11;
constexpr int kDigits = 3;
constexpr int kBuckets = 1 << kDigitBits;
// Blocks a field's sums are split over, fixed so that their order is.
constexpr int kGrid = 256;
// Volume times the field's departure from a reference value, and times its square; above the centre
// of gravity's threshold, volume times field and its product with the position; then the volume at
// or above each focality threshold.
constexpr int kSumDeparture = 0;
constexpr int kSumCenter = 2;
constexpr int kSumVolume = 6;
constexpr int kSums = kSumVolume + kMaxSummaryQuantiles;

struct Select {
    u64 before;  // volume of the keys below the digits chosen so far
    u64 key;     // those digits
};

struct FieldWork {
    u64 hist[kMaxSummaryQuantiles][kBuckets];
    Select select[kMaxSummaryQuantiles];
    double part[kSums][kGrid];
    u64 peak[kGrid];
};

// float -> uint in the order a radix sort gives floats: -0 below +0, NaN last.
__device__ __forceinline__ unsigned ordered(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float unordered(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// The quantile a finished select found.
__device__ __forceinline__ float found(const Select& s) {
    return unordered(static_cast<unsigned>(s.key >> 1));
}

// What the variance is summed about: a value among the field's keeps that of a near constant one,
// and the lowest quantile asked for is the nearest to the mean.
__device__ __forceinline__ float reference(const FieldWork& field, int nq) {
    float ref = found(field.select[0]);
    for (int q = 1; q < nq; ++q) ref = min(ref, found(field.select[q]));
    return ref;
}

// Atomics on one address queue behind each other, so a warp combines its lanes' first.
__device__ __forceinline__ void warp_histogram_add(u64* hist, unsigned bucket, unsigned v) {
    unsigned left = __ballot_sync(kFullWarp, v != 0u);
    while (left != 0u) {
        const unsigned one = __shfl_sync(kFullWarp, bucket, __ffs(left) - 1);
        left &= ~__ballot_sync(kFullWarp, bucket == one);
        cuda::std::array<unsigned, 1> sum{bucket == one ? v : 0u};
        warp_reduce_sum<kWarp>(sum);
        if (threadIdx.x % kWarp == 0) atomicAdd(&hist[one], static_cast<u64>(sum[0]));
    }
}

__global__ void __launch_bounds__(kBlock)
    stats_digit_kernel(const __grid_constant__ Pack<const float> f, int k, int hists, int n,
                       const int* __restrict__ index, const unsigned* __restrict__ w, int shift,
                       FieldWork* __restrict__ work) {
    const int i = blockIdx.x * kBlock + threadIdx.x;
    const bool in = i < n;
    const int e = in ? index[i] : 0;
    const unsigned wi = in ? w[i] : 0u;
    for (int c = 0; c < k; ++c) {
        const u64 key = static_cast<u64>(ordered(f[c][e])) << 1;
        const unsigned digit = static_cast<unsigned>(key >> shift) & (kBuckets - 1);
        for (int q = 0; q < hists; ++q) {
            const bool carries = key >> (shift + kDigitBits) == work[c].select[q].key;
            warp_histogram_add(work[c].hist[q], digit, carries ? wi : 0u);
        }
    }
}

// A block per select appends the digit whose bucket holds the volume sought, which one bucket does.
__global__ void __launch_bounds__(kBlock)
    stats_pick_kernel(cuda::std::array<u64, kMaxSummaryQuantiles> at, int hists,
                      FieldWork* __restrict__ work) {
    constexpr int kEach = kBuckets / kBlock;
    using Scan = cub::BlockScan<u64, kBlock>;
    __shared__ typename Scan::TempStorage temp;
    FieldWork& field = work[blockIdx.y];
    const int q = blockIdx.x;
    const int first = threadIdx.x * kEach;
    u64 own[kEach], through[kEach];
#pragma unroll
    for (int j = 0; j < kEach; ++j) own[j] = field.hist[min(q, hists - 1)][first + j];
    Scan(temp).InclusiveSum(own, through);
    const Select s = field.select[q];
#pragma unroll
    for (int j = 0; j < kEach; ++j) {
        const u64 to = s.before + through[j], from = to - own[j];
        if (at[q] >= from && at[q] < to) {
            field.select[q] = {from, s.key << kDigitBits | static_cast<unsigned>(first + j)};
        }
    }
}

// The peak is the largest (key, -position), so ties go to the first element and a NaN beats every
// number, as in np.max.
__global__ void __launch_bounds__(kBlock)
    stats_sums_kernel(const __grid_constant__ Pack<const float> f, int n,
                      const int* __restrict__ index, const unsigned* __restrict__ w,
                      const float3* __restrict__ bary, int nq, int anchor, float cog_frac,
                      cuda::std::array<float, kMaxSummaryQuantiles> fracs, int nf,
                      FieldWork* __restrict__ work) {
    FieldWork& field = work[blockIdx.y];
    const float* __restrict__ values = f[blockIdx.y];
    const float ref = reference(field, nq), top = found(field.select[anchor]);
    cuda::std::array<float, kSums> s{};
    u64 peak = 0ull;
    for (std::int64_t i = blockIdx.x * kBlock + threadIdx.x; i < n; i += kGrid * kBlock) {
        const float m = values[index[i]];
        const float v = static_cast<float>(w[i]);
        const float d = m - ref;
        peak = max(peak, static_cast<u64>(ordered(m)) << 32 | ~static_cast<unsigned>(i));
        s[kSumDeparture] = fmaf(v, d, s[kSumDeparture]);
        s[kSumDeparture + 1] = fmaf(v * d, d, s[kSumDeparture + 1]);
        if (m >= cog_frac * top) {
            const float vm = v * m;
            const float3 at = bary[i];
            s[kSumCenter] += vm;
            s[kSumCenter + 1] = fmaf(vm, at.x, s[kSumCenter + 1]);
            s[kSumCenter + 2] = fmaf(vm, at.y, s[kSumCenter + 2]);
            s[kSumCenter + 3] = fmaf(vm, at.z, s[kSumCenter + 3]);
        }
#pragma unroll
        for (int t = 0; t < kMaxSummaryQuantiles; ++t) {
            if (t >= nf) break;
            if (m >= fracs[t] * top) s[kSumVolume + t] += v;
        }
    }
    s = block_fold(s, SumEach{});
    peak = block_fold(peak, cuda::maximum<u64>{});
    if (threadIdx.x != 0) return;
#pragma unroll
    for (int a = 0; a < kSums; ++a) field.part[a][blockIdx.x] = s[a];
    field.peak[blockIdx.x] = peak;
}

__global__ void __launch_bounds__(kBlock)
    stats_finish_kernel(const FieldWork* __restrict__ work, const float3* __restrict__ bary,
                        double total, double scale, int nq, int nf, double* __restrict__ out,
                        int n_out) {
    static_assert(kGrid == kBlock);
    const FieldWork& field = work[blockIdx.x];
    cuda::std::array<double, kSums> s;
#pragma unroll
    for (int a = 0; a < kSums; ++a) s[a] = field.part[a][threadIdx.x];
    s = block_fold(s, SumEach{});
    const u64 peak = block_fold(field.peak[threadIdx.x], cuda::maximum<u64>{});
    if (threadIdx.x != 0) return;
    double* o = out + static_cast<std::int64_t>(blockIdx.x) * n_out;
    const double departure = s[kSumDeparture] / total;
    const float3 at = bary[~static_cast<unsigned>(peak)];
    o[kSummaryPeak] = unordered(static_cast<unsigned>(peak >> 32));
    o[kSummaryPeakLocation] = at.x;
    o[kSummaryPeakLocation + 1] = at.y;
    o[kSummaryPeakLocation + 2] = at.z;
    o[kSummaryMean] = reference(field, nq) + departure;
    // Rounding can take the variance of a constant field below zero.
    o[kSummaryStd] = sqrt(max(0.0, s[kSumDeparture + 1] / total - departure * departure));
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        o[kSummaryCenterOfGravity + a] = s[kSumCenter + 1 + a] / s[kSumCenter];
    }
    for (int q = 0; q < nq; ++q) o[kSummaryQuantiles + q] = found(field.select[q]);
#pragma unroll
    for (int t = 0; t < kMaxSummaryQuantiles; ++t) {
        if (t < nf) o[kSummaryQuantiles + nq + t] = s[kSumVolume + t] / scale;
    }
}

// Welford's update. Plain sums of values and squares would need fp64 to keep a small variance.
__global__ void stats_moments_kernel(const __grid_constant__ Pack<const float> f, int k,
                                     const int* __restrict__ index,
                                     cuda::std::array<float, kMaxStageBlock> inv_count,
                                     float* __restrict__ mean, float* __restrict__ squares, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = index != nullptr ? index[i] : i;
    float m = mean[i], s = squares[i];
#pragma unroll
    for (int c = 0; c < kMaxStageBlock; ++c) {
        if (c >= k) break;
        const float x = f[c][e];
        const float d = x - m;
        m = fmaf(d, inv_count[c], m);
        s = fmaf(d, x - m, s);
    }
    mean[i] = m;
    squares[i] = s;
}

// One block per (ROI, field), so the mean depends on the ROI alone.
__global__ void __launch_bounds__(kBlock)
    roi_means_kernel(const __grid_constant__ Pack<const float> f, const int* __restrict__ roi_ptr,
                     const int* __restrict__ elem, const float* __restrict__ weight, int n_roi,
                     float* __restrict__ out) {
    const int r = blockIdx.x, c = blockIdx.y;
    float s = 0.0f;
    for (int i = roi_ptr[r] + threadIdx.x; i < roi_ptr[r + 1]; i += kBlock) {
        s = fmaf(f[c][elem[i]], weight[i], s);
    }
    s = block_fold(s, cuda::std::plus<float>{});
    if (threadIdx.x == 0) out[static_cast<std::int64_t>(c) * n_roi + r] = s;
}

}  // namespace

std::size_t region_stats_work_size(int k) { return k * sizeof(FieldWork); }

void launch_region_stats(const Pack<const float>& fields, int k, int n, const int* index,
                         const std::uint32_t* w, const float3* bary, std::uint64_t total,
                         double scale, const double* qs, int n_q, int anchor, const double* fracs,
                         int n_f, double cog_frac, void* work, double* out, cudaStream_t stream) {
    if (n < 1) throw std::invalid_argument("region_stats: the region holds no elements");
    if (n_q < 1 || n_q > kMaxSummaryQuantiles || n_f > kMaxSummaryQuantiles) {
        throw std::invalid_argument("region_stats: takes at most " +
                                    std::to_string(kMaxSummaryQuantiles) +
                                    " quantiles, counting the focality anchor, and as many "
                                    "focality fractions");
    }
    if (anchor < 0 || anchor >= n_q) {
        throw std::invalid_argument("region_stats: anchor must name one of the quantiles");
    }
    // Written to reject NaN, which no bucket covers.
    if (!std::all_of(qs, qs + n_q, [](double q) { return q >= 0.0 && q <= 1.0; })) {
        throw std::invalid_argument("region_stats: quantiles must lie in [0, 1]");
    }
    // The last of the units of volume a quantile takes, counted from the smallest key.
    cuda::std::array<u64, kMaxSummaryQuantiles> at{};
    std::transform(qs, qs + n_q, at.begin(), [&](double q) {
        return std::max<u64>(std::llround(q * static_cast<double>(total)), 1) - 1;
    });
    cuda::std::array<float, kMaxSummaryQuantiles> thresholds{};
    std::copy_n(fracs, n_f, thresholds.begin());

    auto* const per_field = static_cast<FieldWork*>(work);
    const auto clear = [&](void* p, std::size_t bytes) {
        check_cuda(cudaMemset2DAsync(p, sizeof(FieldWork), 0, bytes, k, stream), "region_stats",
                   "clear");
    };
    clear(per_field->select, sizeof(per_field->select));
    for (int digit = kDigits - 1; digit >= 0; --digit) {
        // Until a digit is chosen every quantile's histogram is the same one.
        const int hists = digit == kDigits - 1 ? 1 : n_q;
        clear(per_field->hist, hists * sizeof(per_field->hist[0]));
        launch_threads(n, stats_digit_kernel, stream, fields, k, hists, n, index, w,
                       digit * kDigitBits, per_field);
        stats_pick_kernel<<<dim3(n_q, k), kBlock, 0, stream>>>(at, hists, per_field);
    }
    stats_sums_kernel<<<dim3(kGrid, k), kBlock, 0, stream>>>(
        fields, n, index, w, bary, n_q, anchor, static_cast<float>(cog_frac), thresholds, n_f,
        per_field);
    stats_finish_kernel<<<k, kBlock, 0, stream>>>(per_field, bary, static_cast<double>(total),
                                                  scale, n_q, n_f, out,
                                                  kSummaryQuantiles + n_q + n_f);
}

void launch_accumulate_moments(const Pack<const float>& fields, int k, const int* index,
                               int count, float* mean, float* squares, int n,
                               cudaStream_t stream) {
    cuda::std::array<float, kMaxStageBlock> inv_count;
    for (int c = 0; c < kMaxStageBlock; ++c) inv_count[c] = 1.0f / (count + c + 1);
    launch_threads(n, stats_moments_kernel, stream, fields, k, index, inv_count, mean, squares, n);
}

void launch_roi_means(const Pack<const float>& fields, int k, const int* roi_ptr, const int* elem,
                      const float* weight, int n_roi, float* out, cudaStream_t stream) {
    if (n_roi < 1) return;
    roi_means_kernel<<<dim3(n_roi, k), kBlock, 0, stream>>>(fields, roi_ptr, elem, weight, n_roi,
                                                            out);
}
