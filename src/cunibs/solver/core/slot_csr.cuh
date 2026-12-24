#pragma once
#include "core/common.hpp"
#include "core/device_math.cuh"

#include <cuda/std/array>

#include <cstdint>

// The layout of the sparse operators the solve streams: the CG's and every V-cycle level's. Each is
// a conductivity operator, whose rows sum to zero, so a row's product is
//     (A x)_i = sum_{j != i} a_ij (x_j - x_i)
// and the diagonal is not stored. The difference form is what makes fp32 enough: summed as a_ij x_j
// the terms of a smooth x cancel down to a small fraction of their size, and their rounding leaves
// A x with a relative error near 1e-5.
//
// A node's neighbours sit close to it in the spatially ordered numbering, so a column is one 16-bit
// slot holding its offset from the row, which covers 96% of a head mesh's nonzeros. The rest are
// the jumps a space-filling curve makes across its own cell boundaries. Such a column takes two
// consecutive slots of 14 bits each, tagged in the top two bits:
//     00, 11   near: the offset, in [-16384, 16383]
//     10       far, high half
//     01       far, low half
// A low-half slot decodes to its own row, so the difference it multiplies is exactly zero.

constexpr int kSlotNearMin = -16384;
constexpr int kSlotNearMax = 16383;
constexpr int kSlotHalfBits = 14;
constexpr int kSlotHalfMask = (1 << kSlotHalfBits) - 1;
// Columns a far pair can address.
constexpr std::int64_t kSlotMaxColumns = std::int64_t{1} << (2 * kSlotHalfBits);

__device__ __forceinline__ bool slot_is_near(int row, int col) {
    return col - row >= kSlotNearMin && col - row <= kSlotNearMax;
}

// The column of a slot of `row` that holds c, given the slot after it. Selects throughout, since a
// branch per slot costs the products more than the arithmetic it skips.
__device__ __forceinline__ int slot_column(int row, int c, int next) {
    const int pair = ((c & kSlotHalfMask) << kSlotHalfBits) | (next & kSlotHalfMask);
    const int col = c >= kSlotNearMin ? row + c : pair;
    return c > kSlotNearMax ? row : col;
}

// Four consecutive elements read in one load, V being their vector type. They stay as loaded: an
// element decoded where it is used holds fewer registers than four decoded ahead.
template <typename V>
struct Quad {
    V v;
    __device__ __forceinline__ explicit Quad(const void* p) : v(*static_cast<const V*>(p)) {}
    __device__ __forceinline__ auto operator[](int u) const {
        return u == 0 ? v.x : u == 1 ? v.y : u == 2 ? v.z : v.w;
    }
};
constexpr int kQuad = 4;

// Rows of K values a lane gathers before it folds the first. More of them hide more latency, but
// each holds its values in registers, and past some 32 registers a thread fewer warps fit on an SM.
template <int K>
constexpr int kRowsInFlight = K <= 2 ? 4 : 2;

// Every TPR-th aligned quad of a row's slots [begin, end) from the s-th, summed as
// weights(j)(u)[c] (x_j - x_i)[c] for K columns, u being a slot's place in the quad at j and
// load(node) x's K values there. The quad at either end of the row can hold slots of the next one
// along. They read as the row's own node, whose difference is exactly zero.
template <int K, int TPR, typename Load, typename Weights>
__device__ __forceinline__ cuda::std::array<float, K> slot_sum(
    const std::int16_t* __restrict__ cols, int begin, int end, int row, int s, Load&& load,
    Weights&& weights) {
    constexpr int kFlight = kRowsInFlight<K>;
    const auto xi = load(row);
    cuda::std::array<float, K> sum{};
    for (int j = (begin & -kQuad) + kQuad * s; j < end; j += kQuad * TPR) {
        const Quad<short4> c(cols + j);
        const int after = c[3] < kSlotNearMin ? cols[j + kQuad] : 0;
        const auto weight = weights(j);
#pragma unroll
        for (int h = 0; h < kQuad; h += kFlight) {
            cuda::std::array<float, K> w[kFlight], xj[kFlight];
#pragma unroll
            for (int f = 0; f < kFlight; ++f) {
                const int u = h + f;
                const bool own = j + u >= begin && j + u < end;
                const int col = slot_column(row, c[u], u < 3 ? c[u + 1] : after);
                w[f] = weight(u);
                xj[f] = load(own ? col : row);
            }
#pragma unroll
            for (int f = 0; f < kFlight; ++f) {
#pragma unroll
                for (int k = 0; k < K; ++k) sum[k] = fmaf(w[f][k], xj[f][k] - xi[k], sum[k]);
            }
        }
    }
    return sum;
}

// A thread's part in a kernel that sums over the entries of each of n rows, for K columns with TPR
// threads to a row. A thread carries at most four columns, which is what one load returns. A row of
// eight is split between adjacent threads, which then read each cache line once between them where
// one thread would read it twice, and each takes two threads' shares of the entries. So a column's
// sum has the same order at every K, and a placement the same field at every block width.
template <int K, int TPR>
struct RowLane {
    static constexpr int kColumns = K < 4 ? K : 4;
    static constexpr int kHalves = K / kColumns;
    using Values = cuda::std::array<float, kColumns>;

    int row, lane, half;
    bool in;

    __device__ __forceinline__ explicit RowLane(int n) {
        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        row = i / TPR;
        lane = i % TPR;
        half = lane % kHalves;
        in = row < n;
    }

    // The thread's columns of node's row of a (n, K) array.
    __device__ __forceinline__ Values load(const float* p, int node) const {
        return load_row<kColumns>(p, std::int64_t{node} * kHalves + half);
    }
    __device__ __forceinline__ void store(float* p, const Values& v) const {
        store_row<kColumns>(p, std::int64_t{row} * kHalves + half, v);
    }

    // Whether the thread is one of those that sum() leaves the row's total in.
    __device__ __forceinline__ bool leads() const { return in && lane < kHalves; }

    // share(s) is the sum over every TPR-th entry of the row from the s-th on.
    template <typename Share>
    __device__ __forceinline__ Values sum(Share&& share) const {
        Values total{};
        if (in) {
            total = share(lane / kHalves);
            if constexpr (kHalves == 2) {
                const Values rest = share(lane / 2 + TPR / 2);
#pragma unroll
                for (int c = 0; c < kColumns; ++c) total[c] += rest[c];
            }
        }
        warp_reduce_sum<TPR, kHalves>(total);
        return total;
    }
};

// Folds the threads' values for K columns into one partial per column and block, [column][block]. A
// thread holds all K, or the half its RowLane carries. The tree within a warp runs in the values'
// own precision, since fp64 runs at a sixty-fourth of fp32 on a GeForce part. Its order is fixed
// and the same at every K, which is what makes a solve repeat from run to run and across block
// widths.
template <int K, typename T, cuda::std::size_t C>
__device__ __forceinline__ void block_partials(cuda::std::array<T, C>& v,
                                               double* __restrict__ partials, int n_blocks) {
    constexpr int kWarps = kBlock / kWarp;
    constexpr int kHalves = K / C;
    __shared__ T s[kWarps][K];
    warp_reduce_sum<kWarp, kHalves>(v);
    if (const int half = threadIdx.x % kWarp; half < kHalves) {
#pragma unroll
        for (int c = 0; c < K / kHalves; ++c) s[threadIdx.x / kWarp][half * C + c] = v[c];
    }
    __syncthreads();
    if (threadIdx.x < K) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) total += s[w][threadIdx.x];
        partials[static_cast<std::int64_t>(threadIdx.x) * n_blocks + blockIdx.x] = total;
    }
}
