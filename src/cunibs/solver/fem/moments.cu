#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

// The warm start's guess out (n, k) fp64 = a s^T for an fp32 basis a (n, p) and fp32 coordinates s
// (k, p), staged through shared memory in coalesced loads and summed in term order. The guess only
// seeds the solve, so fp32 rounding of it sits far below the solve tolerance, and it halves the
// bytes and keeps the product off the fp64 pipe.
__global__ void __launch_bounds__(kRowDotRows * kMaxStageBlock)
    row_dot_f32_kernel(const float* __restrict__ a, const float* __restrict__ s,
                       double* __restrict__ out, int n, int p, int k) {
    __shared__ float as[kRowDotRows * kGramMaxCols];
    __shared__ float ss[kMaxStageBlock * kGramMaxCols];
    const std::int64_t r0 = static_cast<std::int64_t>(blockIdx.x) * kRowDotRows;
    const int rows = static_cast<int>(min(static_cast<std::int64_t>(kRowDotRows), n - r0));
    for (int q = threadIdx.x; q < k * p; q += blockDim.x) ss[q] = s[q];
    for (int q = threadIdx.x; q < rows * p; q += blockDim.x) as[q] = a[r0 * p + q];
    __syncthreads();
    for (int q = threadIdx.x; q < rows * k; q += blockDim.x) {
        const int r = q / k;
        const int c = q - r * k;
        float acc = 0.0f;
        for (int t = 0; t < p; ++t) acc = __fmaf_rn(as[r * p + t], ss[c * p + t], acc);
        out[(r0 + r) * k + c] = static_cast<double>(acc);
    }
}

// The pair (a, b) that live entry q of a Gram stands for: entries are numbered row by row, over
// a <= b only with `upper`, so a block's lanes all hold entries that are formed.
__device__ __forceinline__ void gram_pair(int q, int m, int k, bool upper, int& a, int& b) {
    if (!upper) {
        a = q / k;
        b = q - a * k;
        return;
    }
    a = 0;
    while (q >= m - a) {
        q -= m - a;
        ++a;
    }
    b = a + q;
}

__host__ __device__ constexpr int gram_live(int m, int k, bool upper) {
    return upper ? m * (m + 1) / 2 : m * k;
}

// Per-block partial sums of v^T w for a tall, narrow v (n, m) and w (n, k) given as up to
// kGramMaxPieces column pieces, each (n, k_i) or, transposed, (k_i, n). Block b takes row tiles b,
// b + gridDim.x, ... and every entry is summed tile by tile, row by row, so the partials depend on
// the shapes alone.
__global__ void __launch_bounds__(kGramThreads)
    gram_partials_kernel(const double* __restrict__ v, int n, int m, GramPieces w, int k,
                         bool upper, double* __restrict__ part) {
    __shared__ double vs[kGramRows][kGramMaxCols];
    __shared__ double ws[kGramRows][kGramMaxCols];
    constexpr int kPer = kGramMaxCols * kGramMaxCols / kGramThreads;
    const int live = gram_live(m, k, upper);
    double acc[kPer] = {};
    int pa[kPer], pb[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int q = threadIdx.x + j * kGramThreads;
        pa[j] = pb[j] = 0;
        if (q < live) gram_pair(q, m, k, upper, pa[j], pb[j]);
    }
    for (std::int64_t r0 = static_cast<std::int64_t>(blockIdx.x) * kGramRows; r0 < n;
         r0 += static_cast<std::int64_t>(gridDim.x) * kGramRows) {
        for (int q = threadIdx.x; q < kGramRows * m; q += blockDim.x) {
            const int r = q / m;
            vs[r][q - r * m] = r0 + r < n ? v[(r0 + r) * m + (q - r * m)] : 0.0;
        }
        int col = 0;
        for (int i = 0; i < w.n_pieces; ++i) {
            const int kp = w.k[i];
            const double* __restrict__ src = w.ptr[i];
            for (int q = threadIdx.x; q < kGramRows * kp; q += blockDim.x) {
                if (w.transposed[i]) {
                    const int b = q / kGramRows;
                    const int r = q - b * kGramRows;
                    ws[r][col + b] = r0 + r < n ? src[static_cast<std::int64_t>(b) * n + r0 + r] : 0.0;
                } else {
                    const int r = q / kp;
                    const int b = q - r * kp;
                    ws[r][col + b] = r0 + r < n ? src[(r0 + r) * kp + b] : 0.0;
                }
            }
            col += kp;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            // Whole warps past the live entries skip this; each entry sums its rows in order.
            if (threadIdx.x + j * kGramThreads >= live) break;
            double s = acc[j];
            for (int r = 0; r < kGramRows; ++r) s = fma(vs[r][pa[j]], ws[r][pb[j]], s);
            acc[j] = s;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int q = threadIdx.x + j * kGramThreads;
        if (q < live) part[static_cast<std::int64_t>(blockIdx.x) * live + q] = acc[j];
    }
}

// Sums the partials block by block; with `upper` the strict lower triangle mirrors the upper.
__global__ void gram_finish_kernel(const double* __restrict__ part, int m, int k, bool upper,
                                   double* __restrict__ out) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const int live = gram_live(m, k, upper);
    if (q >= live) return;
    int a, b;
    gram_pair(q, m, k, upper, a, b);
    double s = 0.0;
    for (int blk = 0; blk < kGramBlocks; ++blk) s += part[static_cast<std::int64_t>(blk) * live + q];
    out[a * k + b] = s;
    if (upper) out[b * k + a] = s;
}


// A block of draws folded in draw order, so per element the additions are the same whatever
// block width the draws were split into. The fp64 sums are read and written once per block.
__global__ void accumulate_moments_block_kernel(const __grid_constant__ ConstPtrPack magn,
                                                int k, double* __restrict__ sum_e,
                                                double* __restrict__ sumsq_e, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = sum_e[i];
    double q = sumsq_e[i];
    for (int c = 0; c < k; ++c) {
        const double m = static_cast<double>(magn[c][i]);
        s += m;
        q += m * m;
    }
    sum_e[i] = s;
    sumsq_e[i] = q;
}

// out[i, c] = sum_t a[i, t] s[c, t] for a mesh-length, narrow a, one thread per (row, column),
// terms in order. A column's sum is the same loop whatever k is, so a draw's guess does not depend
// on the block it was formed in. Adjacent threads share a row, so its loads coalesce across the k
// columns.
__global__ void row_dot_kernel(const double* __restrict__ a, const double* __restrict__ s,
                               double* __restrict__ out, int n, int p, int k) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(n) * k) return;
    const std::int64_t i = idx / k;
    const int c = static_cast<int>(idx - i * k);
    const double* row = a + i * p;
    const double* sc = s + static_cast<std::int64_t>(c) * p;
    double acc = 0.0;
    for (int t = 0; t < p; ++t) acc = fma(row[t], sc[t], acc);
    out[idx] = acc;
}

}  // namespace

void launch_accumulate_moments_block(const float* const* magn, int k, double* sum_e,
                                     double* sumsq_e, int n, cudaStream_t stream) {
    const ConstPtrPack in = ptr_pack(magn, k);
    launch_threads(n, accumulate_moments_block_kernel, stream, in, k, sum_e, sumsq_e, n);
}

void launch_row_dot(const double* a, const double* s, double* out, int n, int p, int k,
                    cudaStream_t stream) {
    launch_threads(std::int64_t{n} * k, row_dot_kernel, stream, a, s, out, n, p, k);
}

void launch_row_dot_f32(const float* a, const float* s, double* out, int n, int p, int k,
                        cudaStream_t stream) {
    if (p > kGramMaxCols || k > kMaxStageBlock) {
        throw std::invalid_argument("row_dot_f32: at most " + std::to_string(kGramMaxCols) +
                                    " terms and " + std::to_string(kMaxStageBlock) + " columns");
    }
    const int blocks = static_cast<int>(grid_for(n, kRowDotRows));
    row_dot_f32_kernel<<<blocks, kRowDotRows * kMaxStageBlock, 0, stream>>>(a, s, out, n, p, k);
}

std::size_t gram_work_size(int m, int k) {
    return static_cast<std::size_t>(kGramBlocks) * m * k;
}

void launch_gram(const double* v, int n, int m, const GramPieces& w, bool upper, double* work,
                 double* out, cudaStream_t stream) {
    int k = 0;
    for (int i = 0; i < w.n_pieces; ++i) k += w.k[i];
    if (m < 1 || m > kGramMaxCols || k < 1 || k > kGramMaxCols) {
        throw std::invalid_argument("gram: between 1 and " + std::to_string(kGramMaxCols) +
                                    " columns on each side");
    }
    if (upper && k != m) throw std::invalid_argument("gram: the upper triangle needs k == m");
    gram_partials_kernel<<<kGramBlocks, kGramThreads, 0, stream>>>(v, n, m, w, k, upper, work);
    launch_threads(gram_live(m, k, upper), gram_finish_kernel, stream, work, m, k, upper, out);
}
