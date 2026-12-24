#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cuda/cmath>

#include <algorithm>
#include <stdexcept>
#include <string>

// The two products of a solve's initial guess, x0 = Q (Q^T b). They stand in for a GEMM, which does
// not promise a column the same digits in every block: here every sum takes its rows and basis
// vectors in an order that does not involve k.

namespace {

// partials[tile][j][c] = sum over the tile's rows of q[r, j] b[r, c], one thread per basis
// vector, blockIdx.y selecting which stretch of them. The row's k values are a broadcast across
// the block, and the block's stretch of q's row is one coalesced read.
template <int K>
__global__ void project_tiles_kernel(const float* __restrict__ q, const float* __restrict__ b,
                                     int n, int m, int tile_rows, float* __restrict__ partials) {
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= m) return;
    const int r0 = blockIdx.x * tile_rows;
    const int r1 = min(n, r0 + tile_rows);
    cuda::std::array<float, K> acc{};
    for (int r = r0; r < r1; ++r) {
        const float qv = q[static_cast<std::int64_t>(r) * m + j];
        const auto bv = load_row<K>(b, r);
#pragma unroll
        for (int c = 0; c < K; ++c) acc[c] = fmaf(qv, bv[c], acc[c]);
    }
    store_row<K>(partials, static_cast<std::int64_t>(blockIdx.x) * m + j, acc);
}

__global__ void project_sum_kernel(const float* __restrict__ partials, int tiles, int count,
                                   float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float s = 0.0f;
    for (int t = 0; t < tiles; ++t) s += partials[static_cast<std::int64_t>(t) * count + i];
    y[i] = s;
}

// Columns of q a block of the expansion stages at a time.
constexpr int kExpandCols = 16;

// out[r][c] = sum over j of q[r, j] y[j][c], basis vectors in order, one thread per row carrying
// all K columns. A thread reading its own row of q would put every lane of a load on a separate
// line, so the block stages kExpandCols columns of its rows at a time through coalesced loads, and
// each thread folds its row from shared memory. The padding column keeps the row reads off one
// bank.
template <int K>
__global__ void __launch_bounds__(kBlock)
    expand_kernel(const float* __restrict__ q, const float* __restrict__ y, int n, int m,
                  float* __restrict__ out) {
    __shared__ float tile[kBlock][kExpandCols + 1];
    const int r0 = blockIdx.x * kBlock;
    cuda::std::array<float, K> acc{};
    for (int j0 = 0; j0 < m; j0 += kExpandCols) {
        const int w = min(kExpandCols, m - j0);
        for (int e = threadIdx.x; e < kBlock * kExpandCols; e += kBlock) {
            const int rr = e / kExpandCols, jj = e % kExpandCols;
            const int row = r0 + rr;
            tile[rr][jj] =
                (row < n && jj < w) ? q[static_cast<std::int64_t>(row) * m + j0 + jj] : 0.0f;
        }
        __syncthreads();
        for (int jj = 0; jj < w; ++jj) {
            const float qv = tile[threadIdx.x][jj];
            const auto yv = load_row<K>(y, j0 + jj);
#pragma unroll
            for (int c = 0; c < K; ++c) acc[c] = fmaf(qv, yv[c], acc[c]);
        }
        __syncthreads();
    }
    const int r = r0 + threadIdx.x;
    if (r < n) store_row<K>(out, r, acc);
}

}  // namespace

void launch_basis_project(const float* q, const float* b, int n, int m, int k, int tiles,
                          float* partials, float* y, cudaStream_t stream) {
    if (n <= 0 || m <= 0) return;
    const int tile_rows = cuda::ceil_div(n, tiles);
    const int threads = std::min(cuda::round_up(m, kWarp), kBlock);
    dispatch<kStageWidths>(k, "basis_project: unsupported block width", [&]<int K>() {
        const dim3 grid(tiles, cuda::ceil_div(m, threads));
        project_tiles_kernel<K><<<grid, threads, 0, stream>>>(q, b, n, m, tile_rows, partials);
    });
    launch_threads(std::int64_t{m} * k, project_sum_kernel, stream, partials, tiles, m * k, y);
}

void launch_basis_expand(const float* q, const float* y, int n, int m, int k, float* out,
                         cudaStream_t stream) {
    dispatch<kStageWidths>(k, "basis_expand: unsupported block width", [&]<int K>() {
        launch_threads(n, expand_kernel<K>, stream, q, y, n, m, out);
    });
}
