#include "amg/block_cg.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "core/slot_csr.cuh"

#include <cuda/std/functional>

#include <cstdint>

namespace {

// Rows a thread of an fp64 reduction adds up itself. Each then costs one addition, where a tree
// over the lanes of a warp costs five whatever they hold, and fp64 runs at a sixty-fourth of fp32
// on a GeForce part.
constexpr int kRowsPerThread = 8;

// (A x)_row in fp32.
template <int K, bool AFFINE>
__device__ __forceinline__ auto row_product(const SlotOperator& a, const RowLane<K, kFineTpr>& at,
                                            const float* __restrict__ x) {
    constexpr int kColumns = RowLane<K, kFineTpr>::kColumns;
    const auto product = [&](auto&& weights) {
        return at.sum([&](int s) {
            return slot_sum<kColumns, kFineTpr>(
                a.cols, a.ptr[at.row], a.ptr[at.row + 1], at.row, s,
                [&](int node) { return at.load(x, node); }, weights);
        });
    };
    if constexpr (AFFINE) {
        return product([&](int j) {
            return [&, v = Quad<float4>(a.vals + j), term = Quad<uchar4>(a.terms + j)](int u) {
                auto w = load_row<kColumns>(a.sigma,
                                            term[u] * (kMaxStageBlock / kColumns) + at.half);
#pragma unroll
                for (int c = 0; c < kColumns; ++c) w[c] *= v[u];
                return w;
            };
        });
    } else {
        return product([&](int j) {
            return [v = Quad<float4>(a.vals + j)](int u) {
                cuda::std::array<float, kColumns> w;
                w.fill(v[u]);
                return w;
            };
        });
    }
}

// The total of column c's partials, in thread 0.
__device__ __forceinline__ double column_total(const double* __restrict__ partials, int n_blocks,
                                               int c) {
    double local = 0.0;
    for (int b = threadIdx.x; b < n_blocks; b += kBlock) {
        local += partials[static_cast<std::int64_t>(c) * n_blocks + b];
    }
    return block_fold(local, cuda::std::plus<double>{});
}

// (A x)_row in fp64. Each run of one part's slots is summed as sum_j v_j x_j - x_i sum_j v_j and
// then scaled, which takes one fp64 operation per slot and column where the difference form takes
// three. What cancels in it costs fp64 nothing that matters.
template <int K, bool AFFINE>
__device__ __forceinline__ cuda::std::array<double, K> exact_product(
    const SlotOperator& a, int row, const double* __restrict__ x) {
    const auto xi = load_row<K>(x, row);
    const int end = a.ptr[row + 1];
    cuda::std::array<double, K> sum{};
    for (int j = a.ptr[row]; j < end;) {
        const int term = AFFINE ? a.terms[j] : 0;
        cuda::std::array<double, K> run{};
        double weight = 0.0;
        for (; j < end && (!AFFINE || a.terms[j] == term); ++j) {
            const double v = a.vals[j];
            const int slot = a.cols[j];
            const int next = slot < kSlotNearMin ? a.cols[j + 1] : 0;
            const auto xj = load_row<K>(x, slot_column(row, slot, next));
            weight += v;
#pragma unroll
            for (int c = 0; c < K; ++c) run[c] = fma(v, xj[c], run[c]);
        }
#pragma unroll
        for (int c = 0; c < K; ++c) {
            const double s = AFFINE ? a.sigma[term * kMaxStageBlock + c] : 1.0;
            sum[c] = fma(s, fma(-weight, xi[c], run[c]), sum[c]);
        }
    }
    return sum;
}

template <int K, bool AFFINE>
__global__ void __launch_bounds__(kBlock)
    residual_kernel(int n, SlotOperator a, const float* __restrict__ b,
                    const double* __restrict__ mean, const double* __restrict__ x,
                    float* __restrict__ r, double* __restrict__ partials, int n_blocks) {
    // In fp64: a b too small for its squares to be fp32 numbers must not pass for zero.
    cuda::std::array<double, K> sq{};
    const int begin = blockIdx.x * kBlock * kRowsPerThread + threadIdx.x;
    const int end = min(n, begin + kBlock * kRowsPerThread);
    for (int row = begin; row < end; row += kBlock) {
        cuda::std::array<double, K> ax{};
        if (x != nullptr) ax = exact_product<K, AFFINE>(a, row, x);
        const auto bv = load_row<K>(b, row);
        cuda::std::array<float, K> rv;
#pragma unroll
        for (int c = 0; c < K; ++c) {
            const double d = (bv[c] - mean[c]) - ax[c];
            rv[c] = static_cast<float>(d);
            sq[c] = fma(d, d, sq[c]);
        }
        store_row<K>(r, row, rv);
    }
    block_partials<K>(sq, partials, n_blocks);
}

template <int K, bool AFFINE>
__global__ void __launch_bounds__(kBlock)
    apply_kernel(int n, SlotOperator a, const float* __restrict__ x, float* __restrict__ y,
                 double* __restrict__ partials, int n_blocks) {
    const RowLane<K, kFineTpr> at(n);
    const auto sum = row_product<K, AFFINE>(a, at, x);
    typename RowLane<K, kFineTpr>::Values dot{};
    if (at.leads()) {
        at.store(y, sum);
        const auto xv = at.load(x, at.row);
#pragma unroll
        for (int c = 0; c < at.kColumns; ++c) dot[c] = xv[c] * sum[c];
    }
    block_partials<K>(dot, partials, n_blocks);
}

template <int K>
__global__ void sum_kernel(int n, const float* __restrict__ b, double* __restrict__ partials,
                           int n_blocks) {
    cuda::std::array<double, K> sum{};
    const int begin = blockIdx.x * kBlock * kRowsPerThread + threadIdx.x;
    const int end = min(n, begin + kBlock * kRowsPerThread);
    for (int row = begin; row < end; row += kBlock) {
        const auto bv = load_row<K>(b, row);
#pragma unroll
        for (int c = 0; c < K; ++c) sum[c] += bv[c];
    }
    block_partials<K>(sum, partials, n_blocks);
}

template <int K>
__global__ void update_r_kernel(int n, const float* __restrict__ alpha,
                                const float* __restrict__ ap, float* __restrict__ r,
                                double* __restrict__ partials, int n_blocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    cuda::std::array<float, K> sq{};
    if (i < n) {
        const auto step = load_row<K>(alpha, 0);
        const auto av = load_row<K>(ap, i);
        auto rv = load_row<K>(r, i);
#pragma unroll
        for (int c = 0; c < K; ++c) {
            rv[c] = fmaf(-step[c], av[c], rv[c]);
            sq[c] = rv[c] * rv[c];
        }
        store_row<K>(r, i, rv);
    }
    block_partials<K>(sq, partials, n_blocks);
}

template <int K>
__global__ void update_p_kernel(int n, const float* __restrict__ alpha,
                                const float* __restrict__ beta, const float* __restrict__ z,
                                float* __restrict__ p, double* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto a = load_row<K>(alpha, 0);
    const auto b = load_row<K>(beta, 0);
    const auto zv = load_row<K>(z, i);
    auto pv = load_row<K>(p, i);
    auto xv = load_row<K>(x, i);
#pragma unroll
    for (int c = 0; c < K; ++c) {
        xv[c] = fma(double{a[c]}, double{pv[c]}, xv[c]);
        pv[c] = fmaf(b[c], pv[c], zv[c]);
    }
    store_row<K>(x, i, xv);
    store_row<K>(p, i, pv);
}

__global__ void total_kernel(const double* __restrict__ partials, int n_blocks, double divisor,
                             double* __restrict__ out) {
    const int c = blockIdx.x;
    const double total = column_total(partials, n_blocks, c);
    if (threadIdx.x == 0) out[c] = total / divisor;
}

__global__ void alpha_kernel(const double* __restrict__ partials, int n_blocks,
                             const double* __restrict__ rz, const double* __restrict__ rr,
                             const double* __restrict__ target, float* __restrict__ alpha) {
    const int c = blockIdx.x;
    const double pap = column_total(partials, n_blocks, c);
    // A branch, since a frozen column whose residual is exactly zero has rz = pap = 0.
    if (threadIdx.x == 0) alpha[c] = rr[c] <= target[c] ? 0.f : static_cast<float>(rz[c] / pap);
}

__global__ void beta_kernel(const double* __restrict__ partials, int n_blocks,
                            const double* __restrict__ rr, const double* __restrict__ target,
                            double* __restrict__ rz, float* __restrict__ beta) {
    const int c = blockIdx.x;
    const double total = column_total(partials, n_blocks, c);
    if (threadIdx.x != 0) return;
    beta[c] = rr[c] <= target[c] ? 0.f : static_cast<float>(total / rz[c]);
    rz[c] = total;
}

constexpr const char* kBadK = "block CG supports k in {1, 2, 4, 8}";

// kernel<K, AFFINE> at the block's width for the operator's kind.
template <typename F>
void dispatch_operator(int k, const SlotOperator& a, F&& f) {
    dispatch<kBlockWidths>(k, kBadK, [&]<int K>() {
        if (a.terms != nullptr) {
            f.template operator()<K, true>();
        } else {
            f.template operator()<K, false>();
        }
    });
}

void launch_total(int k, const double* partials, int n_blocks, double divisor, double* out,
                  cudaStream_t stream) {
    total_kernel<<<k, kBlock, 0, stream>>>(partials, n_blocks, divisor, out);
}

}  // namespace

int cg_partials(int n) { return fine_blocks(n); }

void launch_cg_mean(int n, int k, const float* b, double* partials, double* mean,
                    cudaStream_t stream) {
    const int n_blocks = grid_for(n, kBlock * kRowsPerThread);
    dispatch<kBlockWidths>(k, kBadK, [&]<int K>() {
        sum_kernel<K><<<n_blocks, kBlock, 0, stream>>>(n, b, partials, n_blocks);
    });
    launch_total(k, partials, n_blocks, n, mean, stream);
}

void launch_cg_residual(int n, int k, const SlotOperator& a, const float* b, const double* mean,
                        const double* x, float* r, double* partials, double* rr,
                        cudaStream_t stream) {
    const int n_blocks = grid_for(n, kBlock * kRowsPerThread);
    dispatch_operator(k, a, [&]<int K, bool AFFINE>() {
        residual_kernel<K, AFFINE><<<n_blocks, kBlock, 0, stream>>>(n, a, b, mean, x, r, partials,
                                                                   n_blocks);
    });
    launch_total(k, partials, n_blocks, 1.0, rr, stream);
}

void launch_cg_apply(int n, int k, const SlotOperator& a, const float* p, float* ap,
                     double* partials, cudaStream_t stream) {
    dispatch_operator(k, a, [&]<int K, bool AFFINE>() {
        launch_threads(std::int64_t{n} * kFineTpr, apply_kernel<K, AFFINE>, stream, n, a, p, ap,
                       partials, fine_blocks(n));
    });
}

void launch_cg_alpha(int n, int k, const double* partials, const double* rz, const double* rr,
                     const double* target, float* alpha, cudaStream_t stream) {
    alpha_kernel<<<k, kBlock, 0, stream>>>(partials, fine_blocks(n), rz, rr, target, alpha);
}

void launch_cg_update_r(int n, int k, const float* alpha, const float* ap, float* r,
                        double* partials, double* rr, cudaStream_t stream) {
    const int n_blocks = grid_for(n);
    dispatch<kBlockWidths>(k, kBadK, [&]<int K>() {
        launch_threads(n, update_r_kernel<K>, stream, n, alpha, ap, r, partials, n_blocks);
    });
    launch_total(k, partials, n_blocks, 1.0, rr, stream);
}

void launch_cg_beta(int n, int k, const double* partials, const double* rr, const double* target,
                    double* rz, float* beta, cudaStream_t stream) {
    beta_kernel<<<k, kBlock, 0, stream>>>(partials, fine_blocks(n), rr, target, rz, beta);
}

void launch_cg_update_p(int n, int k, const float* alpha, const float* beta, const float* z,
                        float* p, double* x, cudaStream_t stream) {
    dispatch<kBlockWidths>(k, kBadK, [&]<int K>() {
        launch_threads(n, update_p_kernel<K>, stream, n, alpha, beta, z, p, x);
    });
}
