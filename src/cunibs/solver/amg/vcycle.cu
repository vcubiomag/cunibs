#include "amg/vcycle.hpp"

#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "core/slot_csr.cuh"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

// Threads sharing a wide row: a Galerkin level's, which hold some 70 nonzeros where the finest's
// hold 14, or a restriction's. The lanes read consecutive entries together, so a wide row wants
// many; only one of them writes, so a narrow row wants few. The split fixes the order a row is
// summed in, so it must depend on neither the block width nor the GPU.
constexpr int kWideTpr = 16;

// Chebyshev over [1/12, 1], as a recurrence on x:
//     x_{i+1} = x_i + beta_i (x_i - x_{i-1}) + alpha_i D^-1 (b - A x_i).
// The interval's top is a bound, not an estimate. D is the l1 diagonal, so D - A is weakly
// diagonally dominant with a non-negative diagonal, hence positive semidefinite, and
// rho(D^-1 A) <= 1. The smoother converges and the cycle is symmetric positive on every mesh.
constexpr float kLow = 1.f / 12.f;
constexpr float kTheta = 0.5f * (1.f + kLow);
constexpr float kDelta = 0.5f * (1.f - kLow);
constexpr float kRho0 = kDelta / kTheta;
constexpr float kRho1 = 1.f / (2.f / kRho0 - kRho0);
constexpr float kAlpha0 = 1.f / kTheta;
constexpr float kAlpha1 = 2.f * kRho1 / kDelta;
constexpr float kBeta1 = kRho1 * kRho0;

// K fp16 columns of a row as the SIMD instructions take them, two to a register. A single column
// shares its register with a zero. The sums over a row's entries run in fp16, and what follows a
// sum in fp32, where a step's rounding would otherwise cost iterations.
template <int K>
using Columns = cuda::std::array<__half2, (K + 1) / 2>;

template <int K>
__device__ __forceinline__ Columns<K> load_columns(const __half* p, std::int64_t row) {
    const auto held = load_row<K>(p, row);
    Columns<K> v;
#pragma unroll
    for (int c = 0; c < K; c += 2) {
        v[c / 2] = __halves2half2(held[c], c + 1 < K ? held[c + 1] : __half{});
    }
    return v;
}

template <int K>
__device__ __forceinline__ cuda::std::array<float, K> widen(const Columns<K>& v) {
    cuda::std::array<float, K> wide;
#pragma unroll
    for (int c = 0; c < K; ++c) {
        wide[c] = __half2float(c % 2 == 0 ? __low2half(v[c / 2]) : __high2half(v[c / 2]));
    }
    return wide;
}

template <int K>
__device__ __forceinline__ void store_columns(__half* p, std::int64_t row,
                                              const cuda::std::array<float, K>& v) {
    cuda::std::array<__half, K> held;
#pragma unroll
    for (int c = 0; c < K; ++c) held[c] = __float2half(v[c]);
    store_row<K>(p, row, held);
}

// D^-1 A for a level's l1 diagonal D. A cycle works on D^-1 b, so all its vectors are in x's units.
struct LevelOperator {
    int n;
    const int* ptr;
    const std::int16_t* cols;
    const __half* vals;
};

// What a step makes of the vectors it reads: out = x x + b b + prev x_prev - ax A x.
struct Step {
    float x, b, prev, ax;
};
// The first two iterates at once, from a zero guess: the first is alpha_0 b, so with b for x this
// is the second.
constexpr Step kFromZero{(1.f + kBeta1) * kAlpha0 + kAlpha1, 0.f, 0.f, kAlpha1 * kAlpha0};
constexpr Step kFirst{1.f, kAlpha0, 0.f, kAlpha0};
constexpr Step kSecond{1.f + kBeta1, kAlpha1, -kBeta1, kAlpha1};
constexpr Step kResidual{0.f, 1.f, 0.f, 1.f};

// b = scale D^-1 r.
template <int K>
__global__ void enter_kernel(int n, cuda::std::array<float, K> scale,
                             const float* __restrict__ dinv, const float* __restrict__ r,
                             __half* __restrict__ b) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    auto v = load_row<K>(r, row);
#pragma unroll
    for (int c = 0; c < K; ++c) v[c] = scale[c] * v[c] * dinv[row];
    store_columns<K>(b, row, v);
}

// One step, and with DOT the partials of r . out. Every vector is read, whatever its factor, so
// none may be unwritten. out may be x_prev's buffer, which is read only at the row being written,
// so neither is __restrict__.
template <int K, int TPR, bool DOT>
__global__ void __launch_bounds__(kBlock)
    step_kernel(LevelOperator a, Step step, const __half* __restrict__ b,
                const __half* __restrict__ x, const __half* x_prev, __half* out,
                const float* __restrict__ r, double* __restrict__ partials, int n_blocks) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = i / TPR, lane = i % TPR;
    const auto load = [&](int node) { return load_columns<K>(x, node); };
    Columns<K> sum{};
    if (row < a.n) {
        sum = slot_sum<TPR>(a.cols, a.ptr[row], a.ptr[row + 1], row, lane, load, [&](int j) {
            return [v = Quad<ushort4>(a.vals + j)](int u) {
                const __half w = __ushort_as_half(v[u]);
                Columns<K> each;
                each.fill(__halves2half2(w, w));
                return each;
            };
        });
    }
    warp_reduce_sum<TPR>(sum);
    cuda::std::array<float, K> dot{};
    if (row < a.n && lane == 0) {
        const auto ax = widen<K>(sum), xv = widen<K>(load(row)),
                   bv = widen<K>(load_columns<K>(b, row)),
                   pv = widen<K>(load_columns<K>(x_prev, row));
        cuda::std::array<float, K> v;
#pragma unroll
        for (int c = 0; c < K; ++c) {
            v[c] = fmaf(-step.ax, ax[c],
                        fmaf(step.prev, pv[c], fmaf(step.b, bv[c], step.x * xv[c])));
        }
        store_columns<K>(out, row, v);
        if constexpr (DOT) {
            const auto rv = load_row<K>(r, row);
#pragma unroll
            for (int c = 0; c < K; ++c) dot[c] = rv[c] * v[c];
        }
    }
    if constexpr (DOT) block_partials<K>(dot, partials, n_blocks);
}

// vals[j] times x's row index(j), summed over every TPR-th entry j of [begin, end) from the s-th.
template <int K, int TPR, typename Index, typename Row>
__device__ __forceinline__ Columns<K> gather_sum(const __half* __restrict__ vals, Index begin,
                                                 Index end, int s, const __half* __restrict__ x,
                                                 Row&& index) {
    Columns<K> sum{};
    for (Index j = begin + s; j < end; j += TPR) {
        const __half2 w = __halves2half2(vals[j], vals[j]);
        const auto v = load_columns<K>(x, index(j));
#pragma unroll
        for (cuda::std::size_t p = 0; p < sum.size(); ++p) sum[p] = mul_add(w, v[p], sum[p]);
    }
    return sum;
}

// b_coarse = R r.
template <int K>
__global__ void __launch_bounds__(kBlock)
    restrict_kernel(int n_coarse, const int* __restrict__ ptr, const int* __restrict__ cols,
                    const __half* __restrict__ vals, const __half* __restrict__ r,
                    __half* __restrict__ b_coarse) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = i / kWideTpr, lane = i % kWideTpr;
    Columns<K> sum{};
    if (row < n_coarse) {
        sum = gather_sum<K, kWideTpr>(vals, ptr[row], ptr[row + 1], lane, r,
                                      [&](int j) { return cols[j]; });
    }
    warp_reduce_sum<kWideTpr>(sum);
    if (row < n_coarse && lane == 0) store_columns<K>(b_coarse, row, widen<K>(sum));
}

// x += P x_coarse.
template <int K>
__global__ void __launch_bounds__(kBlock)
    prolongate_kernel(int n, const int* __restrict__ ptr, const int* __restrict__ cols,
                      const __half* __restrict__ vals, const __half* __restrict__ x_coarse,
                      __half* __restrict__ x) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= n) return;
    const auto sum = gather_sum<K, 1>(vals, ptr[row], ptr[row + 1], 0, x_coarse,
                                      [&](int j) { return cols[j]; });
    const auto xv = load_columns<K>(x, row);
    store_columns<K>(x, row, SumEach{}(widen<K>(xv), widen<K>(sum)));
}

// x = ainv b, a warp to a row so that each load is one contiguous transaction.
template <int K>
__global__ void __launch_bounds__(kBlock)
    coarse_kernel(int n, const __half* __restrict__ ainv, const __half* __restrict__ b,
                  __half* __restrict__ x) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = i / kWarp, lane = i % kWarp;
    const std::int64_t begin = std::int64_t{row} * n;
    Columns<K> sum{};
    if (row < n) {
        sum = gather_sum<K, kWarp>(ainv, begin, begin + n, lane, b,
                                   [&](std::int64_t j) { return j - begin; });
    }
    warp_reduce_sum<kWarp>(sum);
    if (row < n && lane == 0) store_columns<K>(x, row, widen<K>(sum));
}

}  // namespace

void NativeVCycle::add_level(const Csr& a, int n_coarse, const float* dinv, int p_nnz,
                             const int* p_ptr, const int* p_cols, const __half* p_vals,
                             const int* r_ptr, const int* r_cols, const __half* r_vals,
                             cudaStream_t stream) {
    const int n = a.n;
    if (coarse_ainv_) throw std::invalid_argument("V-cycle: a level after the coarsest");
    if (!levels_.empty() && levels_.back().n_coarse != n) {
        throw std::invalid_argument("V-cycle: a level must have its parent's coarse size");
    }
    Level l;
    l.n = n;
    l.n_coarse = n_coarse;
    // D is the l1 diagonal, so the values of D^-1 A are at most one in size and fp16 holds them.
    l.a = build_slot_csr<__half>(a, dinv, false, stream);
    const std::size_t rows = n, coarse_rows = n_coarse;
    l.p = {device_clone(p_ptr, rows + 1, stream), device_clone(p_cols, p_nnz, stream),
           device_clone(p_vals, p_nnz, stream)};
    l.r = {device_clone(r_ptr, coarse_rows + 1, stream), device_clone(r_cols, p_nnz, stream),
           device_clone(r_vals, p_nnz, stream)};
    if (levels_.empty()) dinv_ = device_clone(dinv, rows, stream);
    sync_stream(stream);
    levels_.push_back(std::move(l));
}

void NativeVCycle::set_coarse(int n, const __half* ainv, cudaStream_t stream) {
    if (coarse_ainv_) throw std::invalid_argument("V-cycle: the coarsest level is already set");
    if (!levels_.empty() && levels_.back().n_coarse != n) {
        throw std::invalid_argument("V-cycle: a level must have its parent's coarse size");
    }
    auto rows = device_clone(ainv, static_cast<std::size_t>(n) * n, stream);
    sync_stream(stream);
    coarse_ainv_ = std::move(rows);
    coarse_n_ = n;
}

void NativeVCycle::ensure_block_buffers(int k) {
    if (block_k_ >= k) return;
    // Until every allocation has succeeded the buffers fit no width.
    block_k_ = 0;
    const auto rows = [&](int n) { return device_alloc<__half>(static_cast<std::size_t>(n) * k); };
    for (Level& l : levels_) {
        l.b = rows(l.n);
        l.x = rows(l.n);
        l.t = rows(l.n);
    }
    coarse_b_ = rows(coarse_n_);
    coarse_x_ = rows(coarse_n_);
    block_k_ = k;
}

template <int K>
void NativeVCycle::run_cycle(const float* r, const double* energy, double* partials,
                             cudaStream_t stream) {
    using Vector = DeviceBuffer<__half>;
    const auto launch = [&]<int TPR, bool DOT>(const Level& l, const Step& step, const Vector& x,
                                               const Vector& x_prev, const Vector& out) {
        launch_threads(std::int64_t{l.n} * TPR, step_kernel<K, TPR, DOT>, stream,
                       LevelOperator{l.n, l.a.ptr.get(), l.a.cols.get(), l.a.vals.get()}, step,
                       l.b.get(), x.get(), x_prev.get(), out.get(), r, partials, fine_blocks(l.n));
    };
    const auto step = [&](const Level& l, auto&&... args) {
        if (&l == &levels_.front()) {
            launch.template operator()<kFineTpr, false>(l, args...);
        } else {
            launch.template operator()<kWideTpr, false>(l, args...);
        }
    };
    const std::size_t n_levels = levels_.size();

    cuda::std::array<float, K> scale;
    for (int c = 0; c < K; ++c) {
        scale[c] = energy[c] > 0.0 ? static_cast<float>(units_ / std::sqrt(energy[c])) : 0.f;
    }
    launch_threads(n(), enter_kernel<K>, stream, n(), scale, dinv_.get(), r,
                   levels_.front().b.get());
    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level& l = levels_[i];
        step(l, kFromZero, l.b, l.b, l.x);
        step(l, kResidual, l.x, l.x, l.t);
        launch_threads(std::int64_t{l.n_coarse} * kWideTpr, restrict_kernel<K>, stream,
                       l.n_coarse, l.r.ptr.get(), l.r.cols.get(), l.r.vals.get(), l.t.get(),
                       i + 1 < n_levels ? levels_[i + 1].b.get() : coarse_b_.get());
    }
    launch_threads(std::int64_t{coarse_n_} * kWarp, coarse_kernel<K>, stream, coarse_n_,
                   coarse_ainv_.get(), coarse_b_.get(), coarse_x_.get());
    const __half* correction = coarse_x_.get();
    for (std::size_t i = n_levels; i-- > 0;) {
        const Level& l = levels_[i];
        launch_threads(l.n, prolongate_kernel<K>, stream, l.n, l.p.ptr.get(), l.p.cols.get(),
                       l.p.vals.get(), correction, l.x.get());
        step(l, kFirst, l.x, l.x, l.t);
        if (i > 0) step(l, kSecond, l.t, l.x, l.x);
        correction = l.x.get();
    }
    const Level& fine = levels_.front();
    launch.template operator()<kFineTpr, true>(fine, kSecond, fine.t, fine.x, fine.x);
}

const __half* NativeVCycle::apply(int k, const float* r, const double* energy, double* partials,
                                  cudaStream_t stream) {
    if (!coarse_ainv_ || levels_.empty()) {
        throw std::invalid_argument("V-cycle: applied before its hierarchy was complete");
    }
    dispatch<kBlockWidths>(k, [&]<int K>() {
        ensure_block_buffers(K);
        run_cycle<K>(r, energy, partials, stream);
    });
    return levels_.front().x.get();
}
