#include "amg/vcycle.hpp"

#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "core/slot_csr.cuh"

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

struct LevelOperator {
    int n;
    const int* ptr;
    const std::int16_t* cols;
    const __half* vals;
    const float* dinv;
};

// (D^-1 A x)_row, for the x whose value at a node is load(node).
template <int K, int TPR, typename Load>
__device__ __forceinline__ auto level_product(const LevelOperator& a, const RowLane<K, TPR>& at,
                                              Load&& load) {
    constexpr int kColumns = RowLane<K, TPR>::kColumns;
    return at.sum([&](int s) {
        return slot_sum<kColumns, TPR>(
            a.cols, a.ptr[at.row], a.ptr[at.row + 1], at.row, s, load, [&](int j) {
                return [v = Quad<ushort4>(a.vals + j)](int u) {
                    cuda::std::array<float, kColumns> w;
                    w.fill(__half2float(__ushort_as_half(v[u])));
                    return w;
                };
            });
    });
}

// r = b - A x.
template <int K, int TPR>
__global__ void __launch_bounds__(kBlock)
    residual_kernel(LevelOperator a, const float* __restrict__ b, const float* __restrict__ x,
                    float* __restrict__ r) {
    const RowLane<K, TPR> at(a.n);
    const auto dax = level_product(a, at, [&](int node) { return at.load(x, node); });
    if (!at.leads()) return;
    const float d = 1.f / a.dinv[at.row];
    auto rv = at.load(b, at.row);
#pragma unroll
    for (int c = 0; c < at.kColumns; ++c) rv[c] = fmaf(-d, dax[c], rv[c]);
    at.store(r, rv);
}

// Which step of a smoothing sweep a kernel takes.
enum class Step {
    // The first two at once, from a zero guess: the first lands on x = alpha_0 D^-1 b, which the
    // product forms at each neighbour instead of reading x.
    kFromZero,
    kPlain,
    // Also leaves the partials of b . x_out, the CG's r . z.
    kDot,
};

// One Chebyshev step from x and the iterate before it. x_out may be x_prev's buffer, which is read
// only at the row being written, so neither is __restrict__.
template <int K, int TPR, Step STEP>
__global__ void __launch_bounds__(kBlock)
    step_kernel(LevelOperator a, const float* __restrict__ b, const float* __restrict__ x,
                const float* x_prev, float beta, float alpha, float* x_out,
                double* __restrict__ partials, int n_blocks) {
    const RowLane<K, TPR> at(a.n);
    using Values = typename RowLane<K, TPR>::Values;
    const auto load = [&](int node) {
        if constexpr (STEP != Step::kFromZero) {
            return at.load(x, node);
        } else {
            const float w = kAlpha0 * a.dinv[node];
            auto v = at.load(b, node);
#pragma unroll
            for (int c = 0; c < at.kColumns; ++c) v[c] *= w;
            return v;
        }
    };
    const auto dax = level_product(a, at, load);
    Values dot{};
    if (at.leads()) {
        const float dinv = a.dinv[at.row];
        const auto bv = at.load(b, at.row);
        const auto xv = load(at.row);
        Values prev{}, out;
        if constexpr (STEP != Step::kFromZero) prev = at.load(x_prev, at.row);
#pragma unroll
        for (int c = 0; c < at.kColumns; ++c) {
            out[c] =
                fmaf(alpha, fmaf(dinv, bv[c], -dax[c]), fmaf(beta, xv[c] - prev[c], xv[c]));
            dot[c] = bv[c] * out[c];
        }
        at.store(x_out, out);
    }
    if constexpr (STEP == Step::kDot) block_partials<K>(dot, partials, n_blocks);
}

// vals[j] value(j) summed over every TPR-th entry j of [begin, end) from the s-th.
template <int K, int TPR, typename Index, typename Value>
__device__ __forceinline__ cuda::std::array<float, K> gather_sum(const __half* __restrict__ vals,
                                                                 Index begin, Index end, int s,
                                                                 Value&& value) {
    cuda::std::array<float, K> sum{};
    for (Index j = begin + s; j < end; j += TPR) {
        const float w = __half2float(vals[j]);
        const auto v = value(j);
#pragma unroll
        for (int c = 0; c < K; ++c) sum[c] = fmaf(w, v[c], sum[c]);
    }
    return sum;
}

// b_coarse = R r. A thread carries whole rows of K: the longest rows bound this kernel, and half
// the columns a thread would make them twice as long.
template <int K>
__global__ void __launch_bounds__(kBlock)
    restrict_kernel(int n_coarse, const int* __restrict__ ptr, const int* __restrict__ cols,
                    const __half* __restrict__ vals, const float* __restrict__ r,
                    float* __restrict__ b_coarse) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = i / kWideTpr, lane = i % kWideTpr;
    cuda::std::array<float, K> sum{};
    if (row < n_coarse) {
        sum = gather_sum<K, kWideTpr>(vals, ptr[row], ptr[row + 1], lane,
                                      [&](int j) { return load_row<K>(r, cols[j]); });
    }
    warp_reduce_sum<kWideTpr>(sum);
    if (row < n_coarse && lane == 0) store_row<K>(b_coarse, row, sum);
}

// x += P x_coarse.
template <int K>
__global__ void __launch_bounds__(kBlock)
    prolongate_kernel(int n, const int* __restrict__ ptr, const int* __restrict__ cols,
                      const __half* __restrict__ vals, const float* __restrict__ x_coarse,
                      float* __restrict__ x) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= n) return;
    const auto sum = gather_sum<K, 1>(vals, ptr[row], ptr[row + 1], 0, [&](int j) {
        return load_row<K>(x_coarse, cols[j]);
    });
    auto xv = load_row<K>(x, row);
#pragma unroll
    for (int c = 0; c < K; ++c) xv[c] += sum[c];
    store_row<K>(x, row, xv);
}

// x_i = scale_i (ainv b)_i, a warp to a row so that each load is one contiguous transaction.
template <int K>
__global__ void __launch_bounds__(kBlock)
    coarse_kernel(int n, const __half* __restrict__ ainv, const float* __restrict__ scale,
                  const float* __restrict__ b, float* __restrict__ x) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = i / kWarp, lane = i % kWarp;
    const std::int64_t begin = std::int64_t{row} * n;
    cuda::std::array<float, K> sum{};
    if (row < n) {
        sum = gather_sum<K, kWarp>(ainv, begin, begin + n, lane,
                                   [&](std::int64_t j) { return load_row<K>(b, j - begin); });
    }
    warp_reduce_sum<kWarp>(sum);
    if (row >= n || lane != 0) return;
#pragma unroll
    for (int c = 0; c < K; ++c) sum[c] *= scale[row];
    store_row<K>(x, row, sum);
}

constexpr const char* kOrigin = "V-cycle";
constexpr const char* kBadK = "V-cycle supports k in {1, 2, 4, 8}";

template <typename T>
DeviceBuffer<T> clone(const T* src, std::size_t count, cudaStream_t stream, const char* what) {
    return device_clone<T>(src, count, stream, kOrigin, what);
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
    l.a = build_slot_csr<__half>(a, dinv, false, stream, kOrigin);
    l.dinv = clone(dinv, n, stream, "level dinv");
    const std::size_t rows = n, coarse_rows = n_coarse;
    l.p = {clone(p_ptr, rows + 1, stream, "P ptr"), clone(p_cols, p_nnz, stream, "P cols"),
           clone(p_vals, p_nnz, stream, "P vals")};
    l.r = {clone(r_ptr, coarse_rows + 1, stream, "R ptr"), clone(r_cols, p_nnz, stream, "R cols"),
           clone(r_vals, p_nnz, stream, "R vals")};
    sync_stream(stream, kOrigin, "level");
    levels_.push_back(std::move(l));
}

void NativeVCycle::set_coarse(int n, const __half* ainv, const float* scale, cudaStream_t stream) {
    if (coarse_ainv_) throw std::invalid_argument("V-cycle: the coarsest level is already set");
    if (!levels_.empty() && levels_.back().n_coarse != n) {
        throw std::invalid_argument("V-cycle: a level must have its parent's coarse size");
    }
    auto rows = clone(ainv, static_cast<std::size_t>(n) * n, stream, "coarse inverse");
    auto scales = clone(scale, n, stream, "coarse scale");
    sync_stream(stream, kOrigin, "coarse inverse");
    coarse_ainv_ = std::move(rows);
    coarse_scale_ = std::move(scales);
    coarse_n_ = n;
}

void NativeVCycle::ensure_block_buffers(int k) {
    if (block_k_ >= k) return;
    // Until every allocation has succeeded the buffers fit no width.
    block_k_ = 0;
    const auto rows = [&](int n) {
        return device_alloc<float>(static_cast<std::size_t>(n) * k, kOrigin, "work buffer");
    };
    for (Level& l : levels_) {
        if (&l != &levels_.front()) l.b = rows(l.n);
        l.x = rows(l.n);
        l.t = rows(l.n);
    }
    coarse_b_ = rows(coarse_n_);
    coarse_x_ = rows(coarse_n_);
    block_k_ = k;
}

template <int K>
void NativeVCycle::run_cycle(const float* b, float* x, double* partials, cudaStream_t stream) {
    // f<TPR>(operator, launched threads) for level i.
    const auto on_level = [&](std::size_t i, auto&& f) {
        const Level& l = levels_[i];
        const LevelOperator a{l.n, l.a.ptr.get(), l.a.cols.get(), l.a.vals.get(), l.dinv.get()};
        if (i == 0) {
            f.template operator()<kFineTpr>(a, std::int64_t{l.n} * kFineTpr);
        } else {
            f.template operator()<kWideTpr>(a, std::int64_t{l.n} * kWideTpr);
        }
    };
    const auto rhs = [&](std::size_t i) { return i == 0 ? b : levels_[i].b.get(); };
    const std::size_t n_levels = levels_.size();

    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level& l = levels_[i];
        on_level(i, [&]<int TPR>(const LevelOperator& a, std::int64_t threads) {
            launch_threads(threads, step_kernel<K, TPR, Step::kFromZero>, stream, a, rhs(i),
                           nullptr, nullptr, kBeta1, kAlpha1, l.x.get(), nullptr, 0);
            launch_threads(threads, residual_kernel<K, TPR>, stream, a, rhs(i), l.x.get(),
                           l.t.get());
        });
        launch_threads(std::int64_t{l.n_coarse} * kWideTpr, restrict_kernel<K>, stream,
                       l.n_coarse, l.r.ptr.get(), l.r.cols.get(), l.r.vals.get(), l.t.get(),
                       i + 1 < n_levels ? levels_[i + 1].b.get() : coarse_b_.get());
    }
    launch_threads(std::int64_t{coarse_n_} * kWarp, coarse_kernel<K>, stream, coarse_n_,
                   coarse_ainv_.get(), coarse_scale_.get(), coarse_b_.get(), coarse_x_.get());
    const float* correction = coarse_x_.get();
    for (std::size_t i = n_levels; i-- > 0;) {
        const Level& l = levels_[i];
        launch_threads(l.n, prolongate_kernel<K>, stream, l.n, l.p.ptr.get(), l.p.cols.get(),
                       l.p.vals.get(), correction, l.x.get());
        on_level(i, [&]<int TPR>(const LevelOperator& a, std::int64_t threads) {
            launch_threads(threads, step_kernel<K, TPR, Step::kPlain>, stream, a, rhs(i), l.x.get(),
                           l.x.get(), 0.f, kAlpha0, l.t.get(), nullptr, 0);
            if (i > 0) {
                launch_threads(threads, step_kernel<K, TPR, Step::kPlain>, stream, a, rhs(i),
                               l.t.get(), l.x.get(), kBeta1, kAlpha1, l.x.get(), nullptr, 0);
            } else {
                launch_threads(threads, step_kernel<K, TPR, Step::kDot>, stream, a, b, l.t.get(),
                               l.x.get(), kBeta1, kAlpha1, x, partials, fine_blocks(l.n));
            }
        });
        correction = l.x.get();
    }
}

void NativeVCycle::apply(int k, const float* b, float* x, double* partials, cudaStream_t stream) {
    if (!coarse_ainv_ || levels_.empty()) {
        throw std::invalid_argument("V-cycle: applied before its hierarchy was complete");
    }
    dispatch<kBlockWidths>(k, kBadK, [&]<int K>() {
        ensure_block_buffers(K);
        run_cycle<K>(b, x, partials, stream);
    });
}
