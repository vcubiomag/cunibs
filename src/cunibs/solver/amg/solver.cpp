#include "amg/solver.hpp"

#include "amg/block_cg.hpp"
#include "amg/vcycle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace {

// How far a stage takes a column's recurrence below the true residual it started from.
constexpr double kStageDrop = 1e-6;

constexpr const char* kOrigin = "solver";

template <typename T>
void copy(T* dst, const T* src, std::size_t count, cudaStream_t stream, const char* what) {
    copy_async(dst, src, count, stream, kOrigin, what);
}

}  // namespace

AffineTerms::AffineTerms(const Csr& parts, cudaStream_t stream)
    : n_(parts.n),
      n_terms_(parts.n_parts),
      slots_(build_slot_csr<float>(parts, nullptr, true, stream, kOrigin)),
      sigma_(device_alloc<float>(static_cast<std::size_t>(n_terms_) * kMaxStageBlock, kOrigin,
                                 "sigma")) {}

SlotOperator AffineTerms::at(const double* sigma, int k, cudaStream_t stream) {
    std::vector<float> by_term(static_cast<std::size_t>(n_terms_) * kMaxStageBlock);
    for (int t = 0; t < n_terms_; ++t) {
        for (int c = 0; c < k; ++c) {
            by_term[t * kMaxStageBlock + c] = static_cast<float>(sigma[c * n_terms_ + t]);
        }
    }
    // A copy from pageable memory has read it by the time it returns.
    copy(sigma_.get(), by_term.data(), by_term.size(), stream, "copy(sigma)");
    return {slots_.ptr.get(), slots_.cols.get(), slots_.vals.get(), slots_.terms.get(),
            sigma_.get()};
}

PcgAmgSolver::PcgAmgSolver(const Csr& a, cudaStream_t stream)
    : n_(a.n),
      slots_(build_slot_csr<float>(a, nullptr, false, stream, kOrigin)),
      scalars_(device_alloc<double>(4 * kMaxStageBlock, kOrigin, "scalars")),
      steps_(device_alloc<float>(2 * kMaxStageBlock, kOrigin, "steps")),
      host_(pinned_alloc<double>(3 * kMaxStageBlock, kOrigin, "host scalars")),
      host_alpha_(pinned_alloc<float>(kMaxStageBlock, kOrigin, "host alpha")) {}

SlotOperator PcgAmgSolver::matrix(AffineTerms* terms, const double* sigma, int k,
                                  cudaStream_t stream) const {
    if (terms == nullptr) return {slots_.ptr.get(), slots_.cols.get(), slots_.vals.get()};
    if (terms->n() != n_) throw std::invalid_argument("solver: terms of another size");
    return terms->at(sigma, k, stream);
}

void PcgAmgSolver::apply(const float* X, float* Y, int k, cudaStream_t stream, AffineTerms* terms,
                         const double* sigma) {
    const std::scoped_lock lock(mutex_);
    ensure_block_buffers(k);
    launch_cg_apply(n_, k, matrix(terms, sigma, k, stream), X, Y, partials_.get(), stream);
    sync_stream(stream, kOrigin, "apply");
}

void PcgAmgSolver::ensure_block_buffers(int k) {
    if (std::ranges::find(kBlockWidths, k) == kBlockWidths.end()) {
        throw std::invalid_argument("the solver takes k in {1, 2, 4, 8}");
    }
    if (block_k_ >= k) return;
    // Until every allocation has succeeded the buffers fit no width.
    block_k_ = 0;
    const std::size_t nk = static_cast<std::size_t>(n_) * k;
    r_ = device_alloc<float>(nk, kOrigin, "r");
    z_ = device_alloc<float>(nk, kOrigin, "z");
    p_ = device_alloc<float>(nk, kOrigin, "p");
    ap_ = device_alloc<float>(nk, kOrigin, "Ap");
    partials_ = device_alloc<double>(static_cast<std::size_t>(cg_partials(n_)) * k, kOrigin,
                                     "partials");
    block_k_ = k;
}

PcgResult PcgAmgSolver::solve(NativeVCycle& preconditioner, const float* B, double* X, int k,
                              double tolerance, int max_iters, cudaStream_t stream,
                              const float* X0, AffineTerms* terms, const double* sigma) {
    const std::scoped_lock lock(mutex_, preconditioner.mutex());
    if (max_iters <= 0) throw std::invalid_argument("solve: max_iters must be > 0");
    if (preconditioner.n() != n_) {
        throw std::invalid_argument("solve: a preconditioner of another size");
    }
    ensure_block_buffers(k);
    const SlotOperator a = matrix(terms, sigma, k, stream);
    const std::size_t nk = static_cast<std::size_t>(n_) * k;
    float* const r = r_.get();
    float* const z = z_.get();
    float* const p = p_.get();
    float* const ap = ap_.get();
    double* const partials = partials_.get();
    double* const rz = scalars_.get();
    double* const rr = rz + kMaxStageBlock;
    double* const target = rr + kMaxStageBlock;
    double* const mean = target + kMaxStageBlock;
    float* const alpha = steps_.get();
    float* const beta = alpha + kMaxStageBlock;
    double* const h_rr = host_.get();
    double* const h_target = h_rr + kMaxStageBlock;
    double* const h_rz = h_target + kMaxStageBlock;
    float* const h_alpha = host_alpha_.get();

    const auto read_rr = [&] {
        copy(h_rr, rr, k, stream, "copy(rr)");
        sync_stream(stream, kOrigin, "rr");
    };
    const auto residual = [&](const double* x) {
        launch_cg_residual(n_, k, a, B, mean, x, r, partials, rr, stream);
        read_rr();
    };

    launch_cg_mean(n_, k, B, partials, mean, stream);
    residual(nullptr);
    const std::vector<double> bb(h_rr, h_rr + k);
    zero_async(X, nk, stream, kOrigin, "zero(x)");
    // An iteration starts by adding alpha p to x, so a start is a p already stepped along: X0 with
    // a step of one, or nothing. A zero b's solution is zero wherever it was to start.
    const auto pend = [&](bool step) {
        for (int c = 0; c < k; ++c) h_alpha[c] = step && bb[c] > 0.0 ? 1.f : 0.f;
        copy(alpha, h_alpha, k, stream, "copy(alpha)");
    };
    pend(X0 != nullptr);
    if (X0 != nullptr) {
        copy(p, X0, nk, stream, "copy(X0)");
        launch_cg_apply(n_, k, a, p, ap, partials, stream);
        launch_cg_update_r(n_, k, alpha, ap, r, partials, rr, stream);
        read_rr();
    } else {
        zero_async(p, nk, stream, kOrigin, "zero(p)");
    }

    PcgResult out{0, std::vector<double>(k), std::vector<int>(k, 0)};
    std::vector<bool> running(k);
    const auto any_running = [&] { return std::ranges::find(running, true) != running.end(); };
    // Past fp32's range a residual is not finite, and no iteration brings it back.
    const auto watch = [&] {
        for (int c = 0; c < k; ++c) {
            running[c] = h_rr[c] > h_target[c] && std::isfinite(h_rr[c]);
        }
    };
    for (bool start = true;; start = false) {
        bool done = true;
        for (int c = 0; c < k; ++c) {
            const double rel = bb[c] > 0.0 ? std::sqrt(h_rr[c] / bb[c]) : 0.0;
            const bool misses = rel > tolerance && std::isfinite(rel) && out.iterations < max_iters;
            // A stage's residual comes from fp64 and is good to its own last digits. A start's is
            // b - A x0 taken in fp32, so only to b's.
            const double goal = std::max(tolerance, kStageDrop * (start ? 1.0 : rel));
            h_target[c] = misses ? goal * goal * bb[c] : std::numeric_limits<double>::infinity();
            // Makes the stage's first beta zero.
            h_rz[c] = std::numeric_limits<double>::infinity();
            out.relative_residual[c] = rel;
            done = done && !misses;
        }
        // x does not hold a start yet, and its residual is still to be confirmed.
        if (done && !start) return out;
        copy(target, h_target, k, stream, "copy(target)");
        copy(rz, h_rz, k, stream, "copy(rz)");
        watch();
        while (any_running() && out.iterations < max_iters) {
            preconditioner.apply(k, r, z, partials, stream);
            launch_cg_beta(n_, k, partials, rr, target, rz, beta, stream);
            launch_cg_update_p(n_, k, alpha, beta, z, p, X, stream);
            launch_cg_apply(n_, k, a, p, ap, partials, stream);
            launch_cg_alpha(n_, k, partials, rz, rr, target, alpha, stream);
            launch_cg_update_r(n_, k, alpha, ap, r, partials, rr, stream);
            read_rr();
            ++out.iterations;
            for (int c = 0; c < k; ++c) out.column_iterations[c] += running[c];
            watch();
        }
        // The last step's alpha p, with a beta of no consequence.
        launch_cg_update_p(n_, k, alpha, beta, z, p, X, stream);
        pend(false);
        residual(X);
    }
}
