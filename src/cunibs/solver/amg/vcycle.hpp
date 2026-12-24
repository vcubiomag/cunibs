#pragma once
#include "amg/slot_csr.hpp"
#include "core/common.hpp"

#include <cuda_fp16.h>

#include <mutex>
#include <vector>

// One V-cycle of smoothed-aggregation AMG from a zero guess: two Chebyshev steps over the l1-Jacobi
// diagonal before and after each coarse correction, and a dense solve on the coarsest level. The
// hierarchy is built in Python (build_native_vcycle); this class owns device copies of it.
//
// Operators and vectors are all fp16. A level works on D^-1 b, D being its l1 diagonal, which gives
// every vector the units of x and its matrix values of at most one. A right-hand side r enters over
// the root of its energy r . D^-1 r, so the values depend neither on how far a solve has come nor
// on a few stiff rows, and the result leaves scaled: CG's steps do not depend on the scale of a
// preconditioner, even one that changes between iterations.
class NativeVCycle {
public:
    // r enters as units / sqrt(r . D^-1 r) times D^-1 r.
    explicit NativeVCycle(double units) : units_(units) {}
    NativeVCycle(const NativeVCycle&) = delete;
    NativeVCycle& operator=(const NativeVCycle&) = delete;

    // Levels go in finest first. A's rows sum to zero, dinv is its l1-Jacobi scaling D^-1, and P
    // (n, n_coarse) and R = D_c^-1 P^T D, D_c being the next level's diagonal, are CSRs with sorted
    // columns. Copied on `stream`, which is synchronised, so the caller may drop its arrays on
    // return.
    void add_level(const Csr& a, int n_coarse, const float* dinv, int p_nnz, const int* p_ptr,
                   const int* p_cols, const __half* p_vals, const int* r_ptr, const int* r_cols,
                   const __half* r_vals, cudaStream_t stream);
    // The coarsest level's (D^-1 A)^-1, (n, n) row-major, which completes the hierarchy.
    void set_coarse(int n, const __half* ainv, cudaStream_t stream);

    // z = M r for row-major (n, k) operands, k in kBlockWidths, each column by a positive factor of
    // its own, and the partials of r . z, a column of fine_blocks(n) after another. energy holds
    // each column's r . D^-1 r on the host. z stays valid until the next cycle.
    const __half* apply(int k, const float* r, const double* energy, double* partials,
                        cudaStream_t stream);

    // The finest level's D^-1.
    const float* dinv() const { return dinv_.get(); }
    // Rows of the finest level, and the sparse levels above the coarsest.
    int n() const { return levels_.empty() ? 0 : levels_.front().n; }
    int n_levels() const { return static_cast<int>(levels_.size()); }
    // Held by a solve for its length, since cycles share the work buffers.
    std::mutex& mutex() { return mutex_; }

private:
    struct Transfer {
        DeviceBuffer<int> ptr;
        DeviceBuffer<int> cols;
        DeviceBuffer<__half> vals;
    };
    struct Level {
        int n = 0;
        int n_coarse = 0;
        SlotCsr<__half> a;
        Transfer p;
        Transfer r;
        // (n, k) work buffers: the right-hand side, the iterate, and a second one that also holds
        // the residual.
        DeviceBuffer<__half> b;
        DeviceBuffer<__half> x;
        DeviceBuffer<__half> t;
    };

    void ensure_block_buffers(int k);
    template <int K>
    void run_cycle(const float* r, const double* energy, double* partials, cudaStream_t stream);

    double units_;
    DeviceBuffer<float> dinv_;
    std::vector<Level> levels_;
    int coarse_n_ = 0;
    DeviceBuffer<__half> coarse_ainv_;
    DeviceBuffer<__half> coarse_b_;
    DeviceBuffer<__half> coarse_x_;
    int block_k_ = 0;
    std::mutex mutex_;
};
