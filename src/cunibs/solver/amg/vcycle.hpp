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
// Every operator is fp16: a level's rows over their l1 diagonal, the coarse inverse's over their
// greatest entries, and the transfers as they are. The cycle is only a preconditioner, and the
// vectors it works on are fp32.
class NativeVCycle {
public:
    NativeVCycle() = default;
    NativeVCycle(const NativeVCycle&) = delete;
    NativeVCycle& operator=(const NativeVCycle&) = delete;

    // Levels go in finest first. A's rows sum to zero, dinv is its l1-Jacobi scaling, and P
    // (n, n_coarse) and R = P^T are CSRs with sorted columns. Copied on `stream`, which is
    // synchronised, so the caller may drop its arrays on return.
    void add_level(const Csr& a, int n_coarse, const float* dinv, int p_nnz, const int* p_ptr,
                   const int* p_cols, const __half* p_vals, const int* r_ptr, const int* r_cols,
                   const __half* r_vals, cudaStream_t stream);
    // Row i of the coarsest level's inverse is scale[i] times that of ainv, (n, n) row-major. It
    // completes the hierarchy.
    void set_coarse(int n, const __half* ainv, const float* scale, cudaStream_t stream);

    // x = M b for row-major (n, k) operands, k in kBlockWidths, and the partials of b . x, a column
    // of fine_blocks(n) after another.
    void apply(int k, const float* b, float* x, double* partials, cudaStream_t stream);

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
        // D^-1 A, for the l1 diagonal D.
        SlotCsr<__half> a;
        DeviceBuffer<float> dinv;
        Transfer p;
        Transfer r;
        // (n, k) work buffers: the right-hand side, the iterate, and a second one that also holds
        // the residual. The finest level reads the caller's right-hand side.
        DeviceBuffer<float> b;
        DeviceBuffer<float> x;
        DeviceBuffer<float> t;
    };

    void ensure_block_buffers(int k);
    template <int K>
    void run_cycle(const float* b, float* x, double* partials, cudaStream_t stream);

    std::vector<Level> levels_;
    int coarse_n_ = 0;
    DeviceBuffer<__half> coarse_ainv_;
    DeviceBuffer<float> coarse_scale_;
    DeviceBuffer<float> coarse_b_;
    DeviceBuffer<float> coarse_x_;
    int block_k_ = 0;
    std::mutex mutex_;
};
