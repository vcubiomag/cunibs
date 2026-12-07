#pragma once
#include <cstdint>
#include "core/common.hpp"

#include <cuda_fp16.h>

#include <mutex>
#include <vector>

// One zero-initial-guess aggregation-AMG V-cycle: Chebyshev smoothing over the l1-Jacobi
// diagonal, smoothed-aggregation transfers, dense coarse solve. The hierarchy operators are
// built outside in build_native_vcycle (aggregation, Galerkin products, l1-Jacobi diagonals,
// prolongators, dense coarse inverse); this class owns device copies of everything it touches
// so a captured CUDA graph stays valid for the object's lifetime.
//
// Per level l (finest = 0, all but the coarsest): A_l as fp16 CSR with a per-row fp32 scale,
// dinv_l = 1 / guard(d_l) with the l1 diagonal d (the relaxation is in the Chebyshev
// coefficients, not here), and the smoothed prolongator P_l with its transpose R_l, both fp32
// CSR, which the finest level also packs to fp16. The coarsest level is only the precomputed
// dense inverse.
//
// The operator is stored as a_ij / max_j|a_ij| in fp16, and the row total is scaled back up after
// the reduction. The row scale is not optional: the stiffness spans more dynamic range than fp16
// covers, and unscaled fp16 costs iterations on some meshes. Callers hand over fp32; add_level
// converts.
//
// apply_block() is stream-ordered and, after a first call at its width, CUDA-graph-capturable (no
// allocations, no host syncs).
// generation() keys PcgAmgSolver's cached CG graph, which embeds pointers into the buffers
// owned here.

// Longest Chebyshev recurrence the per-level coefficient arrays hold. Each degree adds one
// SpMV-shaped kernel per level per sweep.
inline constexpr int kMaxSmootherDegree = 8;

class NativeVCycle {
public:
    struct Level {
        int n = 0;
        int n_coarse = 0;
        // Threads cooperating on one row in this level's SpMV-shaped kernels, from the operator's
        // own shape (see choose_tpr). Never a function of k, so a placement's result does not
        // depend on the block width it was solved at.
        int tpr = 0;
        // Whether the operator is stored and applied in the difference form (see vcycle.cu):
        // a_ij (x_j - x_i) per off-diagonal, with a diagonal slot only where a row has a sum.
        bool diff = false;
        // The level operator as a slot CSR (amg/slot_csr.hpp): row_ptr indexes slots.
        DeviceBuffer<int> row_ptr;
        DeviceBuffer<std::int16_t> cols;
        DeviceBuffer<__half> values;    // a_ij / row_scale[i], in slot order
        DeviceBuffer<float> row_scale;  // max_j |a_ij|, or 1 for an empty row
        DeviceBuffer<float> dinv;
        // P (n, n_coarse) and R = P^T (n_coarse, n), both CSR with indices sorted at setup so
        // the transfer kernels' row sums have a fixed order.
        DeviceBuffer<int> p_row_ptr;
        DeviceBuffer<int> p_col_idx;
        DeviceBuffer<float> p_values;
        DeviceBuffer<int> r_row_ptr;
        DeviceBuffer<int> r_col_idx;
        DeviceBuffer<float> r_values;
        // The finest level's transfers, packed (see vcycle.cu): P's columns as a per-row base and
        // 16-bit offsets, and P's and R's values in fp16, R's the same roundings as P's. Null,
        // with the arrays above in use, where they are not.
        DeviceBuffer<int> p_base;
        DeviceBuffer<std::uint16_t> p_off;
        DeviceBuffer<__half> p_half;
        DeviceBuffer<__half> r_half;
        // (n, k) row-major work buffers, sized for block_k_.
        // The level's RHS, the restricted residual. Null at level 0, which reads the caller's b.
        DeviceBuffer<float> b;
        // The smoother's two ping-pong buffers, also holding the residual between sweeps.
        // Every Chebyshev step gathers x_cur across the whole vector, so it cannot write the
        // buffer it reads and a sweep alternates between these two; two suffice because the
        // step kernel's x_prev read is per-row, so its output may alias x_prev.
        DeviceBuffer<float> x;
        DeviceBuffer<float> r;
    };

    // The Chebyshev degree and the lower end of its interval, as a divisor of the smoother's
    // spectral upper bound.
    NativeVCycle(int degree, float lower_ratio);

    NativeVCycle(const NativeVCycle&) = delete;
    NativeVCycle& operator=(const NativeVCycle&) = delete;

    // Levels go in finest first, then the coarse inverse, which completes the hierarchy.
    // All pointers are device memory; contents are copied into solver-owned buffers on `stream`,
    // which is synchronised before return so the caller may drop its arrays.
    // P is (n_rows, n_coarse) CSR and R is P^T, so both hold p_nnz entries.
    void add_level(int n_rows, int nnz, int n_coarse, int p_nnz, const int* row_ptr,
                   const int* col_idx, const float* values, const float* dinv,
                   const int* p_row_ptr, const int* p_col_idx, const float* p_values,
                   const int* r_row_ptr, const int* r_col_idx, const float* r_values,
                   cudaStream_t stream);
    // ainv is the dense inverse of the coarsest-level matrix, row-major (n x n).
    void set_coarse(int n, const float* ainv, cudaStream_t stream);

    // B and X are row-major (n, k), k in {1, 2, 4, 8}.
    void apply_block(int n, int k, const float* B, float* X, cudaStream_t stream);
    int generation() const { return generation_; }
    // Held by a solve for its whole length: a replayed graph reads the cycle's buffers without
    // calling apply, so two solves sharing one cycle must not overlap.
    std::mutex& mutex() { return mutex_; }
    // Coarsening levels, excluding the coarsest (dense-inverse) one.
    int n_levels() const { return static_cast<int>(levels_.size()); }

private:
    // Host-side Chebyshev coefficients. Step 0 is alpha0 * D^-1 b from a zero guess; step s > 0 is
    //     x_out = c_cur[s-1] x_cur + c_prev[s-1] x_prev + alpha[s-1] D^-1 (b - A x_cur).
    // They depend only on the smoother interval, which the l1 diagonal fixes to
    // [1 / lower_ratio, 1] on every level, so one set serves the whole hierarchy.
    struct Cheby {
        float alpha0 = 0.0f;
        float c_cur[kMaxSmootherDegree] = {};
        float c_prev[kMaxSmootherDegree] = {};
        float alpha[kMaxSmootherDegree] = {};
    };

    void ensure_block_buffers(int k);
    template <int K>
    void run_cycle(const float* b, float* x, cudaStream_t stream);

    std::vector<Level> levels_;
    Cheby cheby_;
    int degree_;
    int coarse_n_ = 0;
    // The coarse inverse / coarse_scale_, in fp16 (see set_coarse).
    DeviceBuffer<__half> coarse_ainv_;
    float coarse_scale_ = 1.0f;
    DeviceBuffer<float> coarse_b_;
    DeviceBuffer<float> coarse_x_;
    int block_k_ = 0;
    int generation_;
    std::mutex mutex_;
};
