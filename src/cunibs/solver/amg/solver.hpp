#pragma once
#include <mutex>
#include <vector>

#include "amg/slot_csr.hpp"
#include "core/common.hpp"

class NativeVCycle;

struct PcgResult {
    // Iterations the block ran, which is what its slowest column took.
    int iterations = 0;
    // Per column: |b - A x| / |b| of the fp64 residual, and the iterations the column ran before
    // it froze, which is what it would have taken alone.
    std::vector<double> relative_residual;
    std::vector<int> column_iterations;
};

// An operator affine in per-column coefficients, A(sigma) = sum_t sigma_t A_t, on one pattern.
class AffineTerms {
public:
    // A slot names its part in a byte.
    static constexpr int kMaxTerms = 256;

    // Every part's rows sum to zero. Runs on `stream` and synchronises it.
    AffineTerms(const Csr& parts, cudaStream_t stream);

    int n() const { return n_; }
    int n_terms() const { return n_terms_; }

private:
    friend class PcgAmgSolver;
    // The operator whose column c is A(sigma[c]), for a host sigma (k, n_terms).
    SlotOperator at(const double* sigma, int k, cudaStream_t stream);

    int n_;
    int n_terms_;
    SlotCsr<float> slots_;
    DeviceBuffer<float> sigma_;
};

// Preconditioned CG for A x = b with A symmetric, its rows summing to zero. The potential such an
// operator determines is free by a constant, and b must sum to zero for there to be one: its mean
// is taken off.
//
// The iteration runs in fp32 on an fp64 x. Its recurrence tracks the true residual over about six
// decades, so a solve is a sequence of stages, each run until every column has dropped by
// kStageDrop or met tolerance by the recurrence, then checked against the fp64 residual and, where
// that has not met tolerance, continued from it.
class PcgAmgSolver {
public:
    // Runs on `stream` and synchronises it, so the caller may drop its arrays on return.
    PcgAmgSolver(const Csr& a, cudaStream_t stream);

    int n() const { return n_; }

    // k independent solves in lockstep over row-major (n, k) operands, k in kBlockWidths, which
    // share every read of the operator and the preconditioner. X0, null for zero, is where they
    // start. `terms`, when given, replaces the solver's own matrix: column c's is
    // terms->A(sigma[c]).
    PcgResult solve(NativeVCycle& preconditioner, const float* B, double* X, int k,
                    double tolerance, int max_iters, cudaStream_t stream, const float* X0,
                    AffineTerms* terms, const double* sigma);

    // Y = A X for row-major (n, k) operands, in the arithmetic an iteration applies A in. `terms`
    // and `sigma` are solve's. Synchronises `stream`.
    void apply(const float* X, float* Y, int k, cudaStream_t stream, AffineTerms* terms,
               const double* sigma);

private:
    void ensure_block_buffers(int k);
    SlotOperator matrix(AffineTerms* terms, const double* sigma, int k, cudaStream_t stream) const;

    // Serialises the calls, which share the buffers below; the bindings release the GIL.
    std::mutex mutex_;
    int n_;
    SlotCsr<float> slots_;

    // (n, k) work buffers for the widest block so far.
    int block_k_ = 0;
    DeviceBuffer<float> r_;
    DeviceBuffer<float> p_;
    DeviceBuffer<float> ap_;
    DeviceBuffer<double> partials_;
    // kMaxStageBlock entries per scalar, and as many again for the second of the norms.
    DeviceBuffer<double> scalars_;
    DeviceBuffer<float> steps_;
    PinnedBuffer<double> host_;
    PinnedBuffer<float> host_alpha_;
};
