#pragma once
#include "amg/slot_csr.hpp"
#include "core/common.hpp"

#include <cuda_fp16.h>

// Launchers for the mixed-precision block CG, for k in kBlockWidths. Dense operands are row-major
// (n, k), fp32 but for the iterate x and the preconditioner's result z. Per-column scalars are
// k-wide device arrays.
//
// The kernels that hold a dot product's operands already leave its partials, cg_partials(n) per
// column at most, for the scalar kernel that follows.
//
// norms are each column's rr = |r|^2, then each column's r . D^-1 r for the scaling dinv.
//
// A column is frozen while its rr is at or below its target: its alpha and beta are zero,
// which leaves its x and r as they are, so its answer does not depend on the block's other columns.

int cg_partials(int n);

// mean = sum(b) / n.
void launch_cg_mean(int n, int k, const float* b, double* partials, double* mean,
                    cudaStream_t stream);
// r = b - mean - A x, evaluated in fp64, and norms. A null x is zero.
void launch_cg_residual(int n, int k, const SlotOperator& a, const float* b, const double* mean,
                        const double* x, const float* dinv, float* r, double* partials,
                        double* norms, cudaStream_t stream);
// ap = A p, and the partials of p . Ap.
void launch_cg_apply(int n, int k, const SlotOperator& a, const float* p, float* ap,
                     double* partials, cudaStream_t stream);
// alpha = rz / (p . Ap).
void launch_cg_alpha(int n, int k, const double* partials, const double* rz, const double* rr,
                     const double* target, float* alpha, cudaStream_t stream);
// r -= alpha Ap, and norms.
void launch_cg_update_r(int n, int k, const float* alpha, const float* ap, const float* dinv,
                        float* r, double* partials, double* norms, cudaStream_t stream);
// beta = r . z / rz and rz = r . z, from the partials the preconditioner leaves.
void launch_cg_beta(int n, int k, const double* partials, const double* rr, const double* target,
                    double* rz, float* beta, cudaStream_t stream);
// x += alpha p, then p = z + beta p unless z is null.
void launch_cg_update_p(int n, int k, const float* alpha, const float* beta, const __half* z,
                        float* p, double* x, cudaStream_t stream);
