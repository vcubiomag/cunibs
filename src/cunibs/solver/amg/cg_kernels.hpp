#pragma once
#include <cstdint>
#include "amg/slot_csr.hpp"
#include "core/common.hpp"

// Launchers for the mixed-precision CG kernels (block_cg.cu), for k in {1, 2, 4, 8}. All dense
// operands are row-major (n, k). k = 1 is a compiled width like any other, so the single-RHS
// solve runs the same kernels in the same summation order as a wider block. The CG vectors are
// fp32 but for x, which is fp64; the fp64 operator and residual are what convergence is checked
// against.

int bcg_partials_blocks(int n);
// row_ptr/cols/vals are a slot CSR (amg/slot_csr.hpp), vals laid out in its slots.
void launch_bcsrmv_f64_block(int n, int k, const int* row_ptr, const std::int16_t* cols,
                             const double* vals, const double* x, double* y,
                             cudaStream_t stream);
// The same operator in difference form over fp32 vectors, with vals from launch_diff_values.
void launch_bcsrmv_diff_block(int n, int k, const int* row_ptr, const std::int16_t* cols,
                              const float* vals, const float* x, float* y, cudaStream_t stream);
// Setup only: the fp32 difference-form values of a slot CSR whose rows, or affine segments, are
// [bounds[i], bounds[i + 1]): the diagonal slot carries the segment's sum where that is more than
// tol times its l1 norm, and zero elsewhere.
void launch_diff_values(int n_segs, const int* bounds, const std::int16_t* cols,
                        const double* vals, double tol, float* out, cudaStream_t stream);
// y = A(sigma_c) x_c for an operator affine in per-column coefficients. sigma is [column][term] for
// kMaxStageBlock columns.
void launch_affine_spmv_block(int n, int k, const AffineSlots& op, const double* sigma,
                              const double* x, double* y, cudaStream_t stream);
// Setup only. The difference-form operator (ptr, cols, vals) without the diagonal slots whose value
// is zero, which add nothing: every row's but the deflation support's. out.ptr, out.cols and
// out_vals are allocated here.
void drop_empty_diagonals(int n, const int* ptr, const std::int16_t* cols, const float* vals,
                          SlotCsr& out, DeviceBuffer<float>& out_vals, cudaStream_t stream);

// The affine operator in difference form, vals being op's in launch_diff_values' form and sigma
// fp32 [column][term].
void launch_affine_diff_block(int n, int k, const AffineSlots& op, const float* vals,
                              const float* sigma, const float* x, float* y, cudaStream_t stream);
void launch_bcg_dot(int n, int k, const float* x, const float* y, double* partials, double* out,
                    cudaStream_t stream);
void launch_bcg_norm2(int n, int k, const double* x, double* partials, double* out,
                      cudaStream_t stream);
// Deflation of the constant vector (see block_cg.cu). The state a solve reads: the rows of the
// support of A 1, Aw on them laid out [row][column] for kMaxStageBlock columns, and 1/E per column
// (0 switches that column's deflation off).
struct Deflation {
    int n_rows = 0;
    const int* rows = nullptr;
    const double* aw = nullptr;
    const double* inv_e = nullptr;
};
// Setup only: writes into rows (n entries) the rows whose sum exceeds tol times their l1 norm, in
// row order, and returns how many there are. Synchronises the stream.
int select_deflation_rows(int n, const int* row_ptr, const double* vals, double tol, int* rows,
                          cudaStream_t stream);
// Aw on the support from the operator's values, the same in every column, and 1/E.
void launch_bcg_defl_from_values(int n_s, const int* rows, const int* row_ptr,
                                 const double* vals, double* aw, double* inv_e,
                                 cudaStream_t stream);
// The same for an affine operator: column c's Aw is sum_t sigma[c, t] aw_t[t], sigma laid out
// [column][term] for kMaxStageBlock columns.
void launch_bcg_defl_affine(int n_s, int n_terms, const double* aw_t, const double* sigma,
                            double* aw, double* inv_e, cudaStream_t stream);
// x <- x + Q r and r <- r - A Q r for the starting pair; also writes the new sum(r).
void launch_bcg_deflate_start(int n, int k, Deflation defl, double* x, float* r,
                              double* partials, double* rsum, cudaStream_t stream);
// converged is a k-wide 0/1 device mask the caller initialises and mark_converged rewrites each
// iteration. A frozen column gets alpha = beta = 0, which leaves its x and r exactly where they
// were.
//
// pap = p . Ap per column, then alpha = rz / pap and its negation.
void launch_bcg_dot_alpha(int n, int k, const float* p, const float* ap, const double* rz,
                          const double* converged, double* partials, double* pap, double* alpha,
                          double* neg_alpha, cudaStream_t stream);
// r -= alpha Ap. norms_sums is 2k wide: |r|^2 per column, then sum(r); converged is then marked
// for the columns whose |r| is within tolerance of ref_sq's.
void launch_bcg_update_r_norm(int n, int k, const double* neg_alpha, const float* ap, float* r,
                              double* partials, double* norms_sums, const double* ref_sq,
                              const double* tolerance, double* converged, cudaStream_t stream);
// The preconditioned residual is z = zf + shift per column; these write that shift and the
// deflated r . z, and the init form also sets p0 = z0.
void launch_bcg_dot_beta(int n, int k, const float* zf, const float* r, Deflation defl,
                         const double* converged, const double* rsum, double* partials,
                         double* rz, double* beta, double* shift, cudaStream_t stream);
void launch_bcg_dot_init(int n, int k, const float* zf, const float* r, Deflation defl,
                         const double* rsum, double* partials, double* rz, double* shift,
                         float* p, cudaStream_t stream);
// Restarts the columns `mask` marks from the residual already in r and its preconditioned zf:
// their sum(r), r . z, shift and p = z, as at the start of a solve. Other columns are untouched.
void launch_bcg_restart(int n, int k, const float* zf, const float* r, Deflation defl,
                        const double* mask, double* partials, double* rsum, double* rz,
                        double* shift, float* p, cudaStream_t stream);
// x += alpha p, then p = beta p + z, in one pass over p.
void launch_bcg_update_p(int n, int k, const double* alpha, const double* beta,
                         const double* shift, const float* zf, float* p, double* x,
                         cudaStream_t stream);
// r = b - ap in fp64: |r|^2 per column into norms (k wide), and r rounded into the fp32 r for the
// columns whose `write` entry is nonzero, or all of them when write is null. A null ap is zero.
void launch_bcg_residual(int n, int k, const double* b, const double* ap, const double* write,
                         float* r, double* partials, double* norms, cudaStream_t stream);
