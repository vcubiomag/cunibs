#pragma once
#include "core/common.hpp"
#include "core/device_math.cuh"

#include <cuda/std/array>

#include <cstdint>

// Column encoding for the CSRs the solve streams every iteration: the fp64 CG operator and every
// V-cycle level. A node's neighbours sit close to it in the spatially ordered numbering, so a
// column is stored as a 15-bit signed offset from its row, which covers 96% of a head mesh's
// nonzeros and makes the column stream half the bytes of an int32 index.
//
// The rest are the jumps a space-filling curve makes across its own cell boundaries. Such a
// column takes two consecutive slots, high half then low half, 14 bits each, and the second slot
// carries a zero value. The top two bits tag the three kinds, so every slot decodes on its own:
//     00, 11   near: the offset itself, in [-16384, 16383]
//     10       far, high half
//     01       far, low half
// A low-half slot decodes to its own row. Its value is zero, so the term it adds is a signed zero
// and no sum changes; what matters is that every kernel walks the same slots in the same lanes,
// which keeps the CG kernels' association, and so block-width invariance, intact.

constexpr int kSlotNearMin = -16384;
constexpr int kSlotNearMax = 16383;
constexpr int kSlotHalfBits = 14;
constexpr int kSlotHalfMask = (1 << kSlotHalfBits) - 1;
// Columns a far pair can address.
constexpr std::int64_t kSlotMaxColumns = std::int64_t{1} << (2 * kSlotHalfBits);

__device__ __forceinline__ int slot_column(const std::int16_t* __restrict__ cols, int j, int row) {
    const int c = cols[j];
    if (c > kSlotNearMax) return row;
    if (c >= kSlotNearMin) return row + c;
    return ((c & kSlotHalfMask) << kSlotHalfBits) | (cols[j + 1] & kSlotHalfMask);
}

// The columns of the U slots j, j + stride, ... of one row, the slots at or past `end` left as the
// row itself, read from cols less `off` (a staged copy starting at slot off). Every column load of
// the round is issued before any is decoded, and a far pair's low half is a predicated load, not a
// branch: a branch between the steps would hold each step's gather behind the one before it,
// leaving a lane one load in flight where the bandwidth of a large GPU needs several.
template <int U>
__device__ __forceinline__ void slot_columns(const std::int16_t* __restrict__ cols, int row, int j,
                                             int stride, int end, int (&col)[U], int (&c)[U],
                                             int off = 0) {
#pragma unroll
    for (int u = 0; u < U; ++u) c[u] = (j + u * stride < end) ? cols[j + u * stride - off] : 0;
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool far_pair = c[u] < kSlotNearMin;
        const int lo = far_pair ? cols[j + u * stride + 1 - off] : 0;
        col[u] = c[u] > kSlotNearMax
                     ? row
                     : (far_pair
                            ? (((c[u] & kSlotHalfMask) << kSlotHalfBits) | (lo & kSlotHalfMask))
                            : row + c[u]);
    }
}

template <int U>
__device__ __forceinline__ void slot_columns(const std::int16_t* __restrict__ cols, int row, int j,
                                             int stride, int end, int (&col)[U], int off = 0) {
    int c[U];
    slot_columns<U>(cols, row, j, stride, end, col, c, off);
}

// Whether this device's SMs hold at most 1536 resident threads (sm_75, sm_86/87/89, sm_120/121).
// There the operator kernels run out of warps before bandwidth, and rounds of several slots per
// lane, all of their loads in flight together, buy back the parallelism; an SM of 2048 threads
// (sm_70/80/90/100) already has it, and the rounds' registers cost it occupancy instead.
#if defined(__CUDA_ARCH__) &&                                               \
    (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870 || \
     __CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
constexpr bool kFewWarpsPerSm = true;
#else
constexpr bool kFewWarpsPerSm = false;
#endif

// Slots a lane takes per round of a row loop over (n, K) operands with TPR lanes a row, all of
// their loads in flight together. A round keeps each lane's slots in the order the plain strided
// loop takes them, so the sums do not change, and whether a kernel rounds never moves a result. A
// wide-row level is L2-resident and its lanes walk several slots each, so rounding shortens the
// chain of round trips everywhere; a narrow-row level rounds only on SMs short of warps. A wide K
// already gathers K floats per slot, and its round would cost the registers the occupancy floors
// leave.
template <int K, int TPR>
constexpr int kRoundSlots =
    (kFewWarpsPerSm || TPR >= 16) ? ((K <= 2) ? 4 : (K == 4 ? 2 : 1)) : 1;

// acc plus the term a slot adds: in the plain form v x_col; in the difference form (DIFF)
// v (x_col - x_row), except for the diagonal slot (raw column 0), which holds the row's sum.
template <bool DIFF>
__device__ __forceinline__ float slot_term(int raw, float v, float xc, float xr, float acc) {
    if constexpr (DIFF) return __fmaf_rn(v, (raw == 0) ? xc : xc - xr, acc);
    return __fmaf_rn(v, xc, acc);
}

__device__ __forceinline__ float slot_value(float v) { return v; }
__device__ __forceinline__ float slot_value(__half v) { return __half2float(v); }

// One warp fraction per row of an fp32 or fp16 slot CSR: strided partial products over the row's
// nonzeros, then a fixed-order shuffle reduction leaving the row total in lane 0. Threads whose
// row is past the end still reach the shuffle with zero accumulators, which is why the mask is the
// full warp. The fixed order is what keeps an apply run-to-run deterministic.
//
// TPR is a template argument so the strided loop and the shuffle tree fold. It is a property of
// the operator and never of K, which is what keeps a placement's result identical at every block
// width.
template <int K, int TPR, bool DIFF, class V>
__device__ __forceinline__ void row_spmv(int n, const int* __restrict__ row_ptr,
                                         const std::int16_t* __restrict__ cols,
                                         const V* __restrict__ vals,
                                         const float* __restrict__ x, int row, int lane,
                                         cuda::std::array<float, K>& sum) {
    constexpr int U = kRoundSlots<K, TPR>;
    sum = {};
    if (row < n) {
        const WidthView<const float, K> xv_rows(x, n);
        cuda::std::array<float, K> xr{};
        if constexpr (DIFF) load_row<K>(&xv_rows(row, 0), xr);
        const int row_e = row_ptr[row + 1];
        if constexpr (U == 1) {
            for (int j = row_ptr[row] + lane; j < row_e; j += TPR) {
                const float v = slot_value(vals[j]);
                const int raw = DIFF ? cols[j] : 0;
                cuda::std::array<float, K> xv;
                load_row<K>(&xv_rows(slot_column(cols, j, row), 0), xv);
#pragma unroll
                for (int c = 0; c < K; ++c) sum[c] = slot_term<DIFF>(raw, v, xv[c], xr[c], sum[c]);
            }
        }
        for (int j = row_ptr[row] + lane; U > 1 && j < row_e; j += U * TPR) {
            int col[U], raw[U];
            slot_columns<U>(cols, row, j, TPR, row_e, col, raw);
            float v[U];
            cuda::std::array<float, K> xv[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const bool in = j + u * TPR < row_e;
                v[u] = in ? slot_value(vals[j + u * TPR]) : 0.0f;
                if (in) load_row<K>(&xv_rows(col[u], 0), xv[u]);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (j + u * TPR < row_e) {
#pragma unroll
                    for (int c = 0; c < K; ++c)
                        sum[c] = slot_term<DIFF>(raw[u], v[u], xv[u][c], xr[c], sum[c]);
                }
            }
        }
    }
    warp_reduce_sum<TPR>(sum);
}
