#pragma once
#include "core/common.hpp"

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
        const bool far = c[u] < kSlotNearMin;
        const int lo = far ? cols[j + u * stride + 1 - off] : 0;
        col[u] = c[u] > kSlotNearMax
                     ? row
                     : (far ? (((c[u] & kSlotHalfMask) << kSlotHalfBits) | (lo & kSlotHalfMask))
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
