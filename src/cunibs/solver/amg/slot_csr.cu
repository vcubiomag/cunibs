#include "amg/slot_csr.hpp"
#include "core/launch.cuh"
#include "core/scan.cuh"
#include "core/slot_csr.cuh"

#include <cuda_fp16.h>

#include <stdexcept>

namespace {

// f(part, column, value) for each off-diagonal nonzero of a row, part by part.
template <typename F>
__device__ __forceinline__ void for_each_coupling(const Csr& a, int row, F&& f) {
    for (int t = 0; t < a.n_parts; ++t) {
        const float* const values = a.values + static_cast<std::int64_t>(t) * a.nnz;
        for (int p = a.row_ptr[row]; p < a.row_ptr[row + 1]; ++p) {
            if (a.col_idx[p] != row && values[p] != 0.f) f(t, a.col_idx[p], values[p]);
        }
    }
}

__global__ void slot_count_kernel(Csr a, int* __restrict__ counts) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n) return;
    int slots = 0;
    for_each_coupling(a, row,
                      [&](int, int col, float) { slots += slot_is_near(row, col) ? 1 : 2; });
    counts[row] = slots;
}

template <typename V>
__global__ void slot_fill_kernel(Csr a, const float* __restrict__ row_scale,
                                 const int* __restrict__ ptr, std::int16_t* __restrict__ cols,
                                 V* __restrict__ vals, std::uint8_t* __restrict__ terms) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n) return;
    const float scale = row_scale ? row_scale[row] : 1.f;
    int s = ptr[row];
    for_each_coupling(a, row, [&](int t, int col, float value) {
        const auto put = [&](int slot, float v) {
            cols[s] = static_cast<std::int16_t>(slot);
            vals[s] = static_cast<V>(v);
            if (terms) terms[s] = static_cast<std::uint8_t>(t);
            ++s;
        };
        if (slot_is_near(row, col)) {
            put(col - row, scale * value);
        } else {
            put(0x8000 | (col >> kSlotHalfBits), scale * value);
            put(0x4000 | (col & kSlotHalfMask), 0.f);
        }
    });
}

}  // namespace

template <typename V>
SlotCsr<V> build_slot_csr(const Csr& a, const float* row_scale, bool with_terms,
                          cudaStream_t stream, const char* origin) {
    if (a.n > kSlotMaxColumns) {
        throw std::invalid_argument("slot CSR: too many columns for a far pair to address");
    }
    const std::size_t entries = static_cast<std::size_t>(a.n) + 1;
    const auto counts = scratch_alloc<int>(entries, stream, origin, "slot counts");
    launch_threads(a.n, slot_count_kernel, stream, a, counts.get());
    SlotCsr<V> out;
    out.ptr = device_alloc<int>(entries, origin, "slot ptr");
    // The products read whole aligned quads, so an array ends on one, and what it holds past the
    // last slot is zero.
    const int slots = whole_quads(scan_counts(a.n, counts.get(), out.ptr.get(), stream, origin));
    const auto alloc = [&]<typename T>(DeviceBuffer<T>& buffer, const char* what) {
        buffer = device_alloc<T>(slots, origin, what);
        zero_async(buffer.get(), slots, stream, origin, what);
    };
    alloc(out.cols, "slot cols");
    alloc(out.vals, "slot values");
    if (with_terms) alloc(out.terms, "slot terms");
    launch_threads(a.n, slot_fill_kernel<V>, stream, a, row_scale, out.ptr.get(), out.cols.get(),
                   out.vals.get(), out.terms.get());
    sync_stream(stream, origin, "slots");
    return out;
}

template SlotCsr<float> build_slot_csr(const Csr&, const float*, bool, cudaStream_t,
                                       const char*);
template SlotCsr<__half> build_slot_csr(const Csr&, const float*, bool, cudaStream_t,
                                        const char*);
