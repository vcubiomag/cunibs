#pragma once
#include <cstdint>

#include "core/common.hpp"

// A matrix, or n_parts matrices on one pattern with values (n_parts, nnz).
struct Csr {
    int n;
    int nnz;
    const int* row_ptr;
    const int* col_idx;
    const float* values;
    int n_parts = 1;
};

// The off-diagonal nonzeros of a matrix whose rows sum to zero, in slots (see core/slot_csr.cuh),
// or those of a matrix's parts, a row holding them part by part. ptr indexes slots: a row has one
// per nonzero and one more per far column. terms names each slot's part.
template <typename V>
struct SlotCsr {
    DeviceBuffer<int> ptr;
    DeviceBuffer<std::int16_t> cols;
    DeviceBuffer<V> vals;
    DeviceBuffer<std::uint8_t> terms;
};

// The slots of a in float or __half, each row times row_scale's entry unless that is null, with
// terms only on request. Setup only: it runs on `stream` and synchronises it, so the caller may
// drop its arrays.
template <typename V>
SlotCsr<V> build_slot_csr(const Csr& a, const float* row_scale, bool with_terms,
                          cudaStream_t stream, const char* origin);

// What a kernel reads of an operator. A plain operator's slots carry the matrix's own values. An
// affine one's carry its parts', `terms` naming each slot's part t and sigma[t][c] the coefficient
// column c gives that part, with kMaxStageBlock columns per part.
struct SlotOperator {
    const int* ptr = nullptr;
    const std::int16_t* cols = nullptr;
    const float* vals = nullptr;
    const std::uint8_t* terms = nullptr;
    const float* sigma = nullptr;
};

// Threads sharing a row of a product with the finest level's matrix, the CG's or the V-cycle's. Two
// keep the K = 1 gather coalesced, which one does not.
constexpr int kFineTpr = 2;
inline int fine_blocks(int n) { return static_cast<int>(grid_for(std::int64_t{n} * kFineTpr)); }
