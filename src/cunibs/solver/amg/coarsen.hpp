#pragma once
#include "amg/slot_csr.hpp"

// What a level's matrix gives the next: dinv[i] = 1 / (sign(a_ii) * sum_j |a_ij|), the diagonal
// included in the sum, and 1 where that is zero; and in aggregates the coarse row each row joins.
// Returns how many coarse rows there are, each with at least one row. Synchronises the stream.
int aggregate_rows(const Csr& a, float* dinv, int* aggregates, cudaStream_t stream);
