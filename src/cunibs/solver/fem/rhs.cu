#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

// The right-hand side of each part of the mesh, b_q[i] = sum_{e with i, part_e = q} neg_vc_e g_ei .
// a_e for a_e the mean of the nodal dA/dt over element e. A thread takes a node and walks its
// corners in node2corner order, which fixes the sums' order. The part is matched by an unrolled
// compare so the sums stay in registers.
__global__ void rhs_parts_kernel(const float3* __restrict__ dadt, const float3* __restrict__ g,
                                 const float* __restrict__ neg_vc,
                                 const std::int8_t* __restrict__ part,
                                 const int4* __restrict__ tet_nodes, const int* __restrict__ ptr,
                                 const int* __restrict__ idx, float* __restrict__ b, int n_parts,
                                 int n_nodes) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n_nodes) return;
    float sums[kMaxRhsParts] = {};
    for (int p = ptr[node]; p < ptr[node + 1]; ++p) {
        const int corner = idx[p], e = corner >> 2;
        const int4 t = tet_nodes[e];
        const float3 a = 0.25f * (dadt[t.x] + dadt[t.y] + dadt[t.z] + dadt[t.w]);
        const float along = dot(g[corner], a), v = neg_vc[e];
        const int mine = part[e];
#pragma unroll
        for (int q = 0; q < kMaxRhsParts; ++q) {
            if (q == mine) sums[q] = fmaf(v, along, sums[q]);
        }
    }
#pragma unroll
    for (int q = 0; q < kMaxRhsParts; ++q) {
        if (q < n_parts) b[static_cast<std::int64_t>(q) * n_nodes + node] = sums[q];
    }
}

// Lanes per row in the apply. Four lanes read a 64-byte stretch of a ~14-nonzero row per step. It
// must not depend on k: it fixes each column's sum order, which is what keeps a placement's b the
// same at every block width.
constexpr int kRhsOpTpr = 4;

// a is the nodal field interleaved (n_nodes, K, 3), so a neighbour's K placements are one
// contiguous gather.
template <int K>
__global__ void __launch_bounds__(kBlock)
    rhs_operator_kernel(int n, const int* __restrict__ indptr, const float4* __restrict__ op,
                        const float* __restrict__ a, float* __restrict__ b) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) / kRhsOpTpr;
    const int lane = static_cast<int>(threadIdx.x) % kRhsOpTpr;
    cuda::std::array<float, K> acc{};
    if (row < n) {
        const int row_e = indptr[row + 1];
        for (int p = indptr[row] + lane; p < row_e; p += kRhsOpTpr) {
            const float4 v = op[p];
            const auto t = load_row<3 * K>(a, __float_as_int(v.w));
#pragma unroll
            for (int c = 0; c < K; ++c) {
                acc[c] += fmaf(v.z, t[3 * c + 2], fmaf(v.y, t[3 * c + 1], v.x * t[3 * c]));
            }
        }
    }
    warp_reduce_sum<kRhsOpTpr>(acc);
    if (row < n && lane == 0) store_row<K>(b, row, acc);
}

}  // namespace

void launch_rhs_parts(const float3* dadt, const float3* g, const float* neg_vc,
                      const std::int8_t* part, const int4* tet_nodes, const int* ptr,
                      const int* idx, float* b, int n_parts, int n_nodes, cudaStream_t stream) {
    if (n_parts < 1 || n_parts > kMaxRhsParts) {
        throw std::invalid_argument("rhs_parts: between 1 and " + std::to_string(kMaxRhsParts) +
                                    " parts");
    }
    launch_threads(n_nodes, rhs_parts_kernel, stream, dadt, g, neg_vc, part, tet_nodes, ptr, idx,
                   b, n_parts, n_nodes);
}

void launch_rhs_operator(const int* indptr, const float4* op, const float* a, float* b,
                         int n_nodes, int k, cudaStream_t stream) {
    dispatch<kStageWidths>(k, "RHS operator supports k in [1, 8]", [&]<int K>() {
        launch_threads(std::int64_t{n_nodes} * kRhsOpTpr, rhs_operator_kernel<K>, stream, n_nodes,
                       indptr, op, a, b);
    });
}
