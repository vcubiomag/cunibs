#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cstdint>

namespace {

// Nodes are in millimetres and the FEM works in metres: a cross product of two edges scales as mm^2
// and the determinant as mm^3.
constexpr double kGradScale = 1e3;
constexpr double kVolumeScale = 1e-9 / 6.0;

// The determinant of a tetrahedron of this flatness, 12 (3 V)^(2/3) over the sum of the squared
// edges, whose edges from one node are a, b and c.
__device__ __forceinline__ float determinant_at(float flatness, float3 a, float3 b, float3 c) {
    const float3 sum = a + b + c;
    const float edges = 4.0f * (dot(a, a) + dot(b, b) + dot(c, c)) - dot(sum, sum);
    const float q = flatness / 12.0f * edges;
    return 2.0f * q * sqrtf(q);
}

// One thread per tetrahedron. With T the matrix whose rows are the edges n_i - n_0 for i = 1..3,
// the gradients of the basis functions of nodes 1..3 are the columns of T^-1, the cross products of
// the edge pairs over the determinant, and node 0's is minus their sum.
//
// In fp64 up to the result: a flat tetrahedron's determinant is a small difference of large terms.
// One that is flatter than least_flatness gets the determinant of that flatness. It then counts as
// thicker than it is, and the products V g stay what they were. A determinant of zero gives NaN.
__global__ void tet_geometry_kernel(const double3* __restrict__ nodes_mm,
                                    const int4* __restrict__ tet_nodes, float3* __restrict__ g,
                                    float* __restrict__ vols, double3* __restrict__ centers_mm,
                                    float least_flatness, int n_tet) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_tet) return;
    const int4 t = tet_nodes[e];
    const double3 n0 = nodes_mm[t.x], n1 = nodes_mm[t.y], n2 = nodes_mm[t.z], n3 = nodes_mm[t.w];
    centers_mm[e] = 0.25 * (n0 + n1 + n2 + n3);
    const double3 a = n1 - n0, b = n2 - n0, c = n3 - n0;
    const double3 across = cross(b, c);
    const double signed_det = dot(a, across);
    const float least = determinant_at(least_flatness, narrow(a), narrow(b), narrow(c));
    const double det =
        signed_det * fmaxf(1.0f, least / fabsf(static_cast<float>(signed_det)));
    const double inv = kGradScale / det;
    const double3 g1 = inv * across, g2 = inv * cross(c, a), g3 = inv * cross(a, b);
    float3* const out = g + std::int64_t{4} * e;
    out[0] = narrow(-1.0 * (g1 + g2 + g3));
    out[1] = narrow(g1);
    out[2] = narrow(g2);
    out[3] = narrow(g3);
    vols[e] = static_cast<float>(fabs(det) * kVolumeScale);
}

// The stiffness matrix over its pattern,
//     A_ij = sum_{e with i, j} vc_e (g_ei . g_ej),    vc = volume x conductivity,
// and beside it, unless op is null, the forward right-hand side's operator on the nodal dA/dt a. An
// element's dA/dt is the mean of its nodes', so b = -sum_e vc_e g_ei . a_e is
//     b_i = sum_j B_ij . a_j,    B_ij = -sum_{e with i, j} (vc_e / 4) g_ei,
// a 3-vector, which op packs with its column's bits so that it is one 16-byte load.
//
// A warp takes a row and each lane one of its nonzeros. The lanes walk the row's corners together,
// so a corner is read once for all of them, and in node2corner order, which fixes the sums' order.
__global__ void __launch_bounds__(kBlock)
    assemble_rows_kernel(const float3* __restrict__ g, const float* __restrict__ vc,
                         const int4* __restrict__ tet_nodes, const int* __restrict__ ptr,
                         const int* __restrict__ idx, const int* __restrict__ indptr,
                         const int* __restrict__ indices, float* __restrict__ values,
                         float4* __restrict__ op, int n_rows) {
    constexpr int kWarps = kBlock / kWarp;
    const int row = blockIdx.x * kWarps + threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    if (row >= n_rows) return;
    for (int p = indptr[row] + lane; p < indptr[row + 1]; p += kWarp) {
        const int col = indices[p];
        float a = 0.0f;
        float3 b = make_float3(0.0f, 0.0f, 0.0f);
        for (int q = ptr[row]; q < ptr[row + 1]; ++q) {
            const int corner = idx[q], e = corner >> 2;
            const int4 t = tet_nodes[e];
            const int j = t.x == col ? 0 : t.y == col ? 1 : t.z == col ? 2 : t.w == col ? 3 : -1;
            if (j < 0) continue;
            const float3 gi = g[corner];
            const float s = vc[e];
            a = fmaf(s, dot(gi, g[4 * e + j]), a);
            b = mul_add(-0.25f * s, gi, b);
        }
        values[p] = a;
        if (op != nullptr) op[p] = make_float4(b.x, b.y, b.z, __int_as_float(col));
    }
}

}  // namespace

void launch_tet_geometry(const double3* nodes_mm, const int4* tet_nodes, float3* g, float* vols,
                         double3* centers_mm, float least_flatness, int n_tet,
                         cudaStream_t stream) {
    launch_threads(n_tet, tet_geometry_kernel, stream, nodes_mm, tet_nodes, g, vols, centers_mm,
                   least_flatness, n_tet);
}

void launch_assemble_rows(const float3* g, const float* vc, const int4* tet_nodes, const int* ptr,
                          const int* idx, const int* indptr, const int* indices, float* values,
                          float4* op, int n_rows, cudaStream_t stream) {
    launch_threads(std::int64_t{n_rows} * kWarp, assemble_rows_kernel, stream, g, vc, tet_nodes,
                   ptr, idx, indptr, indices, values, op, n_rows);
}
