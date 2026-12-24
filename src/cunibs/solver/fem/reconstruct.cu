#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

namespace {

// E = -grad v - dA/dt and |E| on each tetrahedron, for K placements.
template <int K>
__global__ void reconstruct_kernel(const double* __restrict__ v,
                                   const int4* __restrict__ tet_nodes,
                                   const float3* __restrict__ g, const float3* __restrict__ dadt,
                                   int n_dadt, Pack<float3> e_out, Pack<float> magn_out,
                                   int n_tet) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_tet) return;
    const int4 t = tet_nodes[e];
    const auto grad = element_gradient<K>(v, t, g + std::int64_t{4} * e);
#pragma unroll
    for (int c = 0; c < K; ++c) {
        const auto at = [&](int node) {
            return dadt[static_cast<std::int64_t>(node) * n_dadt + min(c, n_dadt - 1)];
        };
        const float3 a = 0.25f * (at(t.x) + at(t.y) + at(t.z) + at(t.w));
        const float3 field = -1.0f * (grad[c] + a);
        if (e_out[c] != nullptr) e_out[c][e] = field;
        if (magn_out[c] != nullptr) magn_out[c][e] = sqrtf(dot(field, field));
    }
}

}  // namespace

void launch_reconstruct(const double* v, const int4* tet_nodes, const float3* g,
                        const float3* dadt, int n_dadt, const Pack<float3>& e_out,
                        const Pack<float>& magn_out, int n_tet, int k, cudaStream_t stream) {
    dispatch<kStageWidths>(k, "reconstruct supports k in [1, 8]", [&]<int K>() {
        launch_threads(n_tet, reconstruct_kernel<K>, stream, v, tet_nodes, g, dadt, n_dadt, e_out,
                       magn_out, n_tet);
    });
}
