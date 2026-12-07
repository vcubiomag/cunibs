#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

// Assign one thread per tetrahedron to avoid scatter writes.
//   grad_v[k] = Σ_i v[tet_nodes[e,i]] · g[e,i,k]
//   E[e]      = −grad_v − dadt_elm[e]
//   magnE[e]  = ‖E[e]‖
//
// The P1 gradients of a tetrahedron sum to zero, so grad_v = Σ_{i≥1} (v_i − v_0) g_i. The
// differences are the only fp64 arithmetic: they remove the potential's common level exactly. A
// grounded potential is large against its change across one element, and the fp32 g do not sum to
// zero to the last bit, so the direct sum would leak |v| |g| ε into the gradient even accumulated
// in fp64. After the differences every term is on the scale of the gradient itself, so the rest
// runs in fp32, which keeps the kernel off the 1:64 fp64 pipe.

namespace {

struct TetGeometry {
    cuda::std::array<int, 4> nodes;
    float g[3][3];  // g[i - 1] for corners 1..3; corner 0 is implied by the zero sum
};

__device__ __forceinline__ TetGeometry load_tet(Tet4View<const int> tn, TetGradView<const float> gv,
                                                int e) {
    TetGeometry t;
    t.nodes = load_tet_nodes(tn, e);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int d = 0; d < 3; ++d) t.g[i][d] = gv(e, i + 1, d);
    }
    return t;
}

// One placement's field on one element from its four nodal potentials; returns |E|.
__device__ __forceinline__ float tet_field(const TetGeometry& t, const double (&v)[4],
                                          const float (&dadt)[3], float (&e)[3]) {
    const float d1 = static_cast<float>(v[1] - v[0]);
    const float d2 = static_cast<float>(v[2] - v[0]);
    const float d3 = static_cast<float>(v[3] - v[0]);
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float grad = fmaf(d3, t.g[2][k], fmaf(d2, t.g[1][k], d1 * t.g[0][k]));
        e[k] = -grad - dadt[k];
        sq = fmaf(e[k], e[k], sq);
    }
    return sqrtf(sq);
}

// tet_nodes and g are read once for all K placements. v_block is row-major (n_nodes, K) float64,
// so a node's K potentials are one vector load. A null e_out or magn_out column is not written.
//
// dadt_nodes is the nodal dA/dt, averaged onto the element: (n_nodes, 3) that every placement
// shares when SHARED, averaged once, and otherwise interleaved (n_nodes, K, 3), averaged one
// placement at a time. Holding all K placements' corners at once costs more registers than the
// wider loads save.
template <int K, bool SHARED>
__global__ void reconstruct_block_kernel(const double* __restrict__ v_block,
                                         const int* __restrict__ tet_nodes,
                                         const float* __restrict__ g,
                                         const float* __restrict__ dadt_nodes, PtrPack e_out,
                                         PtrPack magn_out, int n_tet) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_tet) return;
    const TetGeometry t =
        load_tet(Tet4View<const int>(tet_nodes, n_tet), TetGradView<const float>(g, n_tet), e);
    const cuda::std::array<int, 4>& tn = t.nodes;
    const auto v = unsized<WidthView<const double, K>>(v_block);
    cuda::std::array<double, K> vn[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) load_row<K>(&v(tn[i], 0), vn[i]);
    const auto a = unsized<WidthView<const float, SHARED ? 3 : 3 * K>>(dadt_nodes);
    float da[3];
    if constexpr (SHARED) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            da[d] = corner_mean(a(tn[0], d), a(tn[1], d), a(tn[2], d), a(tn[3], d));
        }
    }
#pragma unroll
    for (int c = 0; c < K; ++c) {
        const double vc[4] = {vn[0][c], vn[1][c], vn[2][c], vn[3][c]};
        if constexpr (!SHARED) {
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                const int q = 3 * c + d;
                da[d] = corner_mean(a(tn[0], q), a(tn[1], q), a(tn[2], q), a(tn[3], q));
            }
        }
        float ec[3];
        const float m = tet_field(t, vc, da, ec);
        if (e_out[c] != nullptr) {
            const Vec3View<float> out(e_out[c], n_tet);
#pragma unroll
            for (int d = 0; d < 3; ++d) out(e, d) = ec[d];
        }
        if (magn_out[c] != nullptr) magn_out[c][e] = m;
    }
}

}  // namespace

void launch_reconstruct_nodal_block(const double* v_block, const int* tet_nodes, const float* g,
                                    const float* dadt_nodes, bool shared, float* const* e_out,
                                    float* const* magn_out, int n_tet, int k,
                                    cudaStream_t stream) {
    const PtrPack eo = ptr_pack(e_out, k);
    const PtrPack mo = ptr_pack(magn_out, k);
    dispatch<kStageWidths>(k, "reconstruct supports k in [1, 8]", [&]<int K>() {
        if (shared) {
            launch_threads(n_tet, reconstruct_block_kernel<K, true>, stream, v_block, tet_nodes,
                           g, dadt_nodes, eo, mo, n_tet);
        } else {
            launch_threads(n_tet, reconstruct_block_kernel<K, false>, stream, v_block, tet_nodes,
                           g, dadt_nodes, eo, mo, n_tet);
        }
    });
}
