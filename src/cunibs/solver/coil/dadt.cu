#include "coil/coil.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"

#include <cstdint>

// Evaluate dA/dt without storing the node-by-dipole weight matrix.
// Each thread accumulates:
//   w_j = |r - s_j|^-3 = (|r|^2 + |s_j|^2 - 2 r·s_j)^-3/2
//   W = Σ_j w_j m_j
//   P = Σ_j w_j (m_j × s_j)
//   dA/dt = didt · kMu0Over4Pi · (W × r - P)
// When every moment is a multiple m_j = μ_j u of one direction, as flat windings' are, W = u A and
// P = u × V with A = Σ_j w_j μ_j and V = Σ_j w_j μ_j s_j, so
//   dA/dt = didt · kMu0Over4Pi · u × (A r - V)
// takes four accumulations a pair instead of six. The pair loop is issue-bound at 13 instructions
// (four for |r - s|^2, the rsqrt, two multiplies for |r - s|^-3, six accumulations), all but the
// rsqrt on the FP32 pipe, so the two saved are worth a path of their own.

namespace {

// Local block size: this kernel is register-bound and wants a narrower block than the
// shared kBlock. Named apart from it so nothing here silently shadows the shared constant.
constexpr int kDadtBlock = 128;
// One dipole per thread of the block, so a tile loads in one pass.
constexpr int kDipTile = kDadtBlock;
// Nodes each thread carries, the register tiling that lets one dipole tile load amortise over
// them.
constexpr int kNodesPerThread = 8;

// Tolerance on |m_j x m_0| / (|m_j| |m_0|) below which a moment lies along the first.
constexpr double kPlanarTol = 1e-9;

// The dipoles of every column, (k, n_dip) of each, centred on the coil origin.
struct Placed {
    float4* s;      // s, |s|^2
    float4* m;      // m, (m x s).x
    float2* h;      // (m x s).yz
    float4* flat;   // mu, mu s, with the first moment for u
    int* general;   // nonzero when some moment does not lie along the first
};

// One thread per (column, dipole): the coil-frame dipoles turned by column c's rotation and
// narrowed to fp32 once. Staying centred on the coil origin is what keeps the expanded |r - s|^2
// accurate.
__global__ void place_dipoles_kernel(const double3* __restrict__ pos_m,
                                     const double3* __restrict__ mom,
                                     const double* __restrict__ tf, int n_dip, int k, Placed out) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<std::int64_t>(n_dip) * k) return;
    const int c = static_cast<int>(t / n_dip);
    const int j = static_cast<int>(t % n_dip);
    const auto turned = [&](double3 v) {
        const double* const r = tf + 16 * c;
        return make_double3(dot(make_double3(r[0], r[1], r[2]), v),
                            dot(make_double3(r[4], r[5], r[6]), v),
                            dot(make_double3(r[8], r[9], r[10]), v));
    };
    const double3 mj = mom[j], s = turned(pos_m[j]), m = turned(mj);
    const float3 sf = narrow(s), mf = narrow(m), h = narrow(cross(m, s));
    out.s[t] = make_float4(sf.x, sf.y, sf.z, dot(sf, sf));
    out.m[t] = make_float4(mf.x, mf.y, mf.z, h.x);
    out.h[t] = make_float2(h.y, h.z);

    const double3 first = mom[0], off = cross(mj, first);
    const double square = dot(first, first), mu = dot(mj, first) / square;
    const float3 flat = narrow(mu * s);
    out.flat[t] = make_float4(static_cast<float>(mu), flat.x, flat.y, flat.z);
    if (square == 0.0 || dot(off, off) > kPlanarTol * kPlanarTol * dot(mj, mj) * square) {
        atomicOr(out.general, 1);
    }
}

// One column's field at out[k n] for node n, with that column's transform and dipoles.
template <bool kFlat>
__device__ __forceinline__ void dadt_column(const double3* __restrict__ nodes_mm,
                                            const double* __restrict__ tf, const Placed& dip,
                                            float3* __restrict__ out, int k, int n_dip,
                                            int n_nodes, float scale) {
    // W and P, or for flat windings A and V.
    constexpr int kSums = kFlat ? 4 : 6;
    __shared__ float4 s_pos[kDipTile];
    __shared__ float4 s_mlo[kDipTile];
    __shared__ float2 s_mhi[kDipTile];
    const int threads = gridDim.x * blockDim.x;
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const double3 origin = make_double3(tf[3], tf[7], tf[11]);
    // -2 r of each node r, in metres about the origin, and |r|^2. Holding r as well would have the
    // compiler rebuild one from the other in the loop.
    float3 q[kNodesPerThread];
    float rr[kNodesPerThread], sum[kNodesPerThread][kSums];
#pragma unroll
    for (int i = 0; i < kNodesPerThread; ++i) {
        const int node = first + i * threads;
        q[i] = node < n_nodes ? -2e-3f * narrow(nodes_mm[node] - origin)
                              : make_float3(0.0f, 0.0f, 0.0f);
        rr[i] = 0.25f * dot(q[i], q[i]);
#pragma unroll
        for (int a = 0; a < kSums; ++a) sum[i][a] = 0.0f;
    }

    for (int base = 0; base < n_dip; base += kDipTile) {
        const int tile = min(kDipTile, n_dip - base);
        if (const int j = threadIdx.x; j < tile) {
            s_pos[j] = dip.s[base + j];
            s_mlo[j] = kFlat ? dip.flat[base + j] : dip.m[base + j];
            if constexpr (!kFlat) s_mhi[j] = dip.h[base + j];
        }
        __syncthreads();
#pragma unroll 4
        for (int j = 0; j < tile; ++j) {
            const float4 s = s_pos[j], ml = s_mlo[j];
            float2 mh;
            if constexpr (!kFlat) mh = s_mhi[j];
#pragma unroll
            for (int i = 0; i < kNodesPerThread; ++i) {
                // The coil-scalp gap keeps it positive.
                const float d2 =
                    fmaf(q[i].x, s.x, fmaf(q[i].y, s.y, fmaf(q[i].z, s.z, rr[i] + s.w)));
                const float inv = rsqrtf(d2), w = inv * inv * inv;
                sum[i][0] = fmaf(w, ml.x, sum[i][0]);
                sum[i][1] = fmaf(w, ml.y, sum[i][1]);
                sum[i][2] = fmaf(w, ml.z, sum[i][2]);
                sum[i][3] = fmaf(w, ml.w, sum[i][3]);
                if constexpr (!kFlat) {
                    sum[i][4] = fmaf(w, mh.x, sum[i][4]);
                    sum[i][5] = fmaf(w, mh.y, sum[i][5]);
                }
            }
        }
        __syncthreads();
    }

    const float4 m = dip.m[0];
    const float3 u = make_float3(m.x, m.y, m.z);
#pragma unroll
    for (int i = 0; i < kNodesPerThread; ++i) {
        const int node = first + i * threads;
        if (node >= n_nodes) continue;
        const float3 r = -0.5f * q[i];
        float3 a;
        if constexpr (kFlat) {
            const float3 v = make_float3(sum[i][1], sum[i][2], sum[i][3]);
            a = cross(u, sum[i][0] * r - v);
        } else {
            a = cross(make_float3(sum[i][0], sum[i][1], sum[i][2]), r) -
                make_float3(sum[i][3], sum[i][4], sum[i][5]);
        }
        out[static_cast<std::int64_t>(node) * k] = scale * a;
    }
}

// dA/dt at every node for k placements of one coil, blockIdx.y the placement. The branch is uniform
// and each side a whole column's loop, so neither path is scheduled around the other's registers.
__global__ void dadt_block_kernel(const double3* __restrict__ nodes_mm,
                                  const double* __restrict__ tf, Placed dip,
                                  float3* __restrict__ out, int k, int n_dip, int n_nodes,
                                  float scale) {
    const int c = blockIdx.y;
    const std::int64_t at = static_cast<std::int64_t>(c) * n_dip;
    const Placed col{dip.s + at, dip.m + at, dip.h + at, dip.flat + at, dip.general};
    if (*dip.general) {
        dadt_column<false>(nodes_mm, tf + 16 * c, col, out + c, k, n_dip, n_nodes, scale);
    } else {
        dadt_column<true>(nodes_mm, tf + 16 * c, col, out + c, k, n_dip, n_nodes, scale);
    }
}

}  // namespace

void launch_dadt_block(const double3* pos_m, const double3* mom, const double* transforms,
                       int n_dip, int k, const double3* nodes_mm, int n_nodes, float3* out,
                       float didt, cudaStream_t stream) {
    if (n_dip <= 0 || k <= 0 || n_nodes <= 0) return;
    const std::int64_t placed = static_cast<std::int64_t>(k) * n_dip;
    const auto s = scratch_alloc<float4>(placed, stream, "dadt", "positions");
    const auto m = scratch_alloc<float4>(placed, stream, "dadt", "moments");
    const auto h = scratch_alloc<float2>(placed, stream, "dadt", "moments");
    const auto flat = scratch_alloc<float4>(placed, stream, "dadt", "moments");
    const auto general = scratch_alloc<int>(1, stream, "dadt", "flag");
    zero_async(general.get(), 1, stream, "dadt", "flag");
    const Placed dip{s.get(), m.get(), h.get(), flat.get(), general.get()};
    launch_threads(placed, place_dipoles_kernel, stream, pos_m, mom, transforms, n_dip, k, dip);
    const dim3 grid(grid_for(grid_for(n_nodes, kNodesPerThread), kDadtBlock), k);
    dadt_block_kernel<<<grid, kDadtBlock, 0, stream>>>(nodes_mm, transforms, dip, out, k, n_dip,
                                                       n_nodes,
                                                       didt * static_cast<float>(kMu0Over4Pi));
}
