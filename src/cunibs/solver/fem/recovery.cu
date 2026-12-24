#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cuda/std/array>

#include <climits>
#include <cstdint>
#include <stdexcept>

// A slot is the unit a patch is fitted around: a node for the global mode, a (node, tissue) pair
// for the tissue-restricted ones. Either way the patch is a segment of a CSR, of corners c = 4e + i
// for SPR and of nodes for the harmonic mode, and a fit is linear in the values on it, so it is a
// set of weights built once per mesh. fem/recovery.py has the derivation.

namespace {

// Largest sum|w| a value's weights may have before the volume-weighted average replaces them. They
// sum to one, so this bounds how much the recovery amplifies its inputs; 8 leaves ample room for a
// legitimately anisotropic patch while catching the near-degenerate ones.
constexpr float kMaxLebesgue = 8.0f;

// The same for a gradient's, times the patch's reach: how far the recovered gradient can travel
// outside the range of the potential it is fitted to, relative to the patch's own scale. Both
// harmonic rungs sit an order of magnitude under this on real patches, so the bound catches only
// the tail, where an ill-conditioned patch turns the potential's rounding into field error.
constexpr float kMaxGradientAmplification = 50.0f;

// The fits work in millimetres, and a gradient is per metre.
constexpr float kPerMetre = 1e3f;

// The fits' basis: the harmonic polynomials of degree 3 and below about the slot's node, 1, 3, 5
// and 7 of each degree. A tissue's potential is harmonic, as the source is a divergence-free dipole
// potential from outside the head. A general quadratic has three independent second derivatives,
// and the half-ball a patch is at an interface cannot determine the one normal to its flat side;
// Laplace's equation ties it to the two that it can.
constexpr int kTerms = 16;
constexpr int kLinearTerms = 4;
constexpr int kHalf = kTerms / 2;
using Terms = cuda::std::array<float, kTerms>;

__device__ __forceinline__ Terms harmonics(float3 d) {
    const float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
    return {1.0f,
            d.x,
            d.y,
            d.z,
            xx - yy,
            yy - zz,
            d.x * d.y,
            d.x * d.z,
            d.y * d.z,
            d.z * (2.0f * zz - 3.0f * (xx + yy)),
            d.x * (4.0f * zz - (xx + yy)),
            d.y * (4.0f * zz - (xx + yy)),
            d.z * (xx - yy),
            d.x * d.y * d.z,
            d.x * (xx - 3.0f * yy),
            d.y * (3.0f * xx - yy)};
}

// The first solve, and one more for the moments it misses.
constexpr int kSolves = 2;

// The largest miss, beside the norms of its term and of the weights, that a fit may be left with.
// Rounding leaves some 1e-7, and 1e-4 or more where the matrix is singular to fp32.
constexpr float kMaxMiss = 1e-5f;

struct FitScratch {
    alignas(16) float terms[kWarp][kTerms], coef[3][kTerms], pivot[kTerms];
    float weights[kWarp][4], miss[kTerms][4];
};

// How far a patch reaches from its node, and the largest sum|w| of its weights, infinite for a
// patch that determines none.
struct Fit {
    float reach, gain;
};

// One warp fits one patch: the weights w, D to an entry, that take values at offset(p) from the
// slot's node, for p in [begin, end), to their least-squares fit's value (D = 1) or gradient (D =
// 3) at the node, times `unit`. With Q the first `terms` of the basis at the patch, W = Q (Q^T
// Q)^-1 E for E the columns of the identity those are the coefficients of.
//
// It runs in fp32 from the offsets on. The normal matrix squares the patch's condition number, so
// the first weights can be off by some 1e-3. Their moments Q^T W then miss E by as much, and adding
// the weights that make up the miss leaves fp32's own error.
//
// A lane holds half a row of the matrix, so all of it is in registers: lanes l and l + kTerms have
// the halves of row l.
template <int D, typename Offset>
__device__ __forceinline__ Fit fit_weights(FitScratch& sh, int lane, const Offset& offset,
                                           int begin, int end, int terms, float unit,
                                           float* __restrict__ w) {
    // One more than D, so that a row of them moves in one access.
    using Columns = cuda::std::array<float, D + 1>;
    constexpr int kFirst = D == 1 ? 0 : 1;
    const int row = lane % kTerms, half = lane / kTerms;
    const auto basis = [&](float3 d) {
        Terms q = harmonics(d);
#pragma unroll
        for (int t = 0; t < kTerms; ++t) {
            if (t >= terms) q[t] = 0.0f;
        }
        return q;
    };
    const auto both_halves = [&](Columns& v) {
#pragma unroll
        for (int c = 0; c < D; ++c) v[c] += __shfl_xor_sync(kFullWarp, v[c], kTerms);
    };

    cuda::std::array<float, kHalf> a{};
    float square = 0.0f;
    for (int base = begin; base < end; base += kWarp) {
        const int m = min(end - base, kWarp);
        if (lane < m) store_row<kTerms>(sh.terms[0], lane, basis(offset(base + lane)));
        __syncwarp();
        for (int p = 0; p < m; ++p) {
            const float mine = sh.terms[p][row];
            const auto q = load_row<kHalf>(sh.terms[p], half);
            square = fmaf(mine, mine, square);
#pragma unroll
            for (int c = 0; c < kHalf; ++c) a[c] = fmaf(mine, q[c], a[c]);
        }
        __syncwarp();
    }
    // The inverse, in place, by Gauss-Jordan steps. The tests at the end reject what a singular
    // matrix leaves, NaNs included.
#pragma unroll
    for (int j = 0; j < kTerms; ++j) {
        if (j >= terms) break;
        const float f = __shfl_sync(kFullWarp, a[j % kHalf], row + j / kHalf * kTerms);
        if (half == j / kHalf) a[j % kHalf] = row == j ? 1.0f : 0.0f;
        if (row == j) {
            const float inv = 1.0f / f;
#pragma unroll
            for (int c = 0; c < kHalf; ++c) a[c] *= inv;
            store_row<kHalf>(sh.pivot, half, a);
        }
        __syncwarp();
        if (row != j) {
            const auto p = load_row<kHalf>(sh.pivot, half);
#pragma unroll
            for (int c = 0; c < kHalf; ++c) a[c] = fmaf(-f, p[c], a[c]);
        }
        __syncwarp();
    }

    const auto add = [](float f, const float (&row)[4], Columns& sum) {
        const Columns v = load_row<D + 1>(row, 0);
#pragma unroll
        for (int c = 0; c < D; ++c) sum[c] = fmaf(f, v[c], sum[c]);
    };
    Columns target{}, total;
#pragma unroll
    for (int c = 0; c < D; ++c) target[c] = row == kFirst + c ? unit : 0.0f;
    Columns miss = target;
    float reach;
    for (int solve = 0; solve < kSolves; ++solve) {
        if (half == 0) store_row<D + 1>(sh.miss[row], 0, miss);
        __syncwarp();
        Columns mine{};
#pragma unroll
        for (int c = 0; c < kHalf; ++c) add(a[c], sh.miss[half * kHalf + c], mine);
        both_halves(mine);
        if (half == 0) {
#pragma unroll
            for (int c = 0; c < D; ++c) sh.coef[c][row] = mine[c];
        }
        __syncwarp();

        Columns moment{};
        total = {};
        reach = 0.0f;
        for (int base = begin; base < end; base += kWarp) {
            const int m = min(end - base, kWarp);
            if (lane < m) {
                const float3 d = offset(base + lane);
                const Terms q = basis(d);
                float* const wp = w + D * static_cast<std::int64_t>(base + lane);
                Columns v{};
#pragma unroll
                for (int c = 0; c < D; ++c) {
                    const Terms z = load_row<kTerms>(sh.coef[0], c);
#pragma unroll
                    for (int t = 0; t < kTerms; ++t) v[c] = fmaf(z[t], q[t], v[c]);
                    if (solve > 0) v[c] += wp[c];
                    wp[c] = v[c];
                    total[c] += fabsf(v[c]);
                }
                reach = fmaxf(reach, fmaxf(fabsf(d.x), fmaxf(fabsf(d.y), fabsf(d.z))));
                store_row<kTerms>(sh.terms[0], lane, q);
                store_row<D + 1>(sh.weights[lane], 0, v);
            }
            __syncwarp();
            for (int p = half; p < m; p += 2) add(sh.terms[p][row], sh.weights[p], moment);
            __syncwarp();
        }
        both_halves(moment);
#pragma unroll
        for (int c = 0; c < D; ++c) miss[c] = target[c] - moment[c];
    }
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        reach = fmaxf(reach, __shfl_xor_sync(kFullWarp, reach, o));
#pragma unroll
        for (int c = 0; c < D; ++c) total[c] += __shfl_xor_sync(kFullWarp, total[c], o);
    }
    bool met = true;
    float gain = 0.0f;
#pragma unroll
    for (int c = 0; c < D; ++c) {
        met = met && fabsf(miss[c]) <= kMaxMiss * sqrtf(square) * total[c];
        gain = fmaxf(gain, total[c]);
    }
    return {reach, __all_sync(kFullWarp, met) ? gain : INFINITY};
}

// One block per slot: the weights that recover E at its node from a linear fit over the barycentres
// of the patch's elements. A slot whose status is 1 takes their volume-weighted average instead,
// and so does one whose patch determines no fit, which sets its status to 1.
__global__ void __launch_bounds__(kWarp)
    spr_weights_kernel(const double3* __restrict__ barycenters_mm,
                       const double3* __restrict__ nodes_mm, const float* __restrict__ vols,
                       const int* __restrict__ ptr, const int* __restrict__ idx,
                       const int* __restrict__ slot_node, float* __restrict__ w,
                       std::int8_t* __restrict__ status) {
    __shared__ FitScratch scratch;
    const int s = blockIdx.x, lane = threadIdx.x;
    const int begin = ptr[s], end = ptr[s + 1];
    if (status[s] == 0) {
        const double3 at = nodes_mm[slot_node[s]];
        const auto offset = [&](int p) { return narrow(barycenters_mm[idx[p] >> 2] - at); };
        const Fit fit = fit_weights<1>(scratch, lane, offset, begin, end, kLinearTerms, 1.0f, w);
        if (fit.gain <= kMaxLebesgue) return;
        if (lane == 0) status[s] = 1;
    }
    float total = 0.0f;
    for (int p = begin; p < end; ++p) total += vols[idx[p] >> 2];
    for (int p = begin + lane; p < end; p += kWarp) w[p] = vols[idx[p] >> 2] / total;
}

// The rungs a slot of the harmonic mode tries in turn: the cubic, the quadratic and the linear fit,
// each a prefix of the basis, and the patch each needs. The cubic's has a margin, since a fit
// through as many nodes as it has terms interpolates rather than averages. The quadratic's comes
// from the patches themselves, which grow below kMinPatchNodes.
struct Rung {
    int terms, nodes;
};
constexpr int kRungs = 3;
__constant__ const Rung kLadder[kRungs] = {{kTerms, 20}, {9, 9}, {kLinearTerms, 4}};

// One block per slot: the weights that take the potential on its patch to its gradient at the
// slot's node. status is the rung that gave them, or kRungs where no gradient is determined, on a
// patch whose nodes are all in a plane, say. Zero weights leave E = -dA/dt there.
__global__ void __launch_bounds__(kWarp)
    hpr_weights_kernel(const double3* __restrict__ nodes_mm, const int* __restrict__ pptr,
                       const int* __restrict__ pidx, const int* __restrict__ slot_node,
                       float* __restrict__ w, std::int8_t* __restrict__ status,
                       const int* __restrict__ active) {
    __shared__ FitScratch scratch;
    const int s = active[blockIdx.x], lane = threadIdx.x;
    const int begin = pptr[s], end = pptr[s + 1];
    const double3 at = nodes_mm[slot_node[s]];
    const auto offset = [&](int p) { return narrow(nodes_mm[pidx[p]] - at); };
    int rung = 0;
    for (; rung < kRungs; ++rung) {
        if (end - begin < kLadder[rung].nodes) continue;
        const Fit fit = fit_weights<3>(scratch, lane, offset, begin, end, kLadder[rung].terms,
                                       kPerMetre, w);
        if (fit.reach * fit.gain <= kPerMetre * kMaxGradientAmplification) break;
    }
    if (rung == kRungs) {
        for (int p = begin + lane; p < end; p += kWarp) {
            store_row<3>(w, p, cuda::std::array<float, 3>{});
        }
    }
    if (lane == 0) status[s] = static_cast<std::int8_t>(rung);
}

// v as pairs of floats hi + lo, so that the gather below has no fp64 in it: at k = 8 over a whole
// head the 1:64 pipe of a consumer card would bound it.
__global__ void split_potential_kernel(const double* __restrict__ v, float2* __restrict__ pairs,
                                       std::int64_t total) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float hi = static_cast<float>(v[i]);
    pairs[i] = make_float2(hi, static_cast<float>(v[i] - static_cast<double>(hi)));
}

// Lanes that share a slot's patch in the two gathers below. They take its entries in turn, so a
// warp's loads of the weights and indices are a few contiguous runs. A thread walking a whole patch
// alone would touch a line of its own on every load, and the kernel would move several times the
// bytes it reads.
constexpr int kPatchLanes = 8;

// E at each slot of K placements from the potential on its patch,
//   E[s] = -sum_m W[s, m] (v[m] - v[n]) - dA/dt(x_n),    n the slot's node.
// The nodal dA/dt is exact, so the gradient is the only part of E that is approximated.
//
// The weights reproduce constants, so the difference against the slot's own node changes nothing in
// exact arithmetic. It removes the potential's common level, which the weights' rounding would
// otherwise leak into the gradient. hi_m - hi_n is exact whenever the two are within a factor of
// two (Sterbenz), and otherwise as large as the values, so either way it has a float's precision.
template <int K>
__global__ void hpr_grad_kernel(const float* __restrict__ v, const float3* __restrict__ w,
                                const int* __restrict__ pptr, const int* __restrict__ pidx,
                                const int* __restrict__ slot_node,
                                const float3* __restrict__ dadt, int n_dadt, Pack<float3> e_slots,
                                const int* __restrict__ active, int n) {
    const std::int64_t gt = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = static_cast<int>(gt / kPatchLanes), lane = static_cast<int>(gt % kPatchLanes);
    const bool live = t < n;
    const int s = !live ? 0 : active ? active[t] : t;
    const int node = live ? slot_node[s] : 0;
    cuda::std::array<float, 3 * K> grad{};
    if (live) {
        const auto v0 = load_row<2 * K>(v, node);
        const int end = pptr[s + 1];
        for (int p = pptr[s] + lane; p < end; p += kPatchLanes) {
            const float3 wp = w[p];
            const auto vm = load_row<2 * K>(v, pidx[p]);
#pragma unroll
            for (int c = 0; c < K; ++c) {
                const float d = (vm[2 * c] - v0[2 * c]) + (vm[2 * c + 1] - v0[2 * c + 1]);
                grad[3 * c + 0] = fmaf(wp.x, d, grad[3 * c + 0]);
                grad[3 * c + 1] = fmaf(wp.y, d, grad[3 * c + 1]);
                grad[3 * c + 2] = fmaf(wp.z, d, grad[3 * c + 2]);
            }
        }
    }
    warp_reduce_sum<kPatchLanes>(grad);
    if (!live || lane != 0) return;
#pragma unroll
    for (int c = 0; c < K; ++c) {
        const float3 a = dadt[static_cast<std::int64_t>(node) * n_dadt + min(c, n_dadt - 1)];
        e_slots[c][s] = -1.0f * (make_float3(grad[3 * c], grad[3 * c + 1], grad[3 * c + 2]) + a);
    }
}

// E at each slot of K placements from the field of its patch's elements, sum_c w[c] E[c >> 2].
template <int K>
__global__ void recover_nodes_kernel(Pack<const float3> e_in, const float* __restrict__ w,
                                     const int* __restrict__ ptr, const int* __restrict__ idx,
                                     Pack<float3> e_slots, int n_slots) {
    const std::int64_t gt = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int s = static_cast<int>(gt / kPatchLanes), lane = static_cast<int>(gt % kPatchLanes);
    cuda::std::array<float, 3 * K> sum{};
    if (s < n_slots) {
        const int end = ptr[s + 1];
        for (int p = ptr[s] + lane; p < end; p += kPatchLanes) {
            const float wp = w[p];
            const int e = idx[p] >> 2;
#pragma unroll
            for (int c = 0; c < K; ++c) {
                const float3 field = e_in[c][e];
                sum[3 * c + 0] = fmaf(wp, field.x, sum[3 * c + 0]);
                sum[3 * c + 1] = fmaf(wp, field.y, sum[3 * c + 1]);
                sum[3 * c + 2] = fmaf(wp, field.z, sum[3 * c + 2]);
            }
        }
    }
    warp_reduce_sum<kPatchLanes>(sum);
    if (s >= n_slots || lane != 0) return;
#pragma unroll
    for (int c = 0; c < K; ++c) {
        e_slots[c][s] = make_float3(sum[3 * c], sum[3 * c + 1], sum[3 * c + 2]);
    }
}

// The recovered field at each tetrahedron's barycentre, which for P1 is the mean of its corners'
// slots, and its magnitude.
template <int K>
__global__ void recover_elements_kernel(Pack<const float3> e_slots,
                                        const int4* __restrict__ slots, Pack<float3> e_out,
                                        Pack<float> magn_out, const int* __restrict__ active,
                                        int n) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int e = active ? active[t] : t;
    const int4 s = slots[e];
#pragma unroll
    for (int c = 0; c < K; ++c) {
        const float3* const at = e_slots[c];
        const float3 field = 0.25f * (at[s.x] + at[s.y] + at[s.z] + at[s.w]);
        if (e_out[c] != nullptr) e_out[c][e] = field;
        if (magn_out[c] != nullptr) magn_out[c][e] = sqrtf(dot(field, field));
    }
}

}  // namespace

void launch_spr_weights(const double3* barycenters_mm, const double3* nodes_mm, const float* vols,
                        const int* ptr, const int* idx, const int* slot_node, float* w,
                        std::int8_t* status, int n_slots, cudaStream_t stream) {
    launch_threads<kWarp>(std::int64_t{n_slots} * kWarp, spr_weights_kernel, stream,
                          barycenters_mm, nodes_mm, vols, ptr, idx, slot_node, w, status);
}

void launch_hpr_weights(const double3* nodes_mm, const int* pptr, const int* pidx,
                        const int* slot_node, float* w, std::int8_t* status, const int* active,
                        int n, cudaStream_t stream) {
    launch_threads<kWarp>(std::int64_t{n} * kWarp, hpr_weights_kernel, stream, nodes_mm, pptr,
                          pidx, slot_node, w, status, active);
}

void launch_hpr_grad(const double* v, const float3* w, const int* pptr, const int* pidx,
                     const int* slot_node, const float3* dadt, int n_dadt,
                     const Pack<float3>& e_slots, const int* active, int n, int k, int n_nodes,
                     float* work, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(n_nodes) * k;
    launch_threads(total, split_potential_kernel, stream, v, reinterpret_cast<float2*>(work),
                   total);
    dispatch<kStageWidths>(k, "hpr_grad: unsupported block width", [&]<int K>() {
        launch_threads(std::int64_t{n} * kPatchLanes, hpr_grad_kernel<K>, stream, work, w, pptr,
                       pidx, slot_node, dadt, n_dadt, e_slots, active, n);
    });
}

void launch_recover_nodes(const Pack<const float3>& e_in, const float* w, const int* ptr,
                          const int* idx, const Pack<float3>& e_slots, int n_slots, int k,
                          cudaStream_t stream) {
    dispatch<kStageWidths>(k, "recover_nodes: unsupported block width", [&]<int K>() {
        launch_threads(std::int64_t{n_slots} * kPatchLanes, recover_nodes_kernel<K>, stream, e_in,
                       w, ptr, idx, e_slots, n_slots);
    });
}

void launch_recover_elements(const Pack<const float3>& e_slots, const int4* slots,
                             const Pack<float3>& e_out, const Pack<float>& magn_out,
                             const int* active, int n, int k, cudaStream_t stream) {
    dispatch<kStageWidths>(k, "recover_elements: unsupported block width", [&]<int K>() {
        launch_threads(n, recover_elements_kernel<K>, stream, e_slots, slots, e_out, magn_out,
                       active, n);
    });
}
