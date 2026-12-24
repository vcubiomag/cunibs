#pragma once
#include "core/common.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/type_traits>
#include <cuda_fp16.h>

// __device__ helpers shared across kernels. .cu only.

// The K-wide accumulators these helpers move are cuda::std::array. Index them only with
// compile-time constants from unrolled loops; a runtime index spills one to local memory.

// x y + z rounded once, in any precision. The build turns contraction off, so a fused product is
// always written out.
__device__ __forceinline__ float mul_add(float x, float y, float z) { return fmaf(x, y, z); }
__device__ __forceinline__ double mul_add(double x, double y, double z) { return fma(x, y, z); }
__device__ __forceinline__ __half2 mul_add(__half2 x, __half2 y, __half2 z) {
    return __hfma2(x, y, z);
}

template <typename V>
concept Vector3 = cuda::std::is_same_v<V, float3> || cuda::std::is_same_v<V, double3>;

template <Vector3 V>
__device__ __forceinline__ V operator+(V a, V b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <Vector3 V>
__device__ __forceinline__ V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <Vector3 V>
__device__ __forceinline__ V operator*(decltype(V::x) s, V a) {
    return {s * a.x, s * a.y, s * a.z};
}
// s a + b
template <Vector3 V>
__device__ __forceinline__ V mul_add(decltype(V::x) s, V a, V b) {
    return {mul_add(s, a.x, b.x), mul_add(s, a.y, b.y), mul_add(s, a.z, b.z)};
}
template <Vector3 V>
__device__ __forceinline__ auto dot(V a, V b) {
    return mul_add(a.z, b.z, mul_add(a.y, b.y, a.x * b.x));
}
// Both products of a component round on their own, so that a x a is exactly zero.
template <Vector3 V>
__device__ __forceinline__ V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float3 narrow(double3 a) {
    return make_float3(static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z));
}

// The point q of triangle (a, b, c) closest to p, trying corner A, corner B, edge AB, corner C,
// edge AC, edge BC and then the interior (Ericson 5.1.5); returns their squared distance.
__device__ __forceinline__ float closest_point(float3 p, float3 a, float3 b, float3 c, float3& q) {
    const float3 ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp),
                d5 = dot(ab, cp), d6 = dot(ac, cp);
    // Both products of each difference round on their own: fusing one would round only the other.
    const float vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    if (d1 <= 0.0f && d2 <= 0.0f) {
        q = a;
    } else if (d3 >= 0.0f && d4 <= d3) {
        q = b;
    } else if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        q = mul_add(d1 / (d1 - d3), ab, a);
    } else if (d6 >= 0.0f && d5 <= d6) {
        q = c;
    } else if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        q = mul_add(d2 / (d2 - d6), ac, a);
    } else if (va <= 0.0f && d4 >= d3 && d5 >= d6) {
        q = mul_add((d4 - d3) / ((d4 - d3) + (d5 - d6)), c - b, b);
    } else {
        const float inv = 1.0f / (va + vb + vc);
        q = mul_add(vb * inv, ab, mul_add(vc * inv, ac, a));
    }
    return dot(p - q, p - q);
}

// An affine map by its rows: the point p goes to row . (p, 1) and the direction v to row . (v, 0).
struct Affine {
    float4 row[3];

    __device__ float3 operator()(float3 p) const {
        const auto along = [&](float4 r) {
            return fmaf(p.x, r.x, fmaf(p.y, r.y, fmaf(p.z, r.z, r.w)));
        };
        return make_float3(along(row[0]), along(row[1]), along(row[2]));
    }
    __device__ float3 turn(float3 v) const {
        const auto along = [&](float4 r) { return dot(v, make_float3(r.x, r.y, r.z)); };
        return make_float3(along(row[0]), along(row[1]), along(row[2]));
    }
};

// Fixed-order shuffle reduction of K per-lane accumulators into the first STOP lanes of each
// WIDTH-wide group, each of which gets the sum over the lanes a multiple of STOP away.
//
// The mask is the full warp, not the group: threads whose row is past the end of the matrix still
// have to reach the shuffle, carrying zero accumulators.
template <int WIDTH, int STOP = 1, typename T, cuda::std::size_t K>
__device__ __forceinline__ void warp_reduce_sum(cuda::std::array<T, K>& sum) {
    static_assert(WIDTH > 0 && WIDTH <= kWarp && kWarp % WIDTH == 0,
                  "a shuffle group must be a power-of-two fraction of the warp");
#pragma unroll
    for (int off = WIDTH / 2; off >= STOP; off >>= 1) {
#pragma unroll
        for (cuda::std::size_t c = 0; c < K; ++c) {
            sum[c] += __shfl_down_sync(kFullWarp, sum[c], off, WIDTH);
        }
    }
}

struct SumEach {
    template <typename T, cuda::std::size_t N>
    __device__ __forceinline__ cuda::std::array<T, N> operator()(
        cuda::std::array<T, N> a, const cuda::std::array<T, N>& b) const {
#pragma unroll
        for (cuda::std::size_t i = 0; i < N; ++i) a[i] += b[i];
        return a;
    }
};

// The fold of a value per thread of a block of Threads, left in thread 0. CUB combines the threads
// in one order, so a floating-point sum has one value. A kernel that folds one type under one
// operator twice synchronises in between, since both use the same storage.
template <int Threads = kBlock, typename T, typename Op>
__device__ __forceinline__ T block_fold(const T& v, Op op) {
    using Reduce = cub::BlockReduce<T, Threads>;
    __shared__ typename Reduce::TempStorage temp;
    return Reduce(temp).Reduce(v, op);
}

// Row `row` of a row-major (n, K) operand, moved in the widest pieces that divide it. The compiler
// does not join the loads of a row's values, and one request a value would bound a wide block by
// the L1's request rate. Every operand starts at an allocation, so a row is aligned to its pieces.
template <std::size_t BYTES>
using Piece = cuda::std::conditional_t<
    BYTES % 16 == 0, uint4,
    cuda::std::conditional_t<BYTES % 8 == 0, uint2,
                             cuda::std::conditional_t<BYTES % 4 == 0, unsigned, unsigned short>>>;
template <typename T, int K>
using RowPieces =
    cuda::std::array<Piece<K * sizeof(T)>, K * sizeof(T) / sizeof(Piece<K * sizeof(T)>)>;

template <int K, typename T>
__device__ __forceinline__ cuda::std::array<T, K> load_row(const T* p, std::int64_t row) {
    return cuda::std::bit_cast<cuda::std::array<T, K>>(
        *reinterpret_cast<const RowPieces<T, K>*>(p + row * K));
}

template <int K, typename T>
__device__ __forceinline__ void store_row(T* p, std::int64_t row,
                                          const cuda::std::array<T, K>& v) {
    *reinterpret_cast<RowPieces<T, K>*>(p + row * K) = cuda::std::bit_cast<RowPieces<T, K>>(v);
}

// The gradients of K potentials v (n_nodes, K) on the tetrahedron with nodes t, whose basis
// functions have the gradients g. Those sum to zero, so grad v = sum_{i = 1..3} (v_i - v_0) g_i.
// The differences are in fp64 because a potential is large beside its change across an element.
// They cost nothing: memory bounds the kernels that take them, not arithmetic.
template <int K>
__device__ __forceinline__ cuda::std::array<float3, K> element_gradient(const double* v, int4 t,
                                                                        const float3* g) {
    const auto v0 = load_row<K>(v, t.x), v1 = load_row<K>(v, t.y), v2 = load_row<K>(v, t.z),
               v3 = load_row<K>(v, t.w);
    const float3 g1 = g[1], g2 = g[2], g3 = g[3];
    cuda::std::array<float3, K> grad;
#pragma unroll
    for (int c = 0; c < K; ++c) {
        grad[c] = mul_add(static_cast<float>(v3[c] - v0[c]), g3,
                          mul_add(static_cast<float>(v2[c] - v0[c]), g2,
                                  static_cast<float>(v1[c] - v0[c]) * g1));
    }
    return grad;
}
