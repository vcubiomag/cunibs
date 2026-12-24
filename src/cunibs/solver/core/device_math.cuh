#pragma once
#include "core/common.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

// __device__ helpers shared across kernels. .cu only.

// The K-wide accumulators these helpers move are cuda::std::array. Index them only with
// compile-time constants from unrolled loops; a runtime index spills one to local memory.

// Views over the flat arrays this directory passes between kernels. Trailing extents are static
// because they are properties of the mesh rather than of the problem size: a tetrahedron has four
// corners and a field vector three components.
//
// Index is int by default. Spell it std::int64_t wherever the row count times the trailing
// extents can outgrow an int, which on a head mesh happens well before the counts themselves do.
template <typename T, typename Index = int>
using Vec3View = cuda::std::mdspan<T, cuda::std::extents<Index, cuda::std::dynamic_extent, 3>>;
template <typename T, typename Index = int>
using Tet4View = cuda::std::mdspan<T, cuda::std::extents<Index, cuda::std::dynamic_extent, 4>>;
// (n_tri, 3, 3): the three corner coordinates of each triangle of a surface.
template <typename T, typename Index = int>
using TriVertView =
    cuda::std::mdspan<T, cuda::std::extents<Index, cuda::std::dynamic_extent, 3, 3>>;
// (n_tet, 4, 3): the P1 basis gradient of corner i of tetrahedron e. Also addressable per
// corner c = 4e + i through a Vec3View, which is how the corner-centric kernels read it.
template <typename T, typename Index = int>
using TetGradView =
    cuda::std::mdspan<T, cuda::std::extents<Index, cuda::std::dynamic_extent, 4, 3>>;
// Dense row-major with both extents known only at run time.
template <typename T>
using Mat2View = cuda::std::mdspan<T, cuda::std::dextents<std::int64_t, 2>>;
// (n, K) row-major with K a compiled width. The CG and V-cycle operands are these.
template <typename T, int K>
using WidthView =
    cuda::std::mdspan<T, cuda::std::extents<std::int64_t, cuda::std::dynamic_extent, K>>;

// A view for a kernel that was never handed its row count: it reaches rows through an incidence
// list that only names valid ones. The leading extent is the largest the index type can describe
// beside the trailing extents, so every row such a list can name is in range.
template <typename View>
__host__ __device__ constexpr View unsized(typename View::data_handle_type p) {
    using Index = typename View::index_type;
    using Extents = typename View::extents_type;
    Index inner = 1;
    for (cuda::std::size_t r = 1; r < Extents::rank(); ++r) inner *= Extents::static_extent(r);
    return View(p, cuda::std::numeric_limits<Index>::max() / inner);
}

// The four node ids of tetrahedron e as one 16-byte load. tet_nodes is always a contiguous
// (n_tet, 4) allocation of its own, so every row starts 16-byte aligned.
template <typename Index>
__device__ __forceinline__ cuda::std::array<int, 4> load_tet_nodes(
    Tet4View<const int, Index> tn, cuda::std::type_identity_t<Index> e) {
    const int4 t = *reinterpret_cast<const int4*>(&tn(e, 0));
    return {t.x, t.y, t.z, t.w};
}

// A tetrahedron's average of a nodal value, in the one order every element average uses.
__device__ __forceinline__ float corner_mean(float a, float b, float c, float d) {
    return 0.25f * (a + b + c + d);
}

// Three components passed around by value; the geometry kernels build and fold these, the helpers
// below take plain pointers.
using Vec3 = cuda::std::array<double, 3>;

// x y + z rounded once, in either precision. The build turns contraction off, so a fused product
// is always written out.
__device__ __forceinline__ float mul_add(float x, float y, float z) { return fmaf(x, y, z); }
__device__ __forceinline__ double mul_add(double x, double y, double z) { return fma(x, y, z); }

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

template <typename T>
__device__ __forceinline__ T dot3(const T* u, const T* v) {
    return mul_add(u[2], v[2], mul_add(u[1], v[1], u[0] * v[0]));
}

// out = u x v. `out` must not alias either input: every component is written before the last is
// read, which is why the callers that overwrite an operand stage the result first.
//
// Both products of a component round on their own. Fusing one into the subtraction would round
// only the other, and then u x u would not be exactly zero nor u x v exactly -(v x u).
__device__ __forceinline__ void cross3(const double* u, const double* v, double* out) {
    out[0] = u[1] * v[2] - u[2] * v[1];
    out[1] = u[2] * v[0] - u[0] * v[2];
    out[2] = u[0] * v[1] - u[1] * v[0];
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

// Squared distance from p to the triangle (a, b, c) and the closest point q on it (Ericson 5.1.5),
// trying vertex A, vertex B, edge AB, vertex C, edge AC, edge BC and then the interior.
template <typename T>
__device__ __forceinline__ T closest_on_tri(const T* p, const T* a, const T* b, const T* c,
                                            T* q) {
    T ab[3], ac[3], ap[3], bp[3], cp[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        ab[i] = b[i] - a[i];
        ac[i] = c[i] - a[i];
        ap[i] = p[i] - a[i];
        bp[i] = p[i] - b[i];
        cp[i] = p[i] - c[i];
    }
    const T d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    const T d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    const T d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    // Both products of each difference round on their own: fusing one would round only the other.
    const T vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    const auto vertex = [&](const T* o) {
#pragma unroll
        for (int i = 0; i < 3; ++i) q[i] = o[i];
    };
    const auto edge = [&](const T* o, const T* e, T w) {
#pragma unroll
        for (int i = 0; i < 3; ++i) q[i] = mul_add(w, e[i], o[i]);
    };
    if (d1 <= T(0) && d2 <= T(0)) {
        vertex(a);
    } else if (d3 >= T(0) && d4 <= d3) {
        vertex(b);
    } else if (vc <= T(0) && d1 >= T(0) && d3 <= T(0)) {
        edge(a, ab, d1 / (d1 - d3));
    } else if (d6 >= T(0) && d5 <= d6) {
        vertex(c);
    } else if (vb <= T(0) && d2 >= T(0) && d6 <= T(0)) {
        edge(a, ac, d2 / (d2 - d6));
    } else if (va <= T(0) && (d4 - d3) >= T(0) && (d5 - d6) >= T(0)) {
        const T bc[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
        edge(b, bc, (d4 - d3) / ((d4 - d3) + (d5 - d6)));
    } else {
        const T denom = T(1) / (va + vb + vc);
        const T v = vb * denom, w = vc * denom;
#pragma unroll
        for (int i = 0; i < 3; ++i) q[i] = mul_add(ac[i], w, mul_add(ab[i], v, a[i]));
    }
    const T d[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
    return dot3(d, d);
}

// Per-placement pointers for the block stages, passed by value as a kernel argument.
using ConstPtrPack = cuda::std::array<const float*, kMaxStageBlock>;
using PtrPack = cuda::std::array<float*, kMaxStageBlock>;

// Host side of the same: a launcher fills the first k slots from its caller's array and leaves the
// rest null, since a kernel only ever reads the columns it was given a k for.
template <typename T>
cuda::std::array<T*, kMaxStageBlock> ptr_pack(T* const* src, int k) {
    if (k < 0 || k > kMaxStageBlock) {
        throw std::invalid_argument("a block stage takes at most kMaxStageBlock arrays");
    }
    cuda::std::array<T*, kMaxStageBlock> out{};
    for (int c = 0; c < k; ++c) out[c] = src[c];
    return out;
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
template <typename T, int K>
using RowPieces = cuda::std::conditional_t<
    K * sizeof(T) % 16 == 0, cuda::std::array<uint4, K * sizeof(T) / 16>,
    cuda::std::conditional_t<K * sizeof(T) % 8 == 0, cuda::std::array<uint2, K * sizeof(T) / 8>,
                             cuda::std::array<unsigned, K * sizeof(T) / 4>>>;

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

// Move the K contiguous values of one row of a (n, K) row-major operand as vector accesses.
//
// This is what keeps a wide block off the L1 request limit: scalar accesses ask for K separate
// slices per thread, so a warp generates up to 32 distinct wavefronts for data occupying a
// handful of sectors and the kernel stalls on request throughput long before DRAM. K is a power
// of two and every operand starts at an allocation boundary, so a row's base is aligned to the
// width being moved. The values and their order are unaffected.
//
// store_row deliberately takes a plain pointer: the V-cycle's smoother writes a buffer it also
// reads at the row being written, and __restrict__ there would be a promise that call pattern
// breaks.

template <int K, typename T>
__device__ __forceinline__ void load_row(const T* __restrict__ p, cuda::std::array<T, K>& v) {
    constexpr bool kFp32 = cuda::std::is_same_v<T, float>;
    if constexpr (kFp32 && K % 4 == 0) {
#pragma unroll
        for (int b = 0; b < K / 4; ++b) {
            const float4 t = *reinterpret_cast<const float4*>(p + b * 4);
            v[b * 4 + 0] = t.x;
            v[b * 4 + 1] = t.y;
            v[b * 4 + 2] = t.z;
            v[b * 4 + 3] = t.w;
        }
    } else if constexpr (K % 2 == 0) {
        using Pair = cuda::std::conditional_t<kFp32, float2, double2>;
#pragma unroll
        for (int b = 0; b < K / 2; ++b) {
            const Pair t = *reinterpret_cast<const Pair*>(p + b * 2);
            v[b * 2 + 0] = t.x;
            v[b * 2 + 1] = t.y;
        }
    } else {
#pragma unroll
        for (int c = 0; c < K; ++c) v[c] = __ldg(p + c);
    }
}

template <int K, typename T>
__device__ __forceinline__ void store_row(T* p, const cuda::std::array<T, K>& v) {
    constexpr bool kFp32 = cuda::std::is_same_v<T, float>;
    if constexpr (kFp32 && K % 4 == 0) {
#pragma unroll
        for (int b = 0; b < K / 4; ++b) {
            *reinterpret_cast<float4*>(p + b * 4) =
                make_float4(v[b * 4 + 0], v[b * 4 + 1], v[b * 4 + 2], v[b * 4 + 3]);
        }
    } else if constexpr (K % 2 == 0) {
        using Pair = cuda::std::conditional_t<kFp32, float2, double2>;
#pragma unroll
        for (int b = 0; b < K / 2; ++b) {
            *reinterpret_cast<Pair*>(p + b * 2) = Pair{v[b * 2 + 0], v[b * 2 + 1]};
        }
    } else {
#pragma unroll
        for (int c = 0; c < K; ++c) p[c] = v[c];
    }
}

// A fixed-order tree over one value per thread, returned to every thread of the block. Every
// thread must reach it. A kernel that sums twice passes each call its own array, or synchronises
// in between, since the first total is still being read when the second tree starts writing.
__device__ __forceinline__ double block_tree_sum(double v, double (&sh)[kBlock]) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}
