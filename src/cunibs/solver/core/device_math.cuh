#pragma once
#include "core/common.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda/std/array>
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
__device__ __forceinline__ float mul_add(float x, float y, float z) { return __fmaf_rn(x, y, z); }
__device__ __forceinline__ double mul_add(double x, double y, double z) {
    return __fma_rn(x, y, z);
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

// Fixed-order shuffle reduction of K per-lane accumulators into lane 0 of each WIDTH-wide group.
//
// The pairing is load-bearing: block_cg.cu's two SpMV kernels land on the same association, and a
// V-cycle level takes its threads-per-row from the operator alone, so a placement's field is the
// same whatever block width it was solved at.
//
// The mask is the full warp, not the group: threads whose row is past the end of the matrix still
// have to reach the shuffle, carrying zero accumulators.
template <int WIDTH, typename T, cuda::std::size_t K>
__device__ __forceinline__ void warp_reduce_sum(cuda::std::array<T, K>& sum) {
    static_assert(WIDTH > 0 && WIDTH <= kWarp && kWarp % WIDTH == 0,
                  "a shuffle group must be a power-of-two fraction of the warp");
#pragma unroll
    for (int off = WIDTH / 2; off > 0; off >>= 1) {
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
