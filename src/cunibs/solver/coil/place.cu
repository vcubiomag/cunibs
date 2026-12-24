#include "coil/coil.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"

#include <cub/block/block_reduce.cuh>
#include <cuda/cmath>
#include <cuda/functional>

#include <math_constants.h>

#include <cfloat>
#include <climits>
#include <stdexcept>

// Batched coil placement: for each target centre, find the closest point on the scalp surface
// (closest-point-on-triangle over all skin triangles), then build the coil-to-head frame. All
// double precision.
//
// The scan runs as a block per (placement, triangle chunk) and the frame as a thread per
// placement. Selection is a min over the total order (distance^2, triangle index), so the
// chunk count never changes the result.

namespace {

// Smallest sin^2 of the angle between the handle direction and the scalp tangent plane that
// still defines an in-plane axis: (1e-6 rad)^2. Below it the tangential component is numerical
// noise and the coil's rotation about the normal is arbitrary.
constexpr double kMinSin2 = 1e-12;

// Loses the (distance^2, index) comparison to every real triangle, so threads that scan nothing
// need no special case.
constexpr int kNoTri = INT_MAX;

// (n_pl, 4, 4) row-major coil-to-head transforms.
using TransformView =
    cuda::std::mdspan<double, cuda::std::extents<int, cuda::std::dynamic_extent, 4, 4>>;

// Ordered by (d2, triangle index), so ties break to the lower index. A minimum over this total
// order is associative and commutative, so cub may combine it in whatever order it likes: unlike
// the float sums elsewhere in this directory, no association can change what it returns.
struct Candidate {
    double d2;
    int tri;

    __device__ friend bool operator<(Candidate x, Candidate y) {
        return x.d2 < y.d2 || (x.d2 == y.d2 && x.tri < y.tri);
    }
};

// The corners (n_tri, 3, 3) and outward normals (n_tri, 3) of the scalp triangles.
struct ScalpSurface {
    TriVertView<const double> verts;
    Vec3View<const double> normals;

    // The squared distance from p to triangle j and the closest point q on it.
    __device__ double closest(const double* p, int j, double* q) const {
        return closest_on_tri(p, &verts(j, 0, 0), &verts(j, 1, 0), &verts(j, 2, 0), q);
    }
};

// One block per (placement, chunk): the closest triangle in this block's slice of the scan.
__global__ void place_scan_kernel(const double* __restrict__ centers, ScalpSurface scalp,
                                  Candidate* __restrict__ cand, int n_tri, int n_chunks) {
    using BlockReduce = cub::BlockReduce<Candidate, kBlock>;
    __shared__ typename BlockReduce::TempStorage temp;

    const int p = blockIdx.x;
    const int chunk = blockIdx.y;
    const int per = cuda::ceil_div(n_tri, n_chunks);
    const int lo = chunk * per;
    const int hi = min(lo + per, n_tri);
    const auto ctr = unsized<Vec3View<const double>>(centers);
    const double center[3] = {ctr(p, 0), ctr(p, 1), ctr(p, 2)};

    // A thread's own candidates arrive in increasing j, so only a strict improvement can win
    // here; ties across threads are settled by the reduction below.
    Candidate best{DBL_MAX, kNoTri};
    double q[3];
    for (int j = lo + threadIdx.x; j < hi; j += kBlock) {
        const double d2 = scalp.closest(center, j, q);
        if (d2 < best.d2) best = {d2, j};
    }

    const Candidate won = BlockReduce(temp).Reduce(best, cuda::minimum<>{});

    if (threadIdx.x == 0) {
        cand[static_cast<size_t>(p) * n_chunks + chunk] = won;
    }
}

// One thread per placement: pick the winning chunk candidate, then build that placement's frame.
__global__ void place_frame_kernel(const double* __restrict__ centers,
                                   const double* __restrict__ handles,
                                   const double* __restrict__ dists, ScalpSurface scalp,
                                   const Candidate* __restrict__ cand, double* __restrict__ out,
                                   int* __restrict__ degenerate, int n_pl, int n_chunks) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pl) return;

    const Candidate* mine = cand + static_cast<size_t>(p) * n_chunks;
    Candidate best = mine[0];
    for (int i = 1; i < n_chunks; ++i) {
        if (mine[i] < best) best = mine[i];
    }
    const int tri = best.tri;
    const TransformView o(out, n_pl);
    // Only a non-finite centre finds no triangle, since every distance to it compares false. A
    // triangle whose smoothed normal cancelled gives no z axis to build a frame from.
    if (tri == kNoTri || (scalp.normals(tri, 0) == 0.0 && scalp.normals(tri, 1) == 0.0 &&
                          scalp.normals(tri, 2) == 0.0)) {
        for (int r = 0; r < 4; ++r) {
            for (int col = 0; col < 4; ++col) o(p, r, col) = CUDART_NAN;
        }
        if (degenerate != nullptr) degenerate[p] = 1;
        return;
    }

    const Vec3View<const double> ctr(centers, n_pl);
    const double center[3] = {ctr(p, 0), ctr(p, 1), ctr(p, 2)};
    double proj[3];
    scalp.closest(center, tri, proj);
    const double normal[3] = {scalp.normals(tri, 0), scalp.normals(tri, 1),
                              scalp.normals(tri, 2)};
    const double z[3] = {-normal[0], -normal[1], -normal[2]};

    // In-plane axis from the handle. It is undefined when the handle direction has no
    // component in the tangent plane, in which case fall back to a canonical axis and say so
    // through `degenerate`: the frame stays orthonormal either way, so no caller can be handed
    // a NaN, and the ones that supplied a handle can reject the placement.
    double y[3];
    bool from_handle = false;
    if (handles != nullptr) {
        const Vec3View<const double> hnd(handles, n_pl);
        for (int i = 0; i < 3; ++i) y[i] = hnd(p, i) - proj[i];
        if (dot3(y, y) > 0.0) {
            const double inv = rnorm3d(y[0], y[1], y[2]);
            for (int i = 0; i < 3; ++i) y[i] *= inv;
            const double cz = dot3(y, z);
            // After removing the out-of-plane part, |y|^2 = 1 - cos^2 = sin^2 of the angle to
            // the tangent plane, so this test is exact and scale-free. kMinSin2 is a
            // numerical-annihilation threshold, not a geometry-quality one: on a curved scalp a
            // legitimate handle can sit quite close to the normal.
            if ((1.0 - cz * cz) > kMinSin2) {
                for (int i = 0; i < 3; ++i) y[i] -= z[i] * cz;
                const double inv2 = rnorm3d(y[0], y[1], y[2]);
                for (int i = 0; i < 3; ++i) y[i] *= inv2;
                from_handle = true;
            }
        }
    }
    if (!from_handle) {
        // Any deterministic in-plane axis serves; crossing z against the canonical direction it
        // is least aligned with keeps that cross product far from zero.
        int m = 0;
        if (fabs(z[1]) < fabs(z[m])) m = 1;
        if (fabs(z[2]) < fabs(z[m])) m = 2;
        const double ref[3] = {m == 0 ? 1.0 : 0.0, m == 1 ? 1.0 : 0.0, m == 2 ? 1.0 : 0.0};
        cross3(z, ref, y);
        const double inv = rnorm3d(y[0], y[1], y[2]);
        for (int i = 0; i < 3; ++i) y[i] *= inv;
    }
    if (degenerate != nullptr) degenerate[p] = from_handle ? 0 : 1;
    double x[3];
    cross3(y, z, x);

    for (int r = 0; r < 3; ++r) {
        o(p, r, 0) = x[r];
        o(p, r, 1) = y[r];
        o(p, r, 2) = z[r];
        o(p, r, 3) = proj[r] + dists[p] * normal[r];
        o(p, 3, r) = 0.0;
    }
    o(p, 3, 3) = 1.0;
}

// One block per (point, slice of kBlock triangles), a triangle a thread: the area-weighted normals
// of the slice's triangles that face along the point's direction and come within the radius of
// it, summed in a fixed order. The closest point, not the centroid, decides, so a mesh coarser
// than the disc still has the triangle under the point in it.
__global__ void __launch_bounds__(kBlock)
    disc_slice_kernel(const double* __restrict__ points, const double* __restrict__ facing,
                      ScalpSurface scalp, double r2, double* __restrict__ part, int n_tri,
                      int n_slices) {
    __shared__ double sh[kBlock];
    const int p = blockIdx.x;
    const int j = static_cast<int>(blockIdx.y) * kBlock + threadIdx.x;
    const auto pts = unsized<Vec3View<const double>>(points);
    const auto dir = unsized<Vec3View<const double>>(facing);
    double w[3] = {};
    if (j < n_tri && dot3(&scalp.normals(j, 0), &dir(p, 0)) > 0.0) {
        double q[3];
        if (scalp.closest(&pts(p, 0), j, q) <= r2) {
            const double* a = &scalp.verts(j, 0, 0);
            const double* b = &scalp.verts(j, 1, 0);
            const double* c = &scalp.verts(j, 2, 0);
            const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const double ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            double n[3];
            cross3(ab, ac, n);
            const double area2 = sqrt(dot3(n, n));
            for (int d = 0; d < 3; ++d) w[d] = scalp.normals(j, d) * area2;
        }
    }
    double* out = part + (static_cast<std::int64_t>(p) * n_slices + blockIdx.y) * 3;
    for (int d = 0; d < 3; ++d) {
        const double total = block_tree_sum(w[d], sh);
        if (threadIdx.x == 0) out[d] = total;
        __syncthreads();
    }
}

// One block per point: its slices' sums added in a fixed order.
__global__ void __launch_bounds__(kBlock)
    disc_total_kernel(const double* __restrict__ part, double* __restrict__ out, int n_slices) {
    __shared__ double sh[kBlock];
    const int p = blockIdx.x;
    const double* mine = part + static_cast<std::int64_t>(p) * n_slices * 3;
    double w[3] = {};
    for (int s = threadIdx.x; s < n_slices; s += kBlock) {
        for (int d = 0; d < 3; ++d) w[d] += mine[3 * s + d];
    }
    for (int d = 0; d < 3; ++d) {
        const double total = block_tree_sum(w[d], sh);
        if (threadIdx.x == 0) out[3 * p + d] = total;
        __syncthreads();
    }
}

}  // namespace

void launch_disc_normals(const double* points, const double* facing, const double* verts,
                         const double* tnorm, double radius, double* out, int n_points, int n_tri,
                         cudaStream_t stream) {
    if (n_tri <= 0) throw std::invalid_argument("disc_normals: the scalp has no triangles");
    if (n_points <= 0) return;
    // The slices depend on the scalp alone, so a point's sum does not depend on its batch.
    const int n_slices = cuda::ceil_div(n_tri, kBlock);
    const ScalpSurface scalp{TriVertView<const double>(verts, n_tri),
                      Vec3View<const double>(tnorm, n_tri)};
    const ScratchBuffer<double> part = scratch_alloc<double>(
        static_cast<std::size_t>(n_points) * n_slices * 3, stream, "disc_normals", "slice sums");
    disc_slice_kernel<<<dim3(n_points, n_slices), kBlock, 0, stream>>>(
        points, facing, scalp, radius * radius, part.get(), n_tri, n_slices);
    disc_total_kernel<<<n_points, kBlock, 0, stream>>>(part.get(), out, n_slices);
}

void launch_place(const double* centers, const double* handles, const double* dists,
                  const double* verts, const double* tnorm, double* out, int* degenerate,
                  int n_pl, int n_tri, cudaStream_t stream) {
    if (n_tri <= 0) throw std::invalid_argument("place: the scalp has no triangles");
    if (n_pl <= 0) return;

    const int n_chunks = scan_chunks(n_pl, n_tri);
    const ScalpSurface scalp{TriVertView<const double>(verts, n_tri),
                      Vec3View<const double>(tnorm, n_tri)};

    const ScratchBuffer<Candidate> cand = scratch_alloc<Candidate>(
        static_cast<std::size_t>(n_pl) * n_chunks, stream, "place", "candidates");

    // Placements go on x, the only grid axis not capped at 65535 blocks.
    place_scan_kernel<<<dim3(n_pl, n_chunks), kBlock, 0, stream>>>(centers, scalp, cand.get(),
                                                                   n_tri, n_chunks);
    launch_threads(n_pl, place_frame_kernel, stream, centers, handles, dists, scalp, cand.get(),
                   out, degenerate, n_pl, n_chunks);
}
