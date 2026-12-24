#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cuda/functional>

#include <cfloat>
#include <climits>
#include <limits>

// Queries of a triangle surface, a block to each. A query tests every triangle: a scalp's 70
// thousand take one block some tens of microseconds, which leaves a search structure nothing to
// save.

namespace {

// As wide as a block goes, since a lone query has one to itself.
constexpr int kFold = 1024;

// One block per query: fn(query, triangle) folded over every triangle.
template <typename Fn, typename Op, typename T>
__global__ void fold_kernel(Fn fn, int n_tri, Op op, T init, T* __restrict__ out) {
    T found = init;
    for (int j = threadIdx.x; j < n_tri; j += kFold) found = op(found, fn(blockIdx.x, j));
    found = block_fold<kFold>(found, op);
    if (threadIdx.x == 0) out[blockIdx.x] = found;
}

template <typename Fn, typename Op, typename T>
void launch_fold(int n_queries, int n_tri, Fn fn, Op op, T init, T* out, cudaStream_t stream) {
    if (n_queries > 0) fold_kernel<<<n_queries, kFold, 0, stream>>>(fn, n_tri, op, init, out);
}

// The nearer of two, the lower index among equals, so that the order of the fold decides nothing.
struct Nearer {
    __device__ NearestTriangle operator()(const NearestTriangle& x,
                                          const NearestTriangle& y) const {
        return x.d2 < y.d2 || (x.d2 == y.d2 && x.tri < y.tri) ? x : y;
    }
};

struct Nearest {
    const float3* __restrict__ points;
    const float3* __restrict__ corners;

    __device__ NearestTriangle operator()(int q, int j) const {
        const float3* const t = corners + 3 * j;
        NearestTriangle found{.tri = j};
        found.d2 = closest_point(points[q], t[0], t[1], t[2], found.at);
        return found;
    }
};

constexpr float kMiss = std::numeric_limits<float>::infinity();

// How far along the ray it meets a triangle. The ray is inside where it passes one side of all
// three edges, and an edge's function only changes sign between the two triangles that share the
// edge, so no ray slips between them however the functions round (Woop, Benthin and Wald, JCGT 2,
// 65, 2013).
struct Hit {
    const Affine* __restrict__ to_ray;
    const float3* __restrict__ corners;
    float min_t;

    __device__ float operator()(int r, int j) const {
        const Affine to = to_ray[r];
        const float3 a = to(corners[3 * j]), b = to(corners[3 * j + 1]), c = to(corners[3 * j + 2]);
        const float u = b.x * c.y - b.y * c.x, v = c.x * a.y - c.y * a.x, w = a.x * b.y - a.y * b.x;
        const float all = u + v + w;
        const bool inside = all > 0.0f ? fminf(u, fminf(v, w)) >= 0.0f
                                       : all < 0.0f && fmaxf(u, fmaxf(v, w)) <= 0.0f;
        const float t = (u * a.z + v * b.z + w * c.z) / all;
        return inside && t > min_t ? t : kMiss;
    }
};

// Twice a triangle's area along its normal, if it faces along the point's direction and comes
// within the radius of it. The closest point decides, not the centroid, so the triangle under the
// point is in the disc however coarse the mesh.
struct DiscArea {
    const float3* __restrict__ points;
    const float3* __restrict__ facing;
    const float3* __restrict__ corners;
    float r2;

    __device__ float3 operator()(int q, int j) const {
        const float3* const t = corners + 3 * j;
        const float3 area = cross(t[1] - t[0], t[2] - t[0]);
        float3 at;
        const bool in = dot(area, facing[q]) > 0.0f &&
                        closest_point(points[q], t[0], t[1], t[2], at) <= r2;
        return in ? area : make_float3(0.0f, 0.0f, 0.0f);
    }
};

}  // namespace

void launch_nearest_triangle(const float3* points, int n_points, const float3* tris, int n_tri,
                             NearestTriangle* out, cudaStream_t stream) {
    launch_fold(n_points, n_tri, Nearest{points, tris}, Nearer{},
                NearestTriangle{FLT_MAX, INT_MAX, {}}, out, stream);
}

void launch_ray_first_hit(const float4* to_ray, int n_rays, const float3* tris, int n_tri,
                          float min_t, float* out, cudaStream_t stream) {
    launch_fold(n_rays, n_tri, Hit{reinterpret_cast<const Affine*>(to_ray), tris, min_t},
                cuda::minimum<>{}, kMiss, out, stream);
}

void launch_disc_areas(const float3* points, const float3* facing, int n_points,
                       const float3* tris, int n_tri, float radius, float3* out,
                       cudaStream_t stream) {
    launch_fold(n_points, n_tri, DiscArea{points, facing, tris, radius * radius},
                cuda::std::plus<>{}, float3{}, out, stream);
}
