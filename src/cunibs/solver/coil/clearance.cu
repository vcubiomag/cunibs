#include "coil/coil.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "core/scan.cuh"

#include <cuda/atomic>
#include <cuda/std/array>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

// The exact distance between a coil's casing and the scalp, triangle against triangle: the pairs
// whose bounds come within reach are listed, then measured a thread each, so neither the many
// casing triangles far from the head nor the crowded few near it hold up the others.

namespace {

using Triangle = cuda::std::array<float3, 3>;

// A pair of triangles closer than the reach asked for: which, their pose, their distance, and the
// unit vector from the scalp's closest point to the casing's.
struct CasingContact {
    int pair;
    int pose;
    float distance;
    float normal[3];
};

__device__ __forceinline__ Triangle load_triangle(const float3* tris, std::int64_t i) {
    return {tris[3 * i], tris[3 * i + 1], tris[3 * i + 2]};
}

// The casing triangle i % n_tri of pose i / n_tri, in the head's frame.
__device__ __forceinline__ Triangle posed_triangle(const PosedCasing& c, std::int64_t i) {
    const float4* const rows = c.poses + 3 * (i / c.n_tri);
    const Affine pose{{rows[0], rows[1], rows[2]}};
    const Triangle t = load_triangle(c.tris, i % c.n_tri);
    return {pose(t[0]), pose(t[1]), pose(t[2])};
}

// Closest points p on segment a + s d, s in [0, 1], and q on segment b + t e (Ericson 5.1.9);
// returns their squared distance.
__device__ __forceinline__ float segments_d2(float3 a, float3 d, float3 b, float3 e, float3& p,
                                             float3& q) {
    const auto unit = [](float x) { return fminf(fmaxf(x, 0.0f), 1.0f); };
    const float3 r = a - b;
    const float dd = dot(d, d), ee = dot(e, e), de = dot(d, e), dr = dot(d, r), er = dot(e, r);
    // Both products round on their own, so that parallel segments give zero.
    const float denom = dd * ee - de * de;
    float s = denom > 0.0f ? unit((de * er - dr * ee) / denom) : 0.0f;
    const float t = fmaf(de, s, er) / ee;
    if (t < 0.0f) s = unit(-dr / dd);
    if (t > 1.0f) s = unit((de - dr) / dd);
    p = mul_add(s, d, a);
    q = mul_add(unit(t), e, b);
    return dot(p - q, p - q);
}

// The squared distance between triangles s and t, and the closest points p on s and q on t: the
// least of the nine edge-edge and six corner-face distances, or zero where an edge of one passes
// through the other, which those miss.
__device__ __forceinline__ float triangles_d2(const Triangle& s, const Triangle& t, float3& p,
                                              float3& q) {
    float best = CUDART_INF_F;
    float3 a, b;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const float3 si = s[i], ds = s[(i + 1) % 3] - si;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float d2 = segments_d2(si, ds, t[j], t[(j + 1) % 3] - t[j], a, b);
            if (d2 < best) {
                best = d2;
                p = a;
                q = b;
            }
        }
    }
    const float3 ns = cross(s[1] - s[0], s[2] - s[0]), nt = cross(t[1] - t[0], t[2] - t[0]);
    const auto inside = [](float3 x, const Triangle& u, float3 n) {
        return dot(cross(u[1] - u[0], x - u[0]), n) >= 0.0f &&
               dot(cross(u[2] - u[1], x - u[1]), n) >= 0.0f &&
               dot(cross(u[0] - u[2], x - u[2]), n) >= 0.0f;
    };
    // The heights of one triangle's corners over the other's plane settle both the corner-face
    // distances and whether an edge passes through.
    const auto faces = [&](const Triangle& u, float3 n, const Triangle& v, float3& at_u,
                           float3& at_v) {
        const float inv = 1.0f / dot(n, n);
        float h[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            h[i] = dot(n, v[i] - u[0]);
            const float3 foot = mul_add(-h[i] * inv, n, v[i]);
            if (h[i] * h[i] * inv < best && inside(foot, u, n)) {
                best = h[i] * h[i] * inv;
                at_u = foot;
                at_v = v[i];
            }
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            if ((h[i] > 0.0f) == (h[j] > 0.0f)) continue;
            const float3 x = mul_add(h[i] / (h[i] - h[j]), v[j] - v[i], v[i]);
            if (inside(x, u, n)) {
                best = 0.0f;
                at_u = at_v = x;
            }
        }
    };
    faces(s, ns, t, p, q);
    faces(t, nt, s, q, p);
    return best;
}

// visit(k, d) for every scalp triangle k that can lie within reach of triangle s, by the distance d
// from k's centroid to s, which k itself is at most its radius nearer than.
template <typename Visit>
__device__ __forceinline__ void for_near_scalp(const Scalp& scalp, const Triangle& s, float reach,
                                               Visit&& visit) {
    const float3 mid = (1.0f / 3.0f) * (s[0] + s[1] + s[2]);
    const float radius =
        sqrtf(fmaxf(dot(s[0] - mid, s[0] - mid),
                    fmaxf(dot(s[1] - mid, s[1] - mid), dot(s[2] - mid, s[2] - mid))));
    const float range = radius + reach + scalp.max_radius;
    const float at[3] = {mid.x, mid.y, mid.z};
    int lo[3], hi[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float cell = (at[r] - scalp.low[r]) / scalp.size, reach_cells = range / scalp.size;
        lo[r] = max(static_cast<int>(floorf(cell - reach_cells)), 0);
        hi[r] = min(static_cast<int>(floorf(cell + reach_cells)), scalp.n[r] - 1);
    }
    if (lo[2] > hi[2]) return;
    for (int x = lo[0]; x <= hi[0]; ++x) {
        for (int y = lo[1]; y <= hi[1]; ++y) {
            // A column's cells follow each other, so its triangles are one range.
            const int column = (x * scalp.n[1] + y) * scalp.n[2];
            const int end = scalp.cell_ptr[column + hi[2] + 1];
            for (int k = scalp.cell_ptr[column + lo[2]]; k < end; ++k) {
                const float4 b = scalp.sphere[k];
                const float3 c = make_float3(b.x, b.y, b.z);
                const float most = radius + reach + b.w;
                if (dot(c - mid, c - mid) > most * most) continue;
                float3 unused;
                const float d = sqrtf(closest_point(c, s[0], s[1], s[2], unused));
                if (d <= reach + b.w) visit(k, d);
            }
        }
    }
}

// The distance from a scalp triangle's centroid to the casing bounds the pose's from above.
__global__ void casing_bound_kernel(Scalp scalp, PosedCasing casing, float* within) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::int64_t>(casing.n_poses) * casing.n_tri) return;
    float& least = within[i / casing.n_tri];
    float best = least;
    for_near_scalp(scalp, posed_triangle(casing, i), best,
                   [&](int, float d) { best = fminf(best, d); });
    if (best < least) cuda::atomic_ref<float>(least).fetch_min(best, cuda::memory_order_relaxed);
}

// The pairs of a casing triangle and a scalp triangle that can be within[pose] apart: how many
// each casing triangle has, then the pairs themselves from where the counts' scan puts them.
template <bool LIST>
__global__ void casing_pairs_kernel(Scalp scalp, PosedCasing casing,
                                    const float* __restrict__ within, int* __restrict__ count,
                                    int2* __restrict__ pairs) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::int64_t>(casing.n_poses) * casing.n_tri) return;
    int n = LIST ? count[i] : 0;
    for_near_scalp(scalp, posed_triangle(casing, i), within[i / casing.n_tri], [&](int k, float) {
        if constexpr (LIST) pairs[n] = make_int2(static_cast<int>(i), k);
        ++n;
    });
    if constexpr (!LIST) count[i] = n;
}

__global__ void casing_measure_kernel(Scalp scalp, PosedCasing casing,
                                      const int2* __restrict__ pairs, int n_pairs, float reach,
                                      float* __restrict__ least, CasingContact* __restrict__ found,
                                      int* __restrict__ n_found) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_pairs) return;
    const int2 pair = pairs[i];
    const int pose = pair.x / casing.n_tri;
    const Triangle t = load_triangle(scalp.tris, pair.y);
    float3 p, q;
    const float d = sqrtf(triangles_d2(posed_triangle(casing, pair.x), t, p, q));
    if (d < least[pose]) {
        cuda::atomic_ref<float>(least[pose]).fetch_min(d, cuda::memory_order_relaxed);
    }
    if (d < reach) {
        // Triangles that touch have no vector between them: the way out is the scalp's normal.
        float3 n = d > 0.0f ? p - q : cross(t[1] - t[0], t[2] - t[0]);
        n = rsqrtf(dot(n, n)) * n;
        found[atomicAdd(n_found, 1)] = {i, pose, d, {n.x, n.y, n.z}};
    }
}

// The posed triangles, which the kernels and the scan count in int.
int checked_count(const PosedCasing& c) {
    const std::int64_t n = static_cast<std::int64_t>(c.n_poses) * c.n_tri;
    if (!std::in_range<int>(n)) {
        throw std::invalid_argument("too many posed casing triangles for one call");
    }
    return static_cast<int>(n);
}

// The shortest translation t with n . t >= need for every contact, by Hildreth's dual ascent: the
// contact furthest from being met takes up what it still needs, or gives back the pull it holds.
// Contacts no translation clears leave a t that does not.
std::array<double, 3> shortest_push(const CasingContact* contacts, int n, double clearance) {
    constexpr int kMaxSteps = 2000;
    // In mm: a tenth of the tolerance the push is certified to.
    constexpr double kDone = 1e-4;
    std::array<double, 3> t{};
    std::vector<double> pull(n);
    for (int step = 0; step < kMaxSteps; ++step) {
        double most = 0.0;
        int worst = 0;
        for (int i = 0; i < n; ++i) {
            const float* m = contacts[i].normal;
            const double met = m[0] * t[0] + m[1] * t[1] + m[2] * t[2];
            const double move = std::max(clearance - contacts[i].distance - met, -pull[i]);
            if (std::abs(move) > std::abs(most)) {
                most = move;
                worst = i;
            }
        }
        if (std::abs(most) < kDone) break;
        pull[worst] += most;
        for (int r = 0; r < 3; ++r) t[r] += most * contacts[worst].normal[r];
    }
    return t;
}

// Lowers within[pose] to the pose's least distance where that is less, and returns the pairs closer
// than reach by pose, in an order the inputs fix.
std::vector<CasingContact> measure(const Scalp& scalp, const PosedCasing& casing, float* within,
                                   float reach, cudaStream_t stream) {
    constexpr const char* kOrigin = "casing_pairs";
    const int n = checked_count(casing);
    const std::size_t counts = static_cast<std::size_t>(n) + 1;
    const auto count = scratch_alloc<int>(counts, stream, kOrigin, "pair counts");
    const auto ptr = scratch_alloc<int>(counts, stream, kOrigin, "pair offsets");
    launch_threads(n, casing_pairs_kernel<false>, stream, scalp, casing, within, count.get(),
                   nullptr);
    const int n_pairs = scan_counts(n, count.get(), ptr.get(), stream, kOrigin);
    if (n_pairs == 0) return {};
    const auto pairs = scratch_alloc<int2>(n_pairs, stream, kOrigin, "pairs");
    const auto found = scratch_alloc<CasingContact>(n_pairs, stream, kOrigin, "contacts");
    const auto n_found = scratch_alloc<int>(1, stream, kOrigin, "contact count");
    zero_async(n_found.get(), 1, stream, kOrigin, "contact count");
    launch_threads(n, casing_pairs_kernel<true>, stream, scalp, casing, within, ptr.get(),
                   pairs.get());
    launch_threads(n_pairs, casing_measure_kernel, stream, scalp, casing, pairs.get(), n_pairs,
                   reach, within, found.get(), n_found.get());
    std::vector<CasingContact> out(read_back(n_found.get(), stream, kOrigin, "contact count"));
    copy_async(out.data(), found.get(), out.size(), stream, kOrigin, "contacts");
    sync_stream(stream, kOrigin, "contacts");
    std::ranges::sort(out, {}, &CasingContact::pair);
    return out;
}

}  // namespace

std::vector<CasingPush> launch_casing_push(const Scalp& scalp, const PosedCasing& casing,
                                           double clearance, float reach, cudaStream_t stream) {
    const auto within = scratch_alloc<float>(casing.n_poses, stream, "casing_push", "reach");
    const std::vector<float> reaches(casing.n_poses, reach);
    copy_async(within.get(), reaches.data(), reaches.size(), stream, "casing_push", "reach");
    const std::vector<CasingContact> found = measure(scalp, casing, within.get(), reach, stream);
    std::vector<CasingPush> out(casing.n_poses, {std::numeric_limits<float>::infinity(), {}});
    for (auto from = found.begin(); from != found.end();) {
        const int pose = from->pose;
        const auto to = std::find_if(from, found.end(),
                                     [&](const CasingContact& c) { return c.pose != pose; });
        out[pose] = {std::ranges::min_element(from, to, {}, &CasingContact::distance)->distance,
                     shortest_push(&*from, static_cast<int>(to - from), clearance)};
        from = to;
    }
    return out;
}

void launch_casing_distance(const Scalp& scalp, const PosedCasing& casing, float* within,
                            cudaStream_t stream) {
    // Far from the scalp, many pairs come within the reach asked for and few within the bound.
    launch_threads(checked_count(casing), casing_bound_kernel, stream, scalp, casing, within);
    measure(scalp, casing, within, 0.0f, stream);
}
