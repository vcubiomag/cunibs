#include "coil/coil.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"

#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/std/array>
#include <cuda/std/numbers>
#include <math_constants.h>

#include <algorithm>
#include <bit>
#include <cmath>

// A coil in contact with the scalp, for a search over many poses pressed along one axis.
//
// Along any line parallel to the press axis the coil must stay above the highest point within the
// clearance d of the scalp, and that height does not depend on where the coil is. So one map of it
// across the axis serves every pose: a pose's seat is the largest of (map height - axial offset)
// over its contact points.

namespace {

// The highest z at which the point (0, 0, z) lies within d of triangle v, whose corners are given
// relative to that line in x and y; kNoScalp if the line misses the triangle thickened by d. That
// solid is bounded by pieces of a sphere about each corner, of a cylinder about each edge and of
// the face moved by d, so the line leaves it at the highest of the points where it leaves one of
// those and the triangle's closest point is in that corner, edge or face.
__device__ float line_top(const float3 (&v)[3], float d) {
    const float dd = d * d;
    float3 n = cross(v[1] - v[0], v[2] - v[0]);
    const float up = n.z < 0.0f ? -1.0f : 1.0f;
    n = (up * rsqrtf(dot(n, n))) * n;
    const float face = v[0].z + fmaf(v[0].x, n.x, fmaf(v[0].y, n.y, d)) / n.z;
    // The foot on the triangle's plane of the point where the line leaves the raised face.
    const float fx = -d * n.x, fy = -d * n.y;
    bool on_face = n.z > 0.0f;
    float top = kNoScalp;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float3 a = v[k], e = v[(k + 1) % 3] - a;
        on_face = on_face && up * (e.x * (fy - a.y) - e.y * (fx - a.x)) >= 0.0f;
        const float below = dd - fmaf(a.x, a.x, a.y * a.y);
        if (below >= 0.0f) top = fmaxf(top, a.z + sqrtf(below));
        // At height a.z + s the point is d from the edge's own line, at the higher of two s. A
        // vertical edge's cylinder tops out at its upper corner's sphere.
        const float lat = fmaf(e.x, e.x, e.y * e.y), ee = fmaf(e.z, e.z, lat);
        const float across = a.x * e.y - a.y * e.x, along = -fmaf(a.x, e.x, a.y * e.y);
        const float disc = fmaf(lat, dd, -(across * across));
        if (disc >= 0.0f && lat > 0.0f) {
            const float s = fmaf(along, e.z, sqrtf(ee * disc)) / lat;
            const float t = fmaf(s, e.z, along) / ee;
            if (t >= 0.0f && t <= 1.0f) top = fmaxf(top, a.z + s);
        }
    }
    return on_face ? fmaxf(top, face) : top;
}

// A triangle whose normal points this far away from the press axis lies below the part of the
// closed scalp that faces it, and its thickened copy never reaches above that part's.
constexpr float kBackFacing = -0.2f;

// A warp per scalp triangle, its lanes over the nodes under its thickened footprint.
__global__ void contact_map_kernel(const float3* __restrict__ tris, int n_tri,
                                   Affine to_map, int n, int pitch, float step, float d,
                                   float* __restrict__ height) {
    const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int tri = id / kWarp;
    if (tri >= n_tri) return;
    float3 v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) v[k] = to_map(tris[std::int64_t{3} * tri + k]);
    const float3 normal = cross(v[1] - v[0], v[2] - v[0]);
    if (normal.z < kBackFacing * sqrtf(dot(normal, normal))) return;
    const float mid = 0.5f * static_cast<float>(n - 1), inv = 1.0f / step;
    const auto from = [&](float x) {
        return max(static_cast<int>(ceilf(fmaf(x - d, inv, mid))), 0);
    };
    const auto to = [&](float x) {
        return min(static_cast<int>(floorf(fmaf(x + d, inv, mid))), n - 1);
    };
    const int i0 = from(fminf(v[0].x, fminf(v[1].x, v[2].x)));
    const int j0 = from(fminf(v[0].y, fminf(v[1].y, v[2].y)));
    const int nx = to(fmaxf(v[0].x, fmaxf(v[1].x, v[2].x))) - i0 + 1;
    const int ny = to(fmaxf(v[0].y, fmaxf(v[1].y, v[2].y))) - j0 + 1;
    if (nx <= 0) return;
    for (int k = id % kWarp; k < nx * ny; k += kWarp) {
        const int i = i0 + k % nx, j = j0 + k / nx;
        const float3 at = make_float3(step * (static_cast<float>(i) - mid),
                                      step * (static_cast<float>(j) - mid), 0.0f);
        const float top = line_top({v[0] - at, v[1] - at, v[2] - at}, d);
        float& h = height[j * pitch + i];
        if (top > h) cuda::atomic_ref<float>(h).fetch_max(top, cuda::memory_order_relaxed);
    }
}

__device__ __forceinline__ float height_at(const MapView& m, float x, float y) {
    return tex2D<float>(m.height, fmaf(x, m.inv, m.mid), fmaf(y, m.inv, m.mid));
}

// The scalp's normal about (u, v), one sample of the map a thread. Its components across the press
// axis are the means of the map's over a disc, under a weight that falls to nothing at the rim: on
// a sphere they are linear in position, so their mean is the centre's. False where less than half
// the disc has scalp under it, as past the head's outline.
__device__ __forceinline__ bool normal_about(const MapView& m, float u, float v, float3& n) {
    __shared__ cuda::std::array<float, 4> total;
    constexpr int kSide = 16;
    static_assert(kSide * kSide == kBlock);
    const float s = 2.0f * m.normal_mm / kSide;
    const float x = s * (static_cast<float>(threadIdx.x % kSide) - 0.5f * (kSide - 1));
    const float y = s * (static_cast<float>(threadIdx.x / kSide) - 0.5f * (kSide - 1));
    const float w = fmaxf(fmaf(m.normal_mm, m.normal_mm, -fmaf(x, x, y * y)), 0.0f);
    const float x0 = height_at(m, u + x - 0.5f * s, v + y);
    const float x1 = height_at(m, u + x + 0.5f * s, v + y);
    const float y0 = height_at(m, u + x, v + y - 0.5f * s);
    const float y1 = height_at(m, u + x, v + y + 0.5f * s);
    const float part = w * rsqrtf(fmaf(x1 - x0, x1 - x0, fmaf(y1 - y0, y1 - y0, s * s)));
    cuda::std::array<float, 4> sum{0.0f, 0.0f, 0.0f, w};
    if (fminf(fminf(x0, x1), fminf(y0, y1)) > 0.5f * kNoScalp) {
        sum = {part * (x0 - x1), part * (y0 - y1), w, w};
    }
    sum = block_fold(sum, SumEach{});
    if (threadIdx.x == 0) total = sum;
    __syncthreads();
    n.x = total[0] / total[2];
    n.y = total[1] / total[2];
    n.z = sqrtf(fmaxf(1.0f - fmaf(n.x, n.x, n.y * n.y), 0.0f));
    return total[2] > 0.5f * total[3];
}

constexpr float kInvPi = cuda::std::numbers::inv_pi_v<float>;

// A coil's axes and origin in the map frame.
struct Pose {
    float3 x;
    float3 y;
    float3 z;
    float3 at;

    // Where the coil's point c is.
    __device__ float3 operator()(float3 c) const {
        return mul_add(c.x, x, mul_add(c.y, y, mul_add(c.z, z, at)));
    }
};

// The coil over (u, v) with the scalp normal n there. With no tilt its z axis is -n, and its
// handle the map's direction theta carried onto the scalp's tangent plane by the smallest rotation
// that takes the press axis to n, so theta means the same everywhere on the map. The tilt then
// turns it by a about its own x axis and b about its own y axis at once.
__device__ __forceinline__ Pose pose_over(float u, float v, float theta, float a, float b,
                                          float3 n) {
    // sincospif reduces its argument exactly, so it has no slow path to spill the loops around it.
    float s, c;
    sincospif(theta * kInvPi, &s, &c);
    const float t = -fmaf(n.x, c, n.y * s), g = t / (1.0f + n.z);
    const float3 y = make_float3(fmaf(g, n.x, c), fmaf(g, n.y, s), t);
    const float3 z = -1.0f * n;
    const float3 x = cross(y, z);
    const float tilt = sqrtf(fmaf(a, a, b * b));
    float sn, cs;
    sincospif(tilt * kInvPi, &sn, &cs);
    const float inv = tilt > 0.0f ? 1.0f / tilt : 0.0f, p = a * inv, q = b * inv;
    const float d = 1.0f - cs;
    // Rodrigues' rotation about p x + q y, in the coil's own axes.
    Pose out;
    out.x = mul_add(1.0f - d * q * q, x, mul_add(d * p * q, y, (-sn * q) * z));
    out.y = mul_add(d * p * q, x, mul_add(1.0f - d * p * p, y, (sn * p) * z));
    out.z = mul_add(sn * q, x, mul_add(-sn * p, y, cs * z));
    out.at = make_float3(u, v, 0.0f);
    return out;
}

// Lowers the coil along the press axis until its first contact point meets the map, setting its
// origin's height. False where the pose cannot rest: its origin has no scalp under it, or no
// contact point does. The result is thread 0's.
__device__ __forceinline__ bool rest(const MapView& m, const ContactPoints& points,
                                     const float* q, Pose& pose) {
    float3 n = make_float3(0.0f, 0.0f, 1.0f);
    if (m.normal_mm > 0.0f && !normal_about(m, q[0], q[1], n)) return false;
    pose = pose_over(q[0], q[1], q[2], q[3], q[4], n);
    float h = kNoScalp;
    for (int k = threadIdx.x; k < points.n; k += kBlock) {
        const float4 c = points.at[k];
        const float3 p = pose(make_float3(c.x, c.y, c.z));
        h = fmaxf(h, height_at(m, p.x, p.y) - p.z);
    }
    pose.at.z = block_fold(h, cuda::maximum<float>{});
    return pose.at.z > 0.5f * kNoScalp;
}

__global__ void contact_pose_kernel(const float* __restrict__ params, MapView map,
                                    ContactPoints points, float4* __restrict__ out) {
    const std::int64_t i = blockIdx.x;
    Pose p;
    const bool rests = !isnan(params[5 * i]) && rest(map, points, params + 5 * i, p);
    if (threadIdx.x != 0) return;
    if (!rests) p.x = p.y = p.z = p.at = make_float3(CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F);
    float4* const row = out + 3 * i;
    row[0] = make_float4(p.x.x, p.y.x, p.z.x, p.at.x);
    row[1] = make_float4(p.x.y, p.y.y, p.z.y, p.at.y);
    row[2] = make_float4(p.x.z, p.y.z, p.z.z, p.at.z);
}

// The target functional of each pose, didt sum_j m_j . Q_d(s_j), a warp per pose and a dipole per
// lane, with Q read trilinearly from the finest lattice that holds the dipole. A pose that cannot
// rest gets -inf, and one that reads a node not yet sampled NaN.
template <int D, int F = field_node_floats(D)>
__global__ void pose_functional_kernel(const float4* __restrict__ poses, int n_poses, CoilField f,
                                       float* __restrict__ score) {
    const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int p = id / kWarp;
    if (p >= n_poses) return;
    const float4* const row = poses + 3 * static_cast<std::int64_t>(p);
    const Affine pose{{row[0], row[1], row[2]}};
    const bool rests = !isnan(pose.row[0].x);
    cuda::std::array<float, D> sum{};
    for (int j = id % kWarp; rests && j < f.n_dip; j += kWarp) {
        const float3 r = pose(f.dip_pos[j]);
        // Level l spans lateral radii under r0 (2^(l+1) - 1) at twice the spacing of the one below.
        const float out = log2f(1.0f + sqrtf(fmaf(r.x, r.x, r.y * r.y)) / f.r0);
        const FieldLevel L = f.levels[min(static_cast<int>(out), f.n_levels - 1)];
        // The lattices hold every dipole of every pose in the window; the clamp keeps rounding at
        // their edge from leaving them.
        const auto place = [](float x, float x0, float inv, int n) {
            return fminf(fmaxf((x - x0) * inv, 1.0f), static_cast<float>(n) - 3.001f);
        };
        const float x = place(r.x, L.x0, L.inv, L.nx), y = place(r.y, L.y0, L.inv, L.ny),
                    z = place(r.z, L.z0, L.inv, L.nz);
        const std::int64_t sy = 2 * L.nz - 1, sx = (2 * static_cast<std::int64_t>(L.ny) - 1) * sy;
        const float ix = floorf(2.0f * x), iy = floorf(2.0f * y), iz = floorf(2.0f * z);
        const float tx = 2.0f * x - ix, ty = 2.0f * y - iy, tz = 2.0f * z - iz;
        const std::int64_t corner = L.fine_off + static_cast<int>(ix) * sx +
                                    static_cast<int>(iy) * sy + static_cast<int>(iz);
        cuda::std::array<float, F> q{};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int bx = c >> 2, by = (c >> 1) & 1, bz = c & 1;
            const float w = (bx ? tx : 1.0f - tx) * (by ? ty : 1.0f - ty) * (bz ? tz : 1.0f - tz);
            const auto node = load_row<F>(f.fine, corner + bx * sx + by * sy + bz);
#pragma unroll
            for (int i = 0; i < 3 * D; ++i) q[i] = fmaf(w, node[i], q[i]);
        }
        if (isnan(q[0])) {
            f.need[L.node_off + (static_cast<std::int64_t>(x) * L.ny + static_cast<int>(y)) * L.nz +
                   static_cast<int>(z)] = 1;
        }
        const float3 m = pose.turn(f.dip_mom[j]);
#pragma unroll
        for (int d = 0; d < D; ++d) {
            sum[d] += dot(m, make_float3(q[3 * d], q[3 * d + 1], q[3 * d + 2]));
        }
    }
    warp_reduce_sum<kWarp>(sum);
    if (id % kWarp != 0) return;
    if (!rests) {
        score[p] = -CUDART_INF_F;
    } else if constexpr (D == 1) {
        score[p] = f.didt * sum[0];
    } else {
        score[p] = f.didt * sqrtf(fmaf(sum[2], sum[2], fmaf(sum[1], sum[1], sum[0] * sum[0])));
    }
}

// CMA-ES (Hansen and Ostermeier 2001) over the five pose parameters. The objective is the least of
// many smooth functions, one per contact point that can carry the coil, so its maxima are corners
// where several meet and a gradient there describes one of them only. CMA-ES ranks its candidates,
// so it needs no slope, and it fits its covariance to the ridges the corners lie on.

// Philox 4x32-10 (Salmon et al. 2011): a candidate's draw is a function of its run, generation
// and index alone, so a search repeats bit for bit whatever runs with it. CCCL's own engine is not
// yet public in the oldest release the build accepts.
__device__ __forceinline__ void philox(unsigned (&c)[4], unsigned k0, unsigned k1) {
    for (int r = 0; r < 10; ++r) {
        const unsigned long long p0 = 0xD2511F53ull * c[0], p1 = 0xCD9E8D57ull * c[2];
        const unsigned n0 = static_cast<unsigned>(p1 >> 32) ^ c[1] ^ k0;
        const unsigned n2 = static_cast<unsigned>(p0 >> 32) ^ c[3] ^ k1;
        c[1] = static_cast<unsigned>(p1);
        c[3] = static_cast<unsigned>(p0);
        c[0] = n0;
        c[2] = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

// Two standard normals from two words (Box and Muller).
__device__ __forceinline__ void normal_pair(unsigned a, unsigned b, float& z0, float& z1) {
    const float r = sqrtf(-2.0f * logf((static_cast<float>(a) + 0.5f) * 0x1p-32f));
    float s, c;
    sincospif((static_cast<float>(b) + 0.5f) * 0x1p-31f, &s, &c);
    z0 = r * c;
    z1 = r * s;
}

constexpr int kDim = 5;

// Hansen's default strategy parameters for a population in kDim dimensions.
struct Strategy {
    int mu;
    float sum_w;
    float mu_eff;
    float c_c;
    float c_s;
    float c_1;
    float c_mu;
    float damping;
    float chi;
};

Strategy strategy(int population) {
    const int mu = population / 2;
    double sum = 0.0, squares = 0.0;
    for (int i = 0; i < mu; ++i) {
        const double w = std::log(mu + 0.5) - std::log(i + 1.0);
        sum += w;
        squares += w * w;
    }
    const double n = kDim, mu_eff = sum * sum / squares;
    const double c_s = (mu_eff + 2.0) / (n + mu_eff + 5.0);
    const double c_1 = 2.0 / ((n + 1.3) * (n + 1.3) + mu_eff);
    const double c_mu = std::min(
        1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) * (n + 2.0) + mu_eff));
    const double damping =
        1.0 + 2.0 * std::max(0.0, std::sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_s;
    return {mu,
            static_cast<float>(sum),
            static_cast<float>(mu_eff),
            static_cast<float>((4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)),
            static_cast<float>(c_s),
            static_cast<float>(c_1),
            static_cast<float>(c_mu),
            static_cast<float>(damping),
            static_cast<float>(std::sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)))};
}

// A thread per candidate of every run: draws it from the run's distribution, pulled back into the
// window and under the tilt cap, and gives its pose. A run that has nothing to draw gets NaN poses,
// which cost no more. A waiting run draws its last generation again in a call's first, once the
// host has sampled what it asked for.
__global__ void evolve_draw_kernel(const EvolveRun* __restrict__ runs, int n_runs, EvolveSettings s,
                                   bool first, float* __restrict__ cand,
                                   float* __restrict__ params) {
    const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (id >= n_runs * s.population) return;
    const EvolveRun& run = runs[id / s.population];
    float* const q = cand + id * kDim;
    float* const p = params + id * kDim;
    if (run.done || (run.waiting && !first)) {
        p[0] = CUDART_NAN_F;
        return;
    }
    float z[6];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        unsigned c[4] = {static_cast<unsigned>(id / s.population), static_cast<unsigned>(run.gen),
                         static_cast<unsigned>(id % s.population), static_cast<unsigned>(j)};
        philox(c, s.seed, s.search);
        normal_pair(c[0], c[1], z[2 * j], z[2 * j + 1]);
    }
    float x[kDim];
#pragma unroll
    for (int i = 0; i < kDim; ++i) {
        float t = 0.0f;
#pragma unroll
        for (int j = 0; j <= i; ++j) t = fmaf(run.factor[i][j], z[j], t);
        x[i] = fmaf(run.sigma, t, run.mean[i]);
    }
    const auto pull = [](float& a, float& b, float most) {
        const float r = sqrtf(fmaf(a, a, b * b));
        if (r > most) {
            a *= most / r;
            b *= most / r;
        }
    };
    pull(x[0], x[1], s.window);
    pull(x[3], x[4], s.cap * s.lever);
    const float theta = x[2] / s.lever;
    float sn, cs;
    sincospif(theta * kInvPi, &sn, &cs);
    p[0] = x[0] - (cs * s.hx - sn * s.hy);
    p[1] = x[1] - (sn * s.hx + cs * s.hy);
    p[2] = theta;
    p[3] = x[3] / s.lever;
    p[4] = x[4] / s.lever;
#pragma unroll
    for (int i = 0; i < kDim; ++i) q[i] = x[i];
}

// A block per run: its threads rank the generation's scores and sum the best half's weighted steps
// and outer products, and one moves the distribution. The step-size path takes the mean step
// through the inverse of the covariance's Cholesky factor (Krause et al. 2016), so no eigenvectors
// are needed.
__global__ void evolve_update_kernel(EvolveRun* __restrict__ runs, EvolveSettings s, Strategy K,
                                     bool first, const float* __restrict__ cand,
                                     const float* __restrict__ score) {
    // The weighted mean step and the upper triangle of the weighted outer products.
    constexpr int kSums = kDim + kDim * (kDim + 1) / 2;
    __shared__ int top;
    EvolveRun& run = runs[blockIdx.x];
    if (run.done || (run.waiting && !first)) return;
    const int lam = s.population;
    score += static_cast<std::int64_t>(blockIdx.x) * lam;
    cand += static_cast<std::int64_t>(blockIdx.x) * lam * kDim;
    const float inv_sigma = 1.0f / run.sigma;
    cuda::std::array<float, kSums> sum{};
    bool unsampled = false;
    for (int k = threadIdx.x; k < lam; k += kBlock) {
        int rank = 0;
        for (int j = 0; j < lam; ++j) {
            rank += score[j] > score[k] || (score[j] == score[k] && j < k);
        }
        unsampled = unsampled || isnan(score[k]);
        if (rank == 0) top = k;
        if (rank >= K.mu) continue;
        const float w = logf((static_cast<float>(K.mu) + 0.5f) / static_cast<float>(rank + 1)) /
                        K.sum_w;
        float y[kDim];
        int at = kDim;
#pragma unroll
        for (int i = 0; i < kDim; ++i) y[i] = (cand[k * kDim + i] - run.mean[i]) * inv_sigma;
#pragma unroll
        for (int i = 0; i < kDim; ++i) {
            sum[i] += w * y[i];
#pragma unroll
            for (int j = i; j < kDim; ++j, ++at) sum[at] = fmaf(w * y[i], y[j], sum[at]);
        }
    }
    unsampled = __syncthreads_or(unsampled);
    if (threadIdx.x == 0) run.waiting = unsampled;
    if (unsampled) return;
    sum = block_fold(sum, SumEach{});
    if (threadIdx.x != 0) return;
    if (score[top] > run.best_f) {
        run.best_f = score[top];
        for (int i = 0; i < kDim; ++i) run.best_x[i] = cand[top * kDim + i];
    }

    auto& l = run.factor;
    float white[kDim];
    float norm2 = 0.0f;
    for (int i = 0; i < kDim; ++i) {
        float t = sum[i];
        for (int j = 0; j < i; ++j) t = fmaf(-l[i][j], white[j], t);
        white[i] = t / l[i][i];
        run.path_s[i] = fmaf(sqrtf(K.c_s * (2.0f - K.c_s) * K.mu_eff), white[i],
                             (1.0f - K.c_s) * run.path_s[i]);
        norm2 = fmaf(run.path_s[i], run.path_s[i], norm2);
    }
    const float norm = sqrtf(norm2);
    const float faded = powf(1.0f - K.c_s, 2.0f * static_cast<float>(run.gen + 1));
    const bool grow = norm / sqrtf(1.0f - faded) / K.chi < 1.4f + 2.0f / (kDim + 1.0f);
    for (int i = 0; i < kDim; ++i) {
        run.path_c[i] = fmaf(grow ? sqrtf(K.c_c * (2.0f - K.c_c) * K.mu_eff) : 0.0f, sum[i],
                             (1.0f - K.c_c) * run.path_c[i]);
    }
    const float keep = 1.0f - K.c_1 - K.c_mu + (grow ? 0.0f : K.c_1 * K.c_c * (2.0f - K.c_c));
    int at = kDim;
    float widest = 0.0f;
    for (int i = 0; i < kDim; ++i) {
        for (int j = i; j < kDim; ++j) {
            run.cov[i][j] = run.cov[j][i] =
                fmaf(K.c_mu, sum[at++],
                     fmaf(K.c_1 * run.path_c[i], run.path_c[j], keep * run.cov[i][j]));
        }
        widest = fmaxf(widest, run.cov[i][i]);
        run.mean[i] = fmaf(run.sigma, sum[i], run.mean[i]);
    }
    for (int i = 0; i < kDim; ++i) {
        for (int j = 0; j <= i; ++j) {
            float t = run.cov[i][j];
            for (int k = 0; k < j; ++k) t = fmaf(-l[i][k], l[j][k], t);
            // A pivot lost to rounding keeps the factor finite; the covariance's own update
            // restores it.
            l[i][j] = i == j ? sqrtf(fmaxf(t, 1e-10f * widest)) : t / l[j][j];
        }
    }
    run.sigma *= expf((K.c_s / K.damping) * (norm / K.chi - 1.0f));
    run.width = run.sigma * sqrtf(widest);
    run.gen += 1;
    // A distribution that is no longer finite has nothing left to draw.
    run.done = !(run.width >= s.stop_width) || run.gen >= s.max_gen;
}

}  // namespace

void launch_contact_map(const Scalp& scalp, const std::array<float, 12>& to_map, int n, int pitch,
                        float step, float clearance, float* height, cudaStream_t stream) {
    launch_threads(static_cast<std::int64_t>(scalp.n_tri) * kWarp, contact_map_kernel, stream,
                   scalp.tris, scalp.n_tri, std::bit_cast<Affine>(to_map), n, pitch, step,
                   clearance, height);
}

void launch_contact_pose(const float* params, int n_poses, const MapView& map,
                         const ContactPoints& points, float4* out, cudaStream_t stream) {
    launch_threads(static_cast<std::int64_t>(n_poses) * kBlock, contact_pose_kernel, stream, params,
                   map, points, out);
}

void launch_contact_evolve(EvolveRun* runs, int n_runs, const EvolveSettings& settings,
                           const MapView& map, const ContactPoints& points,
                           const CoilField& field, int n_dir, int n_gen, cudaStream_t stream) {
    const Strategy K = strategy(settings.population);
    const int n = n_runs * settings.population;
    const auto cand = scratch_alloc<float>(n * kDim, stream, "contact_evolve", "candidates");
    const auto params = scratch_alloc<float>(n * kDim, stream, "contact_evolve", "poses");
    const auto rests = scratch_alloc<float4>(3 * n, stream, "contact_evolve", "resting poses");
    const auto score = scratch_alloc<float>(n, stream, "contact_evolve", "scores");
    dispatch<kTargetDirections>(n_dir, "contact_evolve: n_dir must be 1 or 3", [&]<int D>() {
        for (int g = 0; g < n_gen; ++g) {
            launch_threads(n, evolve_draw_kernel, stream, runs, n_runs, settings, g == 0,
                           cand.get(), params.get());
            launch_contact_pose(params.get(), n, map, points, rests.get(), stream);
            launch_threads(static_cast<std::int64_t>(n) * kWarp, pose_functional_kernel<D>, stream,
                           rests.get(), n, field, score.get());
            launch_threads(static_cast<std::int64_t>(n_runs) * kBlock, evolve_update_kernel, stream,
                           runs, settings, K, g == 0, cand.get(), score.get());
        }
    });
}
