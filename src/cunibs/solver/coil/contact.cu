#include "coil/coil.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"

#include <cuda/std/array>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <stdexcept>

// A coil in contact with the scalp, for a search over many poses pressed along one axis.
//
// The map frame is the press axis n0 and two axes across it, with the origin on the scalp. Along
// any line parallel to n0 the coil must stay above the highest point within the clearance d of the
// scalp, and that height, as a function of where the line crosses the plane across n0, does not
// depend on where the coil is centred. So one map serves every pose in a search: a pose's seat is
// the largest of (map height - axial offset) over its contact points.

namespace {

// Order-preserving image of a float as an unsigned integer, so an integer atomic maximum takes a
// float maximum. 0 is below every float's image and reads back as -inf.
__device__ __forceinline__ unsigned ordered_bits(float x) {
    const unsigned b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float from_ordered_bits(unsigned b) {
    if (b == 0u) return -CUDART_INF_F;
    return __uint_as_float((b & 0x80000000u) ? (b & 0x7fffffffu) : ~b);
}

// The highest z at which the point (0, 0, z) lies within d of triangle (a, b, c), whose corners
// are given relative to the line in x and y and absolutely in z; -inf if the line misses the
// triangle thickened by d. That solid is a sphere at each corner, a cylinder on each edge and a
// slab over the face, so the answer is the highest exit from any of the seven.
__device__ float line_top(const float (&a)[3], const float (&b)[3], const float (&c)[3], float d) {
    const float d2 = d * d;
    float best = -CUDART_INF_F;
    const float* corner[3] = {a, b, c};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float* v = corner[k];
        const float r2 = fmaf(v[0], v[0], v[1] * v[1]);
        if (r2 <= d2) best = fmaxf(best, v[2] + sqrtf(d2 - r2));
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float* p0 = corner[k];
        const float* p1 = corner[(k + 1) % 3];
        const float ex = p1[0] - p0[0], ey = p1[1] - p0[1], ez = p1[2] - p0[2];
        const float ee = fmaf(ex, ex, fmaf(ey, ey, ez * ez));
        const float lat = fmaf(ex, ex, ey * ey);
        // A vertical edge's cylinder tops out at its upper corner's sphere.
        if (!(lat > 0.0f) || !(ee > 0.0f)) continue;
        // With w = (0, 0, z) - p0 and s = z - p0.z: |w|^2 - (w.e)^2 / ee = d^2 is a quadratic in s.
        const float alpha = -__fmaf_rn(p0[1], ey, p0[0] * ex);
        const float beta = fmaf(p0[0], p0[0], p0[1] * p0[1]);
        const float qa = lat / ee;
        const float qb = alpha * ez / ee;
        const float qc = beta - alpha * alpha / ee - d2;
        // Keep both products unfused: fusing one would round only the other.
        const float disc = qb * qb - qa * qc;
        if (disc < 0.0f) continue;
        const float s = (qb + sqrtf(disc)) / qa;
        // Only where the closest point on the edge's line lies on the segment.
        const float t = __fmaf_rn(s, ez, alpha) / ee;
        if (t >= 0.0f && t <= 1.0f) best = fmaxf(best, p0[2] + s);
    }
    const float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const float ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    // Keep the cross products unfused: fusing one product would round only the other.
    float n[3] = {ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2],
                  ab[0] * ac[1] - ab[1] * ac[0]};
    const float nn = sqrtf(fmaf(n[0], n[0], fmaf(n[1], n[1], n[2] * n[2])));
    if (nn > 0.0f && n[2] != 0.0f) {
        n[0] /= nn;
        n[1] /= nn;
        n[2] /= nn;
        // (p - a) . n for p = (0, 0, z) is c0 + n.z z; the slab is |that| <= d.
        const float c0 = -__fmaf_rn(a[2], n[2], __fmaf_rn(a[1], n[1], a[0] * n[0]));
        const float t1 = (-d - c0) / n[2], t2 = (d - c0) / n[2];
        float lo = fminf(t1, t2), hi = fmaxf(t1, t2);
        // Within the triangle's prism: on the inner side of each edge's plane through n, each
        // side linear in z, so each clips the interval.
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float* p0 = corner[k];
            const float* p1 = corner[(k + 1) % 3];
            const float* p2 = corner[(k + 2) % 3];
            const float e[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            float m[3] = {n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2],
                          n[0] * e[1] - n[1] * e[0]};
            const float side =
                __fmaf_rn(m[2], p2[2] - p0[2],
                          __fmaf_rn(m[1], p2[1] - p0[1], m[0] * (p2[0] - p0[0])));
            if (side < 0.0f) {
                m[0] = -m[0];
                m[1] = -m[1];
                m[2] = -m[2];
            }
            // m . ((0, 0, z) - p0) >= 0, that is m.z z >= m . p0.
            const float mp = __fmaf_rn(m[2], p0[2], __fmaf_rn(m[1], p0[1], m[0] * p0[0]));
            if (m[2] > 0.0f) {
                lo = fmaxf(lo, mp / m[2]);
            } else if (m[2] < 0.0f) {
                hi = fminf(hi, mp / m[2]);
            } else if (mp > 0.0f) {
                lo = CUDART_INF_F;
            }
        }
        if (lo <= hi) best = fmaxf(best, hi);
    }
    return best;
}

// A triangle whose outward normal points this far away from the press axis lies below the part of
// the closed scalp that faces it, and its thickened copy never reaches above that part's.
constexpr float kBackFacing = -0.2f;

// One warp per scalp triangle, its lanes over the lattice nodes under its thickened footprint.
// Triangles are in the map frame (x, y across the press axis, z along it) in mm.
__global__ void __launch_bounds__(kBlock)
    contact_map_kernel(const float* __restrict__ verts, const float* __restrict__ normals,
                       int n_tri, ContactMapGeom g, float d, unsigned* __restrict__ bits) {
    const int tri = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    if (tri >= n_tri || normals[3 * tri + 2] < kBackFacing) return;
    float v[3][3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
#pragma unroll
        for (int c = 0; c < 3; ++c) v[k][c] = verts[9 * tri + 3 * k + c];
    }
    const float x_lo = fminf(v[0][0], fminf(v[1][0], v[2][0])) - d;
    const float x_hi = fmaxf(v[0][0], fmaxf(v[1][0], v[2][0])) + d;
    const float y_lo = fminf(v[0][1], fminf(v[1][1], v[2][1])) - d;
    const float y_hi = fmaxf(v[0][1], fmaxf(v[1][1], v[2][1])) + d;
    const int i0 = max(static_cast<int>(ceilf((x_lo - g.x0) / g.step)), 0);
    const int i1 = min(static_cast<int>(floorf((x_hi - g.x0) / g.step)), g.nx - 1);
    const int j0 = max(static_cast<int>(ceilf((y_lo - g.y0) / g.step)), 0);
    const int j1 = min(static_cast<int>(floorf((y_hi - g.y0) / g.step)), g.ny - 1);
    if (i1 < i0 || j1 < j0) return;
    const int ny = j1 - j0 + 1;
    const int count = (i1 - i0 + 1) * ny;
    for (int k = lane; k < count; k += kWarp) {
        const int i = i0 + k / ny, j = j0 + k % ny;
        const float x = __fmaf_rn(static_cast<float>(i), g.step, g.x0);
        const float y = __fmaf_rn(static_cast<float>(j), g.step, g.y0);
        const float a[3] = {v[0][0] - x, v[0][1] - y, v[0][2]};
        const float b[3] = {v[1][0] - x, v[1][1] - y, v[1][2]};
        const float c[3] = {v[2][0] - x, v[2][1] - y, v[2][2]};
        const float top = line_top(a, b, c, d);
        if (top > -CUDART_INF_F) {
            const unsigned key = ordered_bits(top);
            unsigned* slot = bits + static_cast<std::int64_t>(i) * g.ny + j;
            if (key > *slot) atomicMax(slot, key);
        }
    }
}

__global__ void contact_map_finish_kernel(const unsigned* __restrict__ bits, std::int64_t n,
                                          float* __restrict__ height) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) height[i] = from_ordered_bits(bits[i]);
}

// A tile of the map's bounds: over the finite nodes within half nodes of its centre, a plane
// (height at the centre, slopes) and how far the map rises above it, and the largest height. A
// lookup beside a node no scalp lies under takes its largest neighbour, so a tile with such a
// node allows a step of slope more. Any plane gives a true bound; least squares gives a tight one.
__global__ void __launch_bounds__(kBlock)
    contact_tiles_kernel(const float* __restrict__ h, ContactMapGeom g, ContactMapGeom t, int half,
                         float4* __restrict__ planes, float* __restrict__ tops) {
    constexpr int kSums = 9;
    __shared__ float part[kBlock / kWarp][kSums];
    __shared__ float plane[3];
    const int tile = static_cast<int>(blockIdx.x);
    const float cx = __fmaf_rn(t.step, static_cast<float>(tile / t.ny), t.x0);
    const float cy = __fmaf_rn(t.step, static_cast<float>(tile % t.ny), t.y0);
    const int ci = static_cast<int>(rintf((cx - g.x0) / g.step));
    const int cj = static_cast<int>(rintf((cy - g.y0) / g.step));
    const int side = 2 * half + 1;
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    const int wt = static_cast<int>(threadIdx.x / kWarp);
    auto node = [&](int k, float& x, float& y) {
        const int i = ci - half + k / side, j = cj - half + k % side;
        x = g.step * static_cast<float>(k / side - half);
        y = g.step * static_cast<float>(k % side - half);
        return i >= 0 && j >= 0 && i < g.nx && j < g.ny
                   ? __ldg(h + static_cast<std::int64_t>(i) * g.ny + j)
                   : -CUDART_INF_F;
    };
    // Heights are summed about the centre's, so that the sums keep their slopes in fp32.
    float x0, y0;
    const float mid = node((side * side) / 2, x0, y0), ref = mid > -CUDART_INF_F ? mid : 0.0f;
    float top = -CUDART_INF_F;
    cuda::std::array<float, kSums> sum{};
    int finite = 0;
    for (int k = threadIdx.x; k < side * side; k += kBlock) {
        float x, y;
        const float v = node(k, x, y);
        if (!(v > -CUDART_INF_F)) continue;
        ++finite;
        top = fmaxf(top, v);
        const float d = v - ref;
        sum[0] += 1.0f;
        sum[1] += x;
        sum[2] += y;
        sum[3] = __fmaf_rn(x, x, sum[3]);
        sum[4] = __fmaf_rn(x, y, sum[4]);
        sum[5] = __fmaf_rn(y, y, sum[5]);
        sum[6] += d;
        sum[7] = __fmaf_rn(d, x, sum[7]);
        sum[8] = __fmaf_rn(d, y, sum[8]);
    }
    for (int off = kWarp / 2; off > 0; off /= 2) {
        top = fmaxf(top, __shfl_xor_sync(kFullWarp, top, off));
        finite += __shfl_xor_sync(kFullWarp, finite, off);
    }
    warp_reduce_sum<kWarp>(sum);
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < kSums; ++c) part[wt][c] = sum[c];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float q[kSums] = {};
        for (int w = 0; w < kBlock / kWarp; ++w) {
            for (int c = 0; c < kSums; ++c) q[c] += part[w][c];
        }
        // [q0 q1 q2; q1 q3 q4; q2 q4 q5] p = (q6 q7 q8), kept regular for a sliver of nodes. A
        // rounded plane is as valid a bound as any.
        const float reg = __fmaf_rn(1e-3f, q[3] + q[5], 1e-3f);
        const float n = fmaxf(q[0], 1.0f), mx = q[1] / n, my = q[2] / n, mv = q[6] / n;
        const float xx = __fmaf_rn(-(n * mx), mx, q[3]) + reg;
        const float yy = __fmaf_rn(-(n * my), my, q[5]) + reg;
        const float xy = __fmaf_rn(-(n * mx), my, q[4]);
        const float vx = __fmaf_rn(-(n * mv), mx, q[7]), vy = __fmaf_rn(-(n * mv), my, q[8]);
        // Keep the products of the 2x2 solve unfused: fusing one would round only the other.
        const float det = xx * yy - xy * xy;
        const float gx = (vx * yy - vy * xy) / det, gy = (vy * xx - vx * xy) / det;
        plane[0] = __fmaf_rn(-gy, my, __fmaf_rn(-gx, mx, ref + mv));
        plane[1] = gx;
        plane[2] = gy;
    }
    __syncthreads();
    const float m0 = plane[0], gx = plane[1], gy = plane[2];
    float rise = -CUDART_INF_F;
    for (int k = threadIdx.x; k < side * side; k += kBlock) {
        float x, y;
        const float v = node(k, x, y);
        if (v > -CUDART_INF_F) rise = fmaxf(rise, v - __fmaf_rn(gy, y, __fmaf_rn(gx, x, m0)));
    }
    for (int off = kWarp / 2; off > 0; off /= 2) {
        rise = fmaxf(rise, __shfl_xor_sync(kFullWarp, rise, off));
    }
    if (lane == 0) {
        part[wt][0] = rise;
        part[wt][1] = top;
        part[wt][2] = static_cast<float>(finite);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float n = 0.0f;
    for (int w = 0; w < kBlock / kWarp; ++w) {
        rise = fmaxf(rise, part[w][0]);
        top = fmaxf(top, part[w][1]);
        n += part[w][2];
    }
    if (n < static_cast<float>(side * side)) rise = __fmaf_rn(g.step, fabsf(gx) + fabsf(gy), rise);
    // A box that reaches off the map must be read, so that its points report it.
    if (ci < half || cj < half || ci + half >= g.nx || cj + half >= g.ny) {
        rise = top = CUDART_INF_F;
    }
    planes[tile] = make_float4(m0, gx, gy, rise);
    tops[tile] = top;
}

// Lookups past the lattice: the search has no scalp there to rest on, which must never read as
// "nothing to touch".
constexpr int kOffMap = 1;
// The local normal's lattice does not reach the pose's centre.
constexpr int kOffNormals = 2;
// No scalp lies under the pose's centre, so it has no local normal and cannot rest there. A pose
// scored for a search also needs scalp under a contact point, or its seat is -inf.
constexpr int kOffScalp = 8;

// The map's height at (x, y), bilinear between its nodes, inv its step's inverse. A node no scalp
// lies under is -inf; a lookup touching one takes the largest of the others, which only ever seats
// a coil higher.
__device__ __forceinline__ float map_at(const float* __restrict__ h, const ContactMapGeom& g,
                                        float inv, float x, float y, int& flags) {
    const float fx = (x - g.x0) * inv, fy = (y - g.y0) * inv;
    const float ix = floorf(fx), iy = floorf(fy);
    if (!(ix >= 0.0f && iy >= 0.0f && ix < static_cast<float>(g.nx - 1) &&
          iy < static_cast<float>(g.ny - 1))) {
        flags |= kOffMap;
        return -CUDART_INF_F;
    }
    const int i = static_cast<int>(ix), j = static_cast<int>(iy);
    const float tx = fx - ix, ty = fy - iy;
    const float* row = h + static_cast<std::int64_t>(i) * g.ny + j;
    const float h00 = __ldg(row), h01 = __ldg(row + 1);
    const float h10 = __ldg(row + g.ny), h11 = __ldg(row + g.ny + 1);
    const float lo = fminf(fminf(h00, h01), fminf(h10, h11));
    if (lo > -CUDART_INF_F) {
        const float a = fmaf(ty, h01 - h00, h00), b = fmaf(ty, h11 - h10, h10);
        return fmaf(tx, b - a, a);
    }
    return fmaxf(fmaxf(h00, h01), fmaxf(h10, h11));
}

// An upper bound on (map height - axial offset) over a coil-frame oriented box, its centre and
// three half-axis vectors packed in three float4s, placed by the axes at (u, v). The tile under the
// centre covers the box, so the map there lies under the tile's plane plus its rise, and the plane
// less the offset is linear over the box; the tile's largest height less the box's lowest offset
// bounds it too. The plane's bound alone decides most boxes, so the other is read only past it.
// floor is the largest height already reached: a bound under it is as good as any.
__device__ __forceinline__ float box_bound(const SeatTiles& T, const float4* __restrict__ box,
                                           float u, float v, const float (&ax)[3],
                                           const float (&ay)[3], const float (&az)[3],
                                           float floor) {
    const float4 b0 = __ldg(box), b1 = __ldg(box + 1), b2 = __ldg(box + 2);
    const float wx = fmaf(b0.x, ax[0], fmaf(b0.y, ay[0], b0.z * az[0]));
    const float wy = fmaf(b0.x, ax[1], fmaf(b0.y, ay[1], b0.z * az[1]));
    const float wz = fmaf(b0.x, ax[2], fmaf(b0.y, ay[2], b0.z * az[2]));
    const float fi = rintf((u + wx - T.g.x0) * T.inv), fj = rintf((v + wy - T.g.y0) * T.inv);
    if (!(fi >= 0.0f && fj >= 0.0f && fi < static_cast<float>(T.g.nx) &&
          fj < static_cast<float>(T.g.ny))) {
        return CUDART_INF_F;
    }
    const int k = static_cast<int>(fi) * T.g.ny + static_cast<int>(fj);
    const float4 p = __ldg(T.planes + k);
    const float dx = u + wx - __fmaf_rn(fi, T.g.step, T.g.x0);
    const float dy = v + wy - __fmaf_rn(fj, T.g.step, T.g.y0);
    // The box's half extent along the coil-frame vector a.
    auto extent = [&](float a, float b, float c) {
        return fabsf(__fmaf_rn(c, b1.y, __fmaf_rn(b, b1.x, a * b0.w))) +
               fabsf(__fmaf_rn(c, b2.x, __fmaf_rn(b, b1.w, a * b1.z))) +
               fabsf(__fmaf_rn(c, b2.w, __fmaf_rn(b, b2.z, a * b2.y)));
    };
    const float nx = fmaf(p.y, ax[0], fmaf(p.z, ax[1], -ax[2]));
    const float ny = fmaf(p.y, ay[0], fmaf(p.z, ay[1], -ay[2]));
    const float nz = fmaf(p.y, az[0], fmaf(p.z, az[1], -az[2]));
    // The margin covers fp32 rounding between this and the points' own placement.
    constexpr float kMargin = 2e-3f;
    const float bound = fmaf(p.y, dx, fmaf(p.z, dy, p.x)) - wz + extent(nx, ny, nz) + p.w + kMargin;
    if (!(bound > floor)) return bound;
    return fminf(bound, __ldg(T.tops + k) - wz + extent(ax[2], ay[2], az[2]) + kMargin);
}

// The unit normal of the smoothed scalp at (x, y), from its lattice of unnormalised normals; NaN
// with kOffScalp where the scalp has none.
__device__ __forceinline__ void normal_at(const float* __restrict__ nmap,
                                          const ContactMapGeom& g, float x, float y, float (&n)[3],
                                          int& flags) {
    const float fx = fminf(fmaxf((x - g.x0) / g.step, 0.0f), static_cast<float>(g.nx - 1));
    const float fy = fminf(fmaxf((y - g.y0) / g.step, 0.0f), static_cast<float>(g.ny - 1));
    if (fx != (x - g.x0) / g.step || fy != (y - g.y0) / g.step) flags |= kOffNormals;
    const int i = min(static_cast<int>(fx), g.nx - 2), j = min(static_cast<int>(fy), g.ny - 2);
    const float tx = fx - static_cast<float>(i), ty = fy - static_cast<float>(j);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float* p = nmap + (static_cast<std::int64_t>(i) * g.ny + j) * 3 + c;
        const float a = fmaf(ty, p[3] - p[0], p[0]);
        const float b = fmaf(ty, p[3 * g.ny + 3] - p[3 * g.ny], p[3 * g.ny]);
        n[c] = fmaf(tx, b - a, a);
    }
    const float nn = fmaf(n[0], n[0], fmaf(n[1], n[1], n[2] * n[2]));
    // A node no scalp lies under holds zero, so a cell has a normal if any of its corners has.
    if (!(nn > 0.0f)) flags |= kOffScalp;
    const float inv = rsqrtf(nn);
    n[0] *= inv;
    n[1] *= inv;
    n[2] *= inv;
}

__device__ __forceinline__ void rotate_about(const float (&k)[3], float c, float s, float (&v)[3]) {
    const float kv = __fmaf_rn(k[2], v[2], __fmaf_rn(k[1], v[1], k[0] * v[0]));
    // Keep the cross products unfused: fusing one product would round only the other.
    const float x[3] = {k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2],
                        k[0] * v[1] - k[1] * v[0]};
#pragma unroll
    for (int i = 0; i < 3; ++i) v[i] = __fmaf_rn(k[i] * kv, 1.0f - c, __fmaf_rn(x[i], s, v[i] * c));
}

// The coil axes in the map frame for pose (u, v, theta, a, b). With zero tilt the coil's z axis
// is the inward local normal at (u, v), and its handle is the map frame's direction theta carried
// onto the local tangent plane by the smallest rotation that takes the press axis to that normal,
// so theta means the same thing everywhere in the window. The tilt then turns the coil by a about
// its own x axis and b about its own y axis, through its origin.
constexpr float kInvPi = 0.318309886183790671538f;

__device__ __forceinline__ void pose_axes(float u, float v, float theta, float ta, float tb,
                                          const float* __restrict__ nmap,
                                          const ContactMapGeom& ng, float (&x)[3], float (&y)[3],
                                          float (&z)[3], int& flags) {
    float n[3];
    normal_at(nmap, ng, u, v, n, flags);
    // sincospif reduces its argument exactly, so it needs no slow path: sincosf's is a real call,
    // and the values live across it spill to the stack inside the pose's later loops.
    float s, c;
    sincospif(theta * kInvPi, &s, &c);
    // R = I + [k]x + [k]x^2 / (1 + n.z) with k = z_hat x n = (-n.y, n.x, 0) takes z_hat to n.
    const float kx = -n[1], ky = n[0], inv = 1.0f / (1.0f + n[2]);
    const float h0[3] = {c, s, 0.0f};
    // [k]x h = k x h; [k]x^2 h = k (k.h) - h |k|^2.
    const float kh = __fmaf_rn(ky, h0[1], kx * h0[0]);
    const float kk = __fmaf_rn(ky, ky, kx * kx);
    // Keep each difference of two products unfused: fusing one would round only the other.
    const float kxh[3] = {ky * h0[2] - 0.0f * h0[1], 0.0f * h0[0] - kx * h0[2],
                          kx * h0[1] - ky * h0[0]};
    y[0] = __fmaf_rn(kx * kh - h0[0] * kk, inv, h0[0] + kxh[0]);
    y[1] = __fmaf_rn(ky * kh - h0[1] * kk, inv, h0[1] + kxh[1]);
    y[2] = h0[2] + kxh[2] + (0.0f - h0[2] * kk) * inv;
    z[0] = -n[0];
    z[1] = -n[1];
    z[2] = -n[2];
    x[0] = y[1] * z[2] - y[2] * z[1];
    x[1] = y[2] * z[0] - y[0] * z[2];
    x[2] = y[0] * z[1] - y[1] * z[0];
    const float w[3] = {__fmaf_rn(tb, y[0], ta * x[0]), __fmaf_rn(tb, y[1], ta * x[1]),
                        __fmaf_rn(tb, y[2], ta * x[2])};
    const float angle = sqrtf(fmaf(w[0], w[0], fmaf(w[1], w[1], w[2] * w[2])));
    if (angle > 0.0f) {
        const float k[3] = {w[0] / angle, w[1] / angle, w[2] / angle};
        float sa, ca;
        sincospif(angle * kInvPi, &sa, &ca);
        rotate_about(k, ca, sa, x);
        rotate_about(k, ca, sa, y);
        rotate_about(k, ca, sa, z);
    }
}

// The field lattice a dipole at lateral radius rho from the press axis reads: level l spans
// rho < r0 (2^(l+1) - 1) at spacing step0 2^l, so the reciprocity field, which falls off away from
// the target, is sampled finely only where it is large.
__device__ __forceinline__ int field_level(float rho, float r0, int n_levels) {
    const int l = static_cast<int>(floorf(log2f(1.0f + rho / r0)));
    return min(max(l, 0), n_levels - 1);
}

constexpr int kUnsampled = 4;

// A pose is scored by a team of kTeamWarps warps, a whole block: a fixed split, so a pose's
// arithmetic does not depend on how many poses are scored with it. red is the block's shared
// scratch for the team's reductions.
constexpr int kTeamWarps = 8;
constexpr int kTeam = kTeamWarps * kWarp;

template <int W>
struct TeamScratch {
    float h[W];
    int arg[W];
    float e[W][3];
    int flags;
    int n_open;
    int next;
    unsigned short open[kMaxSupers];
};

// The seat of a pose with axes (ax, ay, az) at (u, v): the largest map height less axial offset
// over the contact points. Each group's head-most point, and the n_hints points at hints, bound it
// from below. Each group's box is then bounded from above, and only groups that could hold a higher
// point are opened: a warp takes one, bounds the group's clusters, a lane each, and reads
// those that could, point by point. A warp's running seat never exceeds the pose's, so every
// cluster that holds the highest point is read and the team's maximum is exact, whatever order the
// groups passed in. Hints, points that held up poses close by, tighten the first bound so that
// fewer clusters open; the seat does not depend on them. With arg the point that seats the pose is
// written there.
template <int W>
__device__ __forceinline__ float pose_seat(const SeatArgs& A, float u, float v,
                                           const float (&ax)[3], const float (&ay)[3],
                                           const float (&az)[3], int& flags, TeamScratch<W>& red,
                                           const int* hints = nullptr, int n_hints = 0,
                                           int* arg = nullptr) {
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    const int wt = static_cast<int>(threadIdx.x / kWarp);
    auto exact = [&](int k) {
        const float4 c = __ldg(A.points + k);
        const float wx = fmaf(c.x, ax[0], fmaf(c.y, ay[0], c.z * az[0]));
        const float wy = fmaf(c.x, ax[1], fmaf(c.y, ay[1], c.z * az[1]));
        const float wz = fmaf(c.x, ax[2], fmaf(c.y, ay[2], c.z * az[2]));
        return map_at(A.height, A.g, A.inv_step, u + wx, v + wy, flags) - wz;
    };
    // The highest of (value, point) pairs, the lower point on a tie.
    auto take = [](float& h, int& at, float v, int k) {
        if (v > h || (v == h && k < at)) {
            h = v;
            at = k;
        }
    };
    auto warp_top = [&](float& h, int& at) {
        for (int off = kWarp / 2; off > 0; off /= 2) {
            const float oh = __shfl_xor_sync(kFullWarp, h, off);
            const int oa = __shfl_xor_sync(kFullWarp, at, off);
            take(h, at, oh, oa);
        }
    };
    auto team_top = [&](float& h, int& at) {
        warp_top(h, at);
        if (lane == 0) {
            red.h[wt] = h;
            red.arg[wt] = at;
        }
        __syncthreads();
        for (int w = 0; w < W; ++w) take(h, at, red.h[w], red.arg[w]);
    };
    float h = -CUDART_INF_F;
    int at = INT_MAX;
    // Hints bound the seat far better than the groups' own points, which stand in without them.
    if (n_hints > 0 && hints[0] >= 0) {
        for (int k = threadIdx.x; k < n_hints; k += W * kWarp) {
            // A candidate that could not rest left no point.
            const int p = hints[k];
            if (p >= 0) take(h, at, exact(p), p);
        }
    } else {
        for (int k = threadIdx.x; k < A.n_supers; k += W * kWarp) {
            const int r = __ldg(A.sup_rep + k);
            take(h, at, exact(r), r);
        }
    }
    if (threadIdx.x == 0) red.n_open = red.next = 0;
    team_top(h, at);
    for (int k = threadIdx.x; k < A.n_supers; k += W * kWarp) {
        if (box_bound(A.tiles[1], A.supers + 3 * k, u, v, ax, ay, az, h) > h) {
            red.open[atomicAdd(&red.n_open, 1)] = static_cast<unsigned short>(k);
        }
    }
    __syncthreads();
    const int n_open = red.n_open;
    // Groups differ in how many clusters they open, so warps take them as they finish.
    for (;;) {
        int i = lane == 0 ? atomicAdd(&red.next, 1) : 0;
        i = __shfl_sync(kFullWarp, i, 0);
        if (i >= n_open) break;
        const int sup = red.open[i];
        const int c_lo = __ldg(A.sup_ptr + sup), c_hi = __ldg(A.sup_ptr + sup + 1);
        for (int base = c_lo; base < c_hi; base += kWarp) {
            const int k = base + lane;
            const float bound = k < c_hi
                                    ? box_bound(A.tiles[0], A.clusters + 3 * k, u, v, ax, ay, az, h)
                                    : -CUDART_INF_F;
            // Read here, the ranges cost the warp one wait between them rather than one each.
            int c0 = 0, c1 = 0;
            if (bound > h) {
                c0 = __ldg(A.cl_ptr + k);
                c1 = __ldg(A.cl_ptr + k + 1);
            }
            unsigned queue = __ballot_sync(kFullWarp, bound > h);
            while (queue != 0u) {
                const int src = __ffs(queue) - 1;
                queue &= queue - 1u;
                if (__shfl_sync(kFullWarp, bound, src) <= h) continue;
                const int lo = __shfl_sync(kFullWarp, c0, src);
                const int hi = __shfl_sync(kFullWarp, c1, src);
                float best = -CUDART_INF_F;
                int best_at = INT_MAX;
                for (int j = lo + lane; j < hi; j += kWarp) take(best, best_at, exact(j), j);
                warp_top(best, best_at);
                take(h, at, best, best_at);
            }
        }
    }
    __syncthreads();
    team_top(h, at);
    if (arg != nullptr && threadIdx.x == 0) *arg = at;
    __syncthreads();
    return h;
}

// Floats per field node: its 3 D map-frame components, padded to whole float4s.
template <int D>
__host__ __device__ constexpr int node_floats() {
    return (3 * D + 3) / 4 * 4;
}

// How a pose reads the field: marking the cells it needs, or reading them. Unsampled nodes hold
// NaN, so a read of one shows in the result.
enum class Read { Mark, Value };

// The target functional of a seated pose, didt sum_j m_j . Q_d(s_j), dipoles over the team's lanes,
// Q read trilinearly from the lattices' refinements; every thread ends with the team's sum.
template <int D, Read MODE, int W>
__device__ __forceinline__ void pose_functional(const PoseArgs& A, float u, float v, float h,
                                                const float (&ax)[3], const float (&ay)[3],
                                                const float (&az)[3],
                                                cuda::std::array<double, D>& e, int& flags,
                                                TeamScratch<W>& red) {
    auto place = [&](float cx, float cy, float cz, float (&w)[3]) {
#pragma unroll
        for (int i = 0; i < 3; ++i) w[i] = fmaf(cx, ax[i], fmaf(cy, ay[i], cz * az[i]));
    };
    cuda::std::array<float, D> acc{};
    for (int j = threadIdx.x; j < A.n_dip; j += W * kWarp) {
        float w[3];
        place(__ldg(A.dip_pos + 3 * j), __ldg(A.dip_pos + 3 * j + 1), __ldg(A.dip_pos + 3 * j + 2),
              w);
        const float x = u + w[0], y = v + w[1], z = h + w[2];
        const FieldLevel L = A.levels[field_level(sqrtf(fmaf(x, x, y * y)), A.r0, A.n_levels)];
        const float fx = (x - L.x0) * L.inv, fy = (y - L.y0) * L.inv, fz = (z - L.z0) * L.inv;
        const float ix = floorf(fx), iy = floorf(fy), iz = floorf(fz);
        if (!(ix >= 1.0f && iy >= 1.0f && iz >= 1.0f && ix < static_cast<float>(L.nx - 2) &&
              iy < static_cast<float>(L.ny - 2) && iz < static_cast<float>(L.nz - 2))) {
            flags |= kOffMap;
            continue;
        }
        if constexpr (MODE == Read::Mark) {
            A.need[L.node_off +
                   (static_cast<std::int64_t>(ix) * L.ny + static_cast<int>(iy)) * L.nz +
                   static_cast<int>(iz)] = 1;
        } else {
            constexpr int NF = node_floats<D>();
            const std::int64_t sy = 2 * L.nz - 1;
            const std::int64_t sx = (2 * static_cast<std::int64_t>(L.ny) - 1) * sy;
            // The refinement's cell, kept inside the lattice cell, whose nodes are the ones filled.
            const float gx = 2.0f * (fx - ix), gy = 2.0f * (fy - iy), gz = 2.0f * (fz - iz);
            const float kx = gx >= 1.0f ? 1.0f : 0.0f, ky = gy >= 1.0f ? 1.0f : 0.0f,
                        kz = gz >= 1.0f ? 1.0f : 0.0f;
            const float tx = gx - kx, ty = gy - ky, tz = gz - kz;
            const std::int64_t node = L.fine_off + static_cast<std::int64_t>(2.0f * ix + kx) * sx +
                                      static_cast<std::int64_t>(2.0f * iy + ky) * sy +
                                      static_cast<int>(2.0f * iz + kz);
            float qv[3 * D] = {};
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int bx = (c >> 2) & 1, by = (c >> 1) & 1, bz = c & 1;
                const float wgt =
                    (bx ? tx : 1.0f - tx) * (by ? ty : 1.0f - ty) * (bz ? tz : 1.0f - tz);
                cuda::std::array<float, NF> val;
                load_row<NF>(A.fine + (node + bx * sx + by * sy + bz) * NF, val);
#pragma unroll
                for (int i = 0; i < 3 * D; ++i) qv[i] = fmaf(wgt, val[i], qv[i]);
            }
            float m[3];
            place(__ldg(A.dip_mom + 3 * j), __ldg(A.dip_mom + 3 * j + 1),
                  __ldg(A.dip_mom + 3 * j + 2), m);
#pragma unroll
            for (int d = 0; d < D; ++d) {
                acc[d] += __fmaf_rn(m[2], qv[3 * d + 2],
                                    __fmaf_rn(m[1], qv[3 * d + 1], m[0] * qv[3 * d]));
            }
        }
    }
    // The team's sum, in a fixed order: each warp's by shuffles, then the warps' in order.
    if constexpr (MODE == Read::Value) {
        const int lane = static_cast<int>(threadIdx.x % kWarp);
        const int wt = static_cast<int>(threadIdx.x / kWarp);
        warp_reduce_sum<kWarp>(acc);
        if (lane == 0) {
#pragma unroll
            for (int d = 0; d < D; ++d) red.e[wt][d] = acc[d];
        }
        __syncthreads();
        for (int d = 0; d < D; ++d) {
            double x = 0.0;
            for (int w = 0; w < W; ++w) x += static_cast<double>(red.e[w][d]);
            e[d] = A.didt * x;
        }
        __syncthreads();
    }
}

// The team's flags, OR-ed, in every thread.
template <int W>
__device__ __forceinline__ int team_flags(int flags, TeamScratch<W>& red) {
    for (int off = kWarp / 2; off > 0; off /= 2) flags |= __shfl_xor_sync(kFullWarp, flags, off);
    if (threadIdx.x == 0) red.flags = 0;
    __syncthreads();
    if (threadIdx.x % kWarp == 0 && flags) atomicOr(&red.flags, flags);
    __syncthreads();
    const int f = red.flags;
    __syncthreads();
    return f;
}

template <int D>
__device__ __forceinline__ double objective_of(const cuda::std::array<double, D>& e,
                                               bool magnitude) {
    if (!magnitude) return e[0];
    double s = e[0] * e[0];
    for (int d = 1; d < D; ++d) s = __fma_rn(e[d], e[d], s);
    return sqrt(s);
}

// One team per pose: its seat and its world frame.
__global__ void __launch_bounds__(kTeam, 6)
    contact_pose_kernel(const double* __restrict__ params, ContactFrame frame, SeatArgs A,
                        double* __restrict__ frames, float* __restrict__ seat,
                        int* __restrict__ flags_out) {
    __shared__ TeamScratch<kTeamWarps> red;
    const int pose = static_cast<int>(blockIdx.x);
    const double* p = params + static_cast<std::int64_t>(pose) * 5;
    double* m = frames + static_cast<std::int64_t>(pose) * 16;
    auto fail = [&](int flags) {
        if (threadIdx.x == 0) {
            seat[pose] = CUDART_NAN_F;
            flags_out[pose] = flags;
            for (int k = 0; k < 16; ++k) m[k] = CUDART_NAN;
        }
    };
    // A non-finite pose would index the lattices with garbage.
    if (!(isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]) && isfinite(p[3]) && isfinite(p[4]))) {
        fail(kOffMap);
        return;
    }
    const float u = static_cast<float>(p[0]), v = static_cast<float>(p[1]);
    int flags = 0;
    float ax[3], ay[3], az[3];
    pose_axes(u, v, static_cast<float>(p[2]), static_cast<float>(p[3]), static_cast<float>(p[4]),
              A.nmap, A.ng, ax, ay, az, flags);
    if (flags & kOffScalp) {
        fail(flags);
        return;
    }
    const float h = pose_seat(A, u, v, ax, ay, az, flags, red);
    flags = team_flags(flags, red);
    if (threadIdx.x != 0) return;
    seat[pose] = h;
    flags_out[pose] = flags;
    // Map-frame axes and origin to world: columns t1, t2, n0 and the scalp origin.
    const double org[3] = {static_cast<double>(u), static_cast<double>(v), static_cast<double>(h)};
    const float* cols[3] = {ax, ay, az};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const float* a = cols[c];
            m[r * 4 + c] =
                __fma_rn(frame.n0[r], a[2], __fma_rn(frame.t2[r], a[1], frame.t1[r] * a[0]));
        }
        m[r * 4 + 3] = __fma_rn(
            frame.n0[r], org[2],
            __fma_rn(frame.t2[r], org[1], __fma_rn(frame.t1[r], org[0], frame.origin[r])));
        m[12 + r] = 0.0;
    }
    m[15] = 1.0;
}

// One team per pose: seat, then the functional, or with Read::Mark only the corners it needs.
// With seat_in, the seats a previous pass found for the same poses are taken as they are.
template <int D, Read MODE>
__global__ void __launch_bounds__(kTeam, 6)
    contact_evaluate_kernel(const double* __restrict__ params, PoseArgs A,
                            const float* __restrict__ seat_in, double* __restrict__ out,
                            float* __restrict__ seat, int* __restrict__ flags_out) {
    __shared__ TeamScratch<kTeamWarps> red;
    const int pose = static_cast<int>(blockIdx.x);
    const double* p = params + static_cast<std::int64_t>(pose) * 5;
    const float u = static_cast<float>(p[0]), v = static_cast<float>(p[1]);
    int flags = 0;
    float ax[3], ay[3], az[3];
    pose_axes(u, v, static_cast<float>(p[2]), static_cast<float>(p[3]),
              static_cast<float>(p[4]), A.nmap, A.ng, ax, ay, az, flags);
    float h = -CUDART_INF_F;
    if (!(flags & kOffScalp)) {
        h = seat_in != nullptr ? seat_in[pose] : pose_seat(A, u, v, ax, ay, az, flags, red);
    }
    if (!(h > -CUDART_INF_F)) {
        if (threadIdx.x == 0) {
            if constexpr (MODE == Read::Value) {
#pragma unroll
                for (int d = 0; d < D; ++d) out[static_cast<std::int64_t>(pose) * D + d] = CUDART_NAN;
            }
            seat[pose] = CUDART_NAN_F;
            flags_out[pose] = kOffScalp;
        }
        return;
    }
    cuda::std::array<double, D> e;
    pose_functional<D, MODE, kTeamWarps>(A, u, v, h, ax, ay, az, e, flags, red);
    flags = team_flags(flags, red);
    if (threadIdx.x == 0) {
        if constexpr (MODE == Read::Value) {
#pragma unroll
            for (int d = 0; d < D; ++d) out[static_cast<std::int64_t>(pose) * D + d] = e[d];
        }
        seat[pose] = h;
        flags_out[pose] = flags;
    }
}

// An evolution search per run: CMA-ES (Hansen and Ostermeier 2001) over the five pose parameters,
// lam candidates per generation. The objective is the least of many smooth functions, one per
// contact point that can carry the coil, so its maxima are corners where several meet and a
// gradient there describes one of them only. CMA-ES ranks its candidates, so it needs no slope,
// and it fits its covariance to the ridges the corners lie on.
//
// A run searches in mm: the coil's hotspot across the press axis, then the handle angle and the two
// tilts times a lever, so that a unit step in any coordinate moves the coil's dipoles about 1 mm.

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
// The weighted mean step and the upper triangle of the weighted outer products.
constexpr int kMoments = kDim + kDim * (kDim + 1) / 2;
constexpr int kEvolveBlock = 128;

// A run's distribution (mean, step size sigma, covariance and its lower Cholesky factor, and its
// width, the largest standard deviation of a coordinate), its evolution paths, the best point it
// has scored, the points that seated the last generation's best candidates (-1 before the first),
// and each generation's candidates and scores.
struct EvolveState {
    float* mean;
    float* sigma;
    float* cov;
    float* factor;
    float* width;
    float* path_c;
    float* path_s;
    float* best_x;
    double* best_f;
    int* gen;
    int* done;
    int* flags;
    int* contact;
    float* cand;
    double* score;
    int* cand_contact;
};

struct EvolveConsts {
    int lam;
    int mu;
    float sum_w;
    float mu_eff;
    float c_c;
    float c_s;
    float log_keep_s;
    float c_1;
    float c_mu;
    float damps;
    float chi;
    float sigma_stop;
    int max_gen;
    unsigned seed;
    unsigned search;
    float lever;
    float window;
    float hx;
    float hy;
    float cap;
};

// One team per candidate: block b draws candidate b % lam of run b / lam from the run's
// distribution, pulls it back into the window and under the tilt cap, and scores it. A candidate
// that cannot rest on the scalp scores -inf, so it ranks last and its run goes on. The field is
// read unchecked: an unsampled node holds NaN, so a NaN score flags the run, which then waits.
// With Read::Mark the waiting runs' candidates mark the cells they read and nothing is scored.
template <int D, Read MODE>
__global__ void __launch_bounds__(kTeam, 6)
    evolve_score_kernel(EvolveState S, EvolveConsts K, PoseArgs A, bool magnitude) {
    __shared__ TeamScratch<kTeamWarps> red;
    __shared__ float pose[kDim];
    const int run = static_cast<int>(blockIdx.x) / K.lam;
    const int k = static_cast<int>(blockIdx.x) % K.lam;
    const bool waiting = (S.flags[run] & kUnsampled) != 0;
    if (S.done[run] || waiting != (MODE == Read::Mark)) return;
    if (threadIdx.x == 0) {
        float z[6];
        for (int j = 0; j < 3; ++j) {
            unsigned c[4] = {static_cast<unsigned>(run), static_cast<unsigned>(S.gen[run]),
                             static_cast<unsigned>(k), static_cast<unsigned>(j)};
            philox(c, K.seed, K.search);
            normal_pair(c[0], c[1], z[2 * j], z[2 * j + 1]);
        }
        const float* l = S.factor + run * (kDim * kDim);
        const float sigma = S.sigma[run];
        float q[kDim];
        for (int i = 0; i < kDim; ++i) {
            float t = 0.0f;
            for (int j = 0; j <= i; ++j) t = __fmaf_rn(l[i * kDim + j], z[j], t);
            q[i] = __fmaf_rn(sigma, t, S.mean[run * kDim + i]);
        }
        const float rho = sqrtf(__fmaf_rn(q[1], q[1], q[0] * q[0]));
        if (rho > K.window) {
            q[0] *= K.window / rho;
            q[1] *= K.window / rho;
        }
        const float tilt = sqrtf(__fmaf_rn(q[4], q[4], q[3] * q[3])) / K.lever;
        if (tilt > K.cap) {
            q[3] *= K.cap / tilt;
            q[4] *= K.cap / tilt;
        }
        const float theta = q[2] / K.lever;
        float sh, ch;
        sincospif(theta * kInvPi, &sh, &ch);
        // Keep the rotation's products unfused, so that turning by -theta mirrors theta exactly.
        pose[0] = q[0] - (ch * K.hx - sh * K.hy);
        pose[1] = q[1] - (sh * K.hx + ch * K.hy);
        pose[2] = theta;
        pose[3] = q[3] / K.lever;
        pose[4] = q[4] / K.lever;
        if constexpr (MODE == Read::Value) {
            for (int i = 0; i < kDim; ++i) {
                S.cand[static_cast<std::int64_t>(blockIdx.x) * kDim + i] = q[i];
            }
        }
    }
    __syncthreads();
    const float u = pose[0], v = pose[1];
    int flags = 0;
    float ax[3], ay[3], az[3];
    pose_axes(u, v, pose[2], pose[3], pose[4], A.nmap, A.ng, ax, ay, az, flags);
    float h = -CUDART_INF_F;
    if (!(flags & kOffScalp)) {
        h = pose_seat(A, u, v, ax, ay, az, flags, red, S.contact + run * kHints, kHints,
                      MODE == Read::Mark ? nullptr : S.cand_contact + blockIdx.x);
    }
    if (!(h > -CUDART_INF_F)) {
        if constexpr (MODE == Read::Value) {
            if (threadIdx.x == 0) {
                S.score[blockIdx.x] = -CUDART_INF;
                S.cand_contact[blockIdx.x] = -1;
            }
        }
        return;
    }
    cuda::std::array<double, D> e;
    pose_functional<D, MODE, kTeamWarps>(A, u, v, h, ax, ay, az, e, flags, red);
    flags = team_flags(flags, red);
    if constexpr (MODE == Read::Value) {
        if (threadIdx.x == 0) {
            const double f = objective_of<D>(e, magnitude);
            if (isnan(f)) flags |= kUnsampled;
            S.score[blockIdx.x] = flags ? -CUDART_INF : f;
            if (flags) atomicOr(S.flags + run, flags);
        }
    }
}

// One block per run: its threads rank the generation's scores and sum the best half's weighted
// steps and outer products, added in a fixed order, and thread 0 moves the distribution. The
// step-size path takes the mean step through the inverse of the covariance's Cholesky factor
// (Krause et al. 2016), so no eigenvectors are needed. A run whose generation read an unsampled
// node is left as it was, to be scored again. A run is done when its width falls below sigma_stop,
// or after max_gen generations.
__global__ void __launch_bounds__(kEvolveBlock)
    evolve_update_kernel(EvolveState S, EvolveConsts K) {
    __shared__ float part[kEvolveBlock / kWarp][kMoments];
    __shared__ int top;
    const int run = static_cast<int>(blockIdx.x);
    if (S.done[run]) return;
    if (S.flags[run]) {
        // Anything but an unsampled node is a fault the search cannot resume from.
        if (threadIdx.x == 0 && (S.flags[run] & ~kUnsampled)) S.done[run] = 1;
        return;
    }
    const double* score = S.score + static_cast<std::int64_t>(run) * K.lam;
    const float* cand = S.cand + static_cast<std::int64_t>(run) * K.lam * kDim;
    float* mean = S.mean + run * kDim;
    const float sigma = S.sigma[run], inv_sigma = 1.0f / sigma;
    cuda::std::array<float, kMoments> acc{};
    for (int k = threadIdx.x; k < K.lam; k += kEvolveBlock) {
        const double s = score[k];
        int rank = 0;
        for (int j = 0; j < K.lam; ++j) {
            const double t = score[j];
            rank += (t > s || (t == s && j < k)) ? 1 : 0;
        }
        if (rank == 0) top = k;
        if (rank < kHints) {
            S.contact[run * kHints + rank] =
                S.cand_contact[static_cast<std::int64_t>(run) * K.lam + k];
        }
        if (rank >= K.mu) continue;
        const float w =
            logf((static_cast<float>(K.mu) + 0.5f) / (static_cast<float>(rank) + 1.0f)) / K.sum_w;
        float y[kDim];
        for (int i = 0; i < kDim; ++i) y[i] = (cand[k * kDim + i] - mean[i]) * inv_sigma;
        int at = kDim;
#pragma unroll
        for (int i = 0; i < kDim; ++i) {
            acc[i] += w * y[i];
#pragma unroll
            for (int j = i; j < kDim; ++j, ++at) acc[at] = __fmaf_rn(w * y[i], y[j], acc[at]);
        }
    }
    warp_reduce_sum<kWarp>(acc);
    if (threadIdx.x % kWarp == 0) {
#pragma unroll
        for (int t = 0; t < kMoments; ++t) part[threadIdx.x / kWarp][t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float sum[kMoments] = {};
    for (int w = 0; w < kEvolveBlock / kWarp; ++w) {
        for (int t = 0; t < kMoments; ++t) sum[t] += part[w][t];
    }
    if (score[top] > S.best_f[run]) {
        S.best_f[run] = score[top];
        for (int i = 0; i < kDim; ++i) S.best_x[run * kDim + i] = cand[top * kDim + i];
    }

    float* l = S.factor + run * (kDim * kDim);
    float* cov = S.cov + run * (kDim * kDim);
    float* pc = S.path_c + run * kDim;
    float* ps = S.path_s + run * kDim;
    const int gen = S.gen[run];
    // The mean step through the factor's inverse, by forward substitution.
    float white[kDim];
    float norm2 = 0.0f;
    for (int i = 0; i < kDim; ++i) {
        float t = sum[i];
        for (int j = 0; j < i; ++j) t = __fmaf_rn(-l[i * kDim + j], white[j], t);
        white[i] = t / l[i * kDim + i];
        ps[i] = __fmaf_rn(sqrtf(K.c_s * (2.0f - K.c_s) * K.mu_eff), white[i],
                          (1.0f - K.c_s) * ps[i]);
        norm2 = __fmaf_rn(ps[i], ps[i], norm2);
    }
    const float norm = sqrtf(norm2);
    const float faded = expf(2.0f * static_cast<float>(gen + 1) * K.log_keep_s);
    const bool grow = norm / sqrtf(1.0f - faded) / K.chi < 1.4f + 2.0f / (kDim + 1.0f);
    for (int i = 0; i < kDim; ++i) {
        pc[i] = __fmaf_rn(grow ? sqrtf(K.c_c * (2.0f - K.c_c) * K.mu_eff) : 0.0f, sum[i],
                          (1.0f - K.c_c) * pc[i]);
    }
    const float keep = 1.0f - K.c_1 - K.c_mu + (grow ? 0.0f : K.c_1 * K.c_c * (2.0f - K.c_c));
    int at = kDim;
    float widest = 0.0f;
    for (int i = 0; i < kDim; ++i) {
        for (int j = i; j < kDim; ++j) {
            const float c = __fmaf_rn(K.c_mu, sum[at++],
                                      __fmaf_rn(K.c_1 * pc[i], pc[j], keep * cov[i * kDim + j]));
            cov[i * kDim + j] = cov[j * kDim + i] = c;
        }
        widest = fmaxf(widest, cov[i * kDim + i]);
        mean[i] = __fmaf_rn(sigma, sum[i], mean[i]);
    }
    for (int i = 0; i < kDim; ++i) {
        for (int j = 0; j <= i; ++j) {
            float t = cov[i * kDim + j];
            for (int k = 0; k < j; ++k) t = __fmaf_rn(-l[i * kDim + k], l[j * kDim + k], t);
            // A pivot lost to rounding keeps the factor finite; the covariance's own update
            // restores it.
            l[i * kDim + j] = i == j ? sqrtf(fmaxf(t, 1e-10f * widest)) : t / l[j * kDim + j];
        }
    }
    const float next = sigma * expf((K.c_s / K.damps) * (norm / K.chi - 1.0f));
    const float width = next * sqrtf(widest);
    S.sigma[run] = next;
    S.width[run] = width;
    S.gen[run] = gen + 1;
    // A distribution that is no longer finite has nothing left to draw.
    S.done[run] = (!(width >= K.sigma_stop) || gen + 1 >= K.max_gen) ? 1 : 0;
}

constexpr std::array kFieldDirections = {1, 3};

}  // namespace

void launch_contact_map(const float* verts, const float* normals, int n_tri,
                        const ContactMapGeom& g, float clearance, unsigned* bits, float* height,
                        cudaStream_t stream) {
    const std::int64_t n = static_cast<std::int64_t>(g.nx) * g.ny;
    check_cuda(cudaMemsetAsync(bits, 0, static_cast<std::size_t>(n) * sizeof(unsigned), stream),
               "contact_map", "memset");
    launch_threads(static_cast<std::int64_t>(n_tri) * kWarp, contact_map_kernel, stream, verts,
                   normals, n_tri, g, clearance, bits);
    launch_threads(n, contact_map_finish_kernel, stream, bits, n, height);
}

void launch_contact_tiles(const float* height, const ContactMapGeom& g, const ContactMapGeom& t,
                          int half, float* planes, float* tops, cudaStream_t stream) {
    launch_threads(static_cast<std::int64_t>(t.nx) * t.ny * kBlock, contact_tiles_kernel, stream,
                   height, g, t, half, reinterpret_cast<float4*>(planes), tops);
}

void launch_contact_pose(const double* params, int n_poses, const ContactFrame& frame,
                         const SeatArgs& args, double* frames, float* seat, int* flags,
                         cudaStream_t stream) {
    if (n_poses <= 0) return;
    contact_pose_kernel<<<n_poses, kTeam, 0, stream>>>(params, frame, args, frames, seat, flags);
}

void launch_contact_evaluate(const double* params, int n_poses, const PoseArgs& args,
                             int n_dir, bool mark, const float* seat_in, double* out, float* seat,
                             int* flags, cudaStream_t stream) {
    dispatch<kFieldDirections>(n_dir, "contact_evaluate: n_dir must be 1 or 3", [&]<int D>() {
        if (n_poses <= 0) return;
        if (mark) {
            contact_evaluate_kernel<D, Read::Mark>
                <<<n_poses, kTeam, 0, stream>>>(params, args, seat_in, out, seat, flags);
        } else {
            contact_evaluate_kernel<D, Read::Value>
                <<<n_poses, kTeam, 0, stream>>>(params, args, seat_in, out, seat, flags);
        }
    });
}

void launch_contact_evolve(float* mean, float* sigma, float* cov, float* factor, float* width,
                           float* path_c, float* path_s, float* best_x, double* best_f, int* gen,
                           int* done, int* flags, int* contact, float* cand, double* score,
                           int* cand_contact, int n_runs, int lam, const PoseArgs& args, int n_dir,
                           bool magnitude, double lever, double cap, double window, double hx,
                           double hy, double sigma_stop, int max_gen, unsigned seed,
                           unsigned search, int n_gen, bool mark, cudaStream_t stream) {
    if (n_runs <= 0) return;
    if (lam < kHints) {
        throw std::invalid_argument("contact_evolve: a generation needs 8 candidates");
    }
    EvolveState S{mean,   sigma, cov,  factor, width,   path_c, path_s, best_x,
                  best_f, gen,   done, flags,  contact, cand,   score,  cand_contact};
    // Hansen's default strategy parameters for lam candidates in kDim dimensions.
    EvolveConsts K{};
    K.lam = lam;
    K.mu = lam / 2;
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < K.mu; ++i) {
        const double w = std::log(K.mu + 0.5) - std::log(i + 1.0);
        sum += w;
        sum2 += w * w;
    }
    const double n = kDim, mu_eff = sum * sum / sum2;
    const double c_s = (mu_eff + 2.0) / (n + mu_eff + 5.0);
    const double c_1 = 2.0 / ((n + 1.3) * (n + 1.3) + mu_eff);
    K.sum_w = static_cast<float>(sum);
    K.mu_eff = static_cast<float>(mu_eff);
    K.c_c = static_cast<float>((4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n));
    K.c_s = static_cast<float>(c_s);
    K.log_keep_s = static_cast<float>(std::log(1.0 - c_s));
    K.c_1 = static_cast<float>(c_1);
    K.c_mu = static_cast<float>(std::min(
        1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) * (n + 2.0) + mu_eff)));
    K.damps = static_cast<float>(
        1.0 + 2.0 * std::max(0.0, std::sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_s);
    K.chi = static_cast<float>(std::sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)));
    K.sigma_stop = static_cast<float>(sigma_stop);
    K.max_gen = max_gen;
    K.seed = seed;
    K.search = search;
    K.lever = static_cast<float>(lever);
    K.window = static_cast<float>(window);
    K.hx = static_cast<float>(hx);
    K.hy = static_cast<float>(hy);
    K.cap = static_cast<float>(cap);
    const unsigned teams = static_cast<unsigned>(n_runs) * static_cast<unsigned>(lam);
    dispatch<kFieldDirections>(n_dir, "contact_evolve: n_dir must be 1 or 3", [&]<int D>() {
        if (mark) {
            evolve_score_kernel<D, Read::Mark><<<teams, kTeam, 0, stream>>>(S, K, args, magnitude);
            return;
        }
        for (int it = 0; it < n_gen; ++it) {
            evolve_score_kernel<D, Read::Value><<<teams, kTeam, 0, stream>>>(S, K, args, magnitude);
            evolve_update_kernel<<<n_runs, kEvolveBlock, 0, stream>>>(S, K);
        }
    });
}

int field_node_floats(int n_dir) {
    int r = 0;
    dispatch<kFieldDirections>(n_dir, "field: n_dir must be 1 or 3",
                               [&]<int D>() { r = node_floats<D>(); });
    return r;
}

namespace {

// Closest points c1, c2 between segments p1-q1 and p2-q2 (Ericson 5.1.9); returns the squared
// distance.
__device__ float seg_seg_d2(const float3 p1, const float3 q1, const float3 p2, const float3 q2,
                            float3& c1, float3& c2) {
    auto sub = [](float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); };
    auto dot = [](float3 a, float3 b) {
        return __fmaf_rn(a.z, b.z, __fmaf_rn(a.y, b.y, a.x * b.x));
    };
    const float3 d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
    const float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s, t;
    if (a <= 1e-12f && e <= 1e-12f) {
        s = t = 0.0f;
    } else if (a <= 1e-12f) {
        s = 0.0f;
        t = fminf(fmaxf(f / e, 0.0f), 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= 1e-12f) {
            t = 0.0f;
            s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
        } else {
            // Keep both products of each difference unfused: fusing one would round only the other.
            const float b = dot(d1, d2), denom = a * e - b * b;
            s = denom != 0.0f ? fminf(fmaxf((b * f - c * e) / denom, 0.0f), 1.0f) : 0.0f;
            t = __fmaf_rn(b, s, f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = fminf(fmaxf((b - c) / a, 0.0f), 1.0f);
            }
        }
    }
    c1 = make_float3(__fmaf_rn(d1.x, s, p1.x), __fmaf_rn(d1.y, s, p1.y),
                     __fmaf_rn(d1.z, s, p1.z));
    c2 = make_float3(__fmaf_rn(d2.x, t, p2.x), __fmaf_rn(d2.y, t, p2.y),
                     __fmaf_rn(d2.z, t, p2.z));
    const float3 d = sub(c1, c2);
    return dot(d, d);
}

// Squared distance from p to triangle (a, b, c) and the closest point q on it (Ericson 5.1.5).
__device__ float pt_tri_d2(const float3 p, const float3 a, const float3 b, const float3 c,
                           float3& q) {
    auto sub = [](float3 x, float3 y) { return make_float3(x.x - y.x, x.y - y.y, x.z - y.z); };
    auto dot = [](float3 x, float3 y) {
        return __fmaf_rn(x.z, y.z, __fmaf_rn(x.y, y.y, x.x * y.x));
    };
    const float3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    const float3 bp = sub(p, b);
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    const float3 cp = sub(p, c);
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    // Keep both products of each difference unfused: fusing one would round only the other.
    const float vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    if (d1 <= 0.0f && d2 <= 0.0f) {
        q = a;
    } else if (d3 >= 0.0f && d4 <= d3) {
        q = b;
    } else if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        q = make_float3(__fmaf_rn(v, ab.x, a.x), __fmaf_rn(v, ab.y, a.y), __fmaf_rn(v, ab.z, a.z));
    } else if (d6 >= 0.0f && d5 <= d6) {
        q = c;
    } else if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        q = make_float3(__fmaf_rn(w, ac.x, a.x), __fmaf_rn(w, ac.y, a.y), __fmaf_rn(w, ac.z, a.z));
    } else if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        q = make_float3(__fmaf_rn(w, c.x - b.x, b.x), __fmaf_rn(w, c.y - b.y, b.y),
                        __fmaf_rn(w, c.z - b.z, b.z));
    } else {
        const float denom = 1.0f / (va + vb + vc);
        const float v = vb * denom, w = vc * denom;
        q = make_float3(__fmaf_rn(ac.x, w, __fmaf_rn(ab.x, v, a.x)),
                        __fmaf_rn(ac.y, w, __fmaf_rn(ab.y, v, a.y)),
                        __fmaf_rn(ac.z, w, __fmaf_rn(ab.z, v, a.z)));
    }
    const float3 d = sub(p, q);
    return dot(d, d);
}

// Squared distance between triangles s and t, and the closest points cs on s and ct on t: zero
// when they cross, else the least of the six vertex-face and nine edge-edge distances.
__device__ float tri_tri_d2(const float3 (&s)[3], const float3 (&t)[3], float3& cs, float3& ct) {
    float m = CUDART_INF_F;
    float3 a, b;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float d = seg_seg_d2(s[i], s[(i + 1) % 3], t[j], t[(j + 1) % 3], a, b);
            if (d < m) {
                m = d;
                cs = a;
                ct = b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        float d = pt_tri_d2(s[i], t[0], t[1], t[2], b);
        if (d < m) {
            m = d;
            cs = s[i];
            ct = b;
        }
        d = pt_tri_d2(t[i], s[0], s[1], s[2], a);
        if (d < m) {
            m = d;
            cs = a;
            ct = t[i];
        }
    }
    // Two triangles that cross have an edge of one through the other, which the distances above
    // miss only when it pierces the interior: test each edge against the other's plane.
    auto pierces = [](float3 p, float3 q, const float3 (&tr)[3]) {
        const float3 e1 = make_float3(tr[1].x - tr[0].x, tr[1].y - tr[0].y, tr[1].z - tr[0].z);
        const float3 e2 = make_float3(tr[2].x - tr[0].x, tr[2].y - tr[0].y, tr[2].z - tr[0].z);
        // Keep the cross products unfused: fusing one product would round only the other.
        const float3 n = make_float3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z,
                                     e1.x * e2.y - e1.y * e2.x);
        const float dp = __fmaf_rn(n.z, p.z - tr[0].z,
                                   __fmaf_rn(n.y, p.y - tr[0].y, n.x * (p.x - tr[0].x)));
        const float dq = __fmaf_rn(n.z, q.z - tr[0].z,
                                   __fmaf_rn(n.y, q.y - tr[0].y, n.x * (q.x - tr[0].x)));
        if ((dp > 0.0f) == (dq > 0.0f) || dp == dq) return false;
        const float t = dp / (dp - dq);
        const float3 x = make_float3(__fmaf_rn(t, q.x - p.x, p.x), __fmaf_rn(t, q.y - p.y, p.y),
                                     __fmaf_rn(t, q.z - p.z, p.z));
        float3 unused;
        return pt_tri_d2(x, tr[0], tr[1], tr[2], unused) <= 1e-12f;
    };
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (pierces(s[i], s[(i + 1) % 3], t) || pierces(t[i], t[(i + 1) % 3], s)) return 0.0f;
    }
    return m;
}

// For one pose's casing triangle per warp: its least distance to the scalp and the unit vector
// from the scalp's closest point to its own, over the scalp triangles binned in the cells its
// bounding box, grown by reach, overlaps. Coordinates are mm about the bins' origin, so fp32 keeps
// a few nanometres. A triangle with nothing in reach gets distance inf. Ties within a warp go to
// the lowest lane, so the result does not depend on timing.
//
// Each bin entry carries its triangle's bounding sphere, so the scan reads one float4 per entry in
// bin order. Most entries fall to the spheres' distance; the rest to the distance from the scalp
// sphere's centre to the casing triangle, less its radius, before the triangle-triangle distance,
// which costs some fifteen times as much. Both are lower bounds, checked against the warp's best
// so far, so the pair that holds the least distance is always measured.
// The least distance of one casing triangle s (bin-relative, bounding box lo..hi) to the scalp
// within reach, and the unit vector from the scalp's closest point to its own, for the whole warp.
__device__ __forceinline__ float4 triangle_clearance(const float3 (&s)[3], const float (&lo)[3],
                                                    const float (&hi)[3], int lane,
                                                    const float* __restrict__ scalp,
                                                    const float* __restrict__ scalp_n,
                                                    const int* __restrict__ cell_ptr,
                                                    const int* __restrict__ cell_tri,
                                                    const float4* __restrict__ sphere,
                                                    const ScalpBins& bins, float reach) {
    int c0[3], c1[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        c0[r] = max(static_cast<int>(floorf((lo[r] - reach) / bins.size)), 0);
        c1[r] = min(static_cast<int>(floorf((hi[r] + reach) / bins.size)), bins.n[r] - 1);
    }
    // A pair whose bounding spheres lie farther apart than the reach, or than the warp's best,
    // cannot matter, and costs a few instructions instead of a triangle-triangle distance.
    const float3 sc = make_float3((s[0].x + s[1].x + s[2].x) * (1.0f / 3.0f),
                                  (s[0].y + s[1].y + s[2].y) * (1.0f / 3.0f),
                                  (s[0].z + s[1].z + s[2].z) * (1.0f / 3.0f));
    float sr2 = 0.0f;
#pragma unroll
    for (int v = 0; v < 3; ++v) {
        const float dx = s[v].x - sc.x, dy = s[v].y - sc.y, dz = s[v].z - sc.z;
        sr2 = fmaxf(sr2, fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
    }
    const float sr = sqrtf(sr2);
    float bd = CUDART_INF_F;
    float bw = CUDART_INF_F;
    float3 va = make_float3(0.0f, 0.0f, 0.0f);
    // A triangle wholly past the bins in any axis has no scalp in reach.
    const bool inside = c0[0] <= c1[0] && c0[1] <= c1[1] && c0[2] <= c1[2];
    for (int x = c0[0]; inside && x <= c1[0]; ++x) {
        for (int y = c0[1]; y <= c1[1]; ++y) {
            // A column's cells are consecutive, so its triangles are one range.
            const int cell = (x * bins.n[1] + y) * bins.n[2];
            const int k_hi = __ldg(cell_ptr + cell + c1[2] + 1);
            for (int base = __ldg(cell_ptr + cell + c0[2]); base < k_hi; base += kWarp) {
                const int k = base + lane;
                // The margin keeps rounding in the bounds from dropping a pair at the limit.
                const float lim = fminf(reach, bw) + 1e-4f;
                if (k < k_hi) {
                    const float4 sp = __ldg(sphere + k);
                    const float dx = sp.x - sc.x, dy = sp.y - sc.y, dz = sp.z - sc.z;
                    float3 unused;
                    if (sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz))) - sr - sp.w <= lim &&
                        sqrtf(pt_tri_d2(make_float3(sp.x, sp.y, sp.z), s[0], s[1], s[2],
                                        unused)) -
                                sp.w <=
                            lim) {
                        const int tri = __ldg(cell_tri + k);
                        const float* tp = scalp + 9 * static_cast<std::int64_t>(tri);
                        float3 t[3];
#pragma unroll
                        for (int v = 0; v < 3; ++v) {
                            t[v] = make_float3(__ldg(tp + 3 * v), __ldg(tp + 3 * v + 1),
                                               __ldg(tp + 3 * v + 2));
                        }
                        float3 a, b;
                        const float d = sqrtf(tri_tri_d2(s, t, a, b));
                        if (d < bd) {
                            bd = d;
                            va = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
                            // Triangles that touch or cross have no separating vector: push the
                            // casing out along the scalp's outward normal.
                            if (fmaf(va.x, va.x, fmaf(va.y, va.y, va.z * va.z)) <= 1e-12f) {
                                va = make_float3(__ldg(scalp_n + 3 * tri),
                                                 __ldg(scalp_n + 3 * tri + 1),
                                                 __ldg(scalp_n + 3 * tri + 2));
                            }
                        }
                    }
                }
                bw = bd;
                for (int off = kWarp / 2; off > 0; off /= 2)
                    bw = fminf(bw, __shfl_xor_sync(kFullWarp, bw, off));
            }
        }
    }
    int win = lane;
    for (int off = kWarp / 2; off > 0; off /= 2) {
        const float od = __shfl_xor_sync(kFullWarp, bd, off);
        const int ow = __shfl_xor_sync(kFullWarp, win, off);
        if (od < bd || (od == bd && ow < win)) {
            bd = od;
            win = ow;
        }
    }
    const float vx = __shfl_sync(kFullWarp, va.x, win), vy = __shfl_sync(kFullWarp, va.y, win),
                vz = __shfl_sync(kFullWarp, va.z, win);
    const float len = sqrtf(__fmaf_rn(vz, vz, __fmaf_rn(vy, vy, vx * vx)));
    return bd <= reach && len > 0.0f ? make_float4(bd, vx / len, vy / len, vz / len)
                                     : make_float4(CUDART_INF_F, 0.0f, 0.0f, 0.0f);
}

// The casing triangle ct of the pose `frame` in bin-relative mm, and its bounding box.
__device__ __forceinline__ void place_casing(const double* frame, const float* casing, int ct,
                                             const ScalpBins& bins, float3 (&s)[3],
                                             float (&lo)[3], float (&hi)[3]) {
    const float org[3] = {static_cast<float>(frame[3] - bins.origin[0]),
                          static_cast<float>(frame[7] - bins.origin[1]),
                          static_cast<float>(frame[11] - bins.origin[2])};
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        lo[r] = CUDART_INF_F;
        hi[r] = -CUDART_INF_F;
    }
#pragma unroll
    for (int v = 0; v < 3; ++v) {
        const float* p = casing + 9 * ct + 3 * v;
        float w[3];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            w[r] = __fmaf_rn(static_cast<float>(frame[4 * r + 2]), p[2],
                             __fmaf_rn(static_cast<float>(frame[4 * r + 1]), p[1],
                                       static_cast<float>(frame[4 * r]) * p[0])) +
                   org[r];
            lo[r] = fminf(lo[r], w[r]);
            hi[r] = fmaxf(hi[r], w[r]);
        }
        s[v] = make_float3(w[0], w[1], w[2]);
    }
}

// Most of a coil lies far from the scalp. A warp takes kWarp consecutive casing triangles of one
// pose, a lane each, and tests their bounding sphere against the scalp spheres in reach: near[]
// marks the runs that have one, and the others' triangles get distance inf here.
__global__ void __launch_bounds__(kBlock)
    casing_cull_kernel(const double* __restrict__ frame, const float* __restrict__ casing,
                       int n_casing, const int* __restrict__ cell_ptr,
                       const float4* __restrict__ sphere, ScalpBins bins, float reach,
                       const unsigned char* __restrict__ active,
                       unsigned char* __restrict__ near_run, float4* __restrict__ out) {
    const int run = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
    const int first = run * kWarp;
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    if (first >= n_casing) return;
    const int count = min(kWarp, n_casing - first);
    frame += 16 * blockIdx.y;
    out += static_cast<std::int64_t>(blockIdx.y) * n_casing;
    float3 s[3];
    float lo[3], hi[3];
    place_casing(frame, casing, first + min(lane, count - 1), bins, s, lo, hi);
    // A triangle left out of this pass is known clear and adds nothing to the run's sphere.
    const bool on = lane < count && (active == nullptr || active[first + lane]);
    if (!on) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            lo[r] = CUDART_INF_F;
            hi[r] = -CUDART_INF_F;
        }
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        for (int off = kWarp / 2; off > 0; off /= 2) {
            lo[r] = fminf(lo[r], __shfl_xor_sync(kFullWarp, lo[r], off));
            hi[r] = fmaxf(hi[r], __shfl_xor_sync(kFullWarp, hi[r], off));
        }
    }
    const float3 gc = make_float3(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]),
                                  0.5f * (lo[2] + hi[2]));
    const float gr = 0.5f * sqrtf(__fmaf_rn(hi[2] - lo[2], hi[2] - lo[2],
                                            __fmaf_rn(hi[1] - lo[1], hi[1] - lo[1],
                                                      (hi[0] - lo[0]) * (hi[0] - lo[0]))));
    int c0[3], c1[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        c0[r] = max(static_cast<int>(floorf((lo[r] - reach) / bins.size)), 0);
        c1[r] = min(static_cast<int>(floorf((hi[r] + reach) / bins.size)), bins.n[r] - 1);
    }
    bool near = false;
    const bool inside = c0[0] <= c1[0] && c0[1] <= c1[1] && c0[2] <= c1[2];
    for (int x = c0[0]; inside && !near && x <= c1[0]; ++x) {
        for (int y = c0[1]; !near && y <= c1[1]; ++y) {
            const int cell = (x * bins.n[1] + y) * bins.n[2];
            const int k_hi = __ldg(cell_ptr + cell + c1[2] + 1);
            for (int base = __ldg(cell_ptr + cell + c0[2]); !near && base < k_hi;
                 base += kWarp) {
                bool hit = false;
                if (base + lane < k_hi) {
                    const float4 sp = __ldg(sphere + base + lane);
                    const float dx = sp.x - gc.x, dy = sp.y - gc.y, dz = sp.z - gc.z;
                    hit = sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz))) - gr - sp.w <= reach + 1e-4f;
                }
                near = __any_sync(kFullWarp, hit);
            }
        }
    }
    if (lane == 0) {
        near_run[static_cast<std::int64_t>(blockIdx.y) * gridDim.x * (kBlock / kWarp) + run] = near;
    }
    if ((!near || !on) && lane < count)
        out[first + lane] = make_float4(CUDART_INF_F, 0.0f, 0.0f, 0.0f);
}

// One casing triangle of one pose per warp, in the runs the cull found near the scalp.
__global__ void __launch_bounds__(kBlock, 3)
    casing_clearance_kernel(const double* __restrict__ frame, const float* __restrict__ casing,
                            int n_casing, const float* __restrict__ scalp,
                            const float* __restrict__ scalp_n, const int* __restrict__ cell_ptr,
                            const int* __restrict__ cell_tri, const float4* __restrict__ sphere,
                            ScalpBins bins, float reach, const unsigned char* __restrict__ active,
                            const unsigned char* __restrict__ near_run, int runs_per_pose,
                            float4* __restrict__ out) {
    const int ct = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    if (ct >= n_casing || (active != nullptr && !active[ct]) ||
        !near_run[static_cast<std::int64_t>(blockIdx.y) * runs_per_pose + ct / kWarp])
        return;
    frame += 16 * blockIdx.y;
    out += static_cast<std::int64_t>(blockIdx.y) * n_casing;
    float3 s[3];
    float lo[3], hi[3];
    place_casing(frame, casing, ct, bins, s, lo, hi);
    const float4 res = triangle_clearance(s, lo, hi, lane, scalp, scalp_n, cell_ptr, cell_tri,
                                          sphere, bins, reach);
    if (lane == 0) out[ct] = res;
}

// The shortest translation that clears one pose's casing, to first order, by the contacts within
// reach (see _min_push in placement/contact.py, which this follows step for step): each contact
// row is its unit direction n and the move need = clearance + tol / 2 - distance along it. Rows
// whose directions round to the same hundredths are one, at the largest need (the first on a tie),
// ordered by that rounding. The minimum is the shortest t over every active set of one, then two,
// then three rows with independent directions, solved as equalities, whose multipliers are
// non-negative and that meets every row; ties go to the first set in lexicographic order.
constexpr int kPushRows = 512;

struct PushRow {
    double n[3];
    double need;
    long long key[3];
};

__device__ __forceinline__ bool key_less(const long long* a, const long long* b) {
    for (int c = 0; c < 3; ++c) {
        if (a[c] != b[c]) return a[c] < b[c];
    }
    return false;
}

// Solve the s x s system of the rows' Gram matrix; false when singular to 1e-10.
__device__ __forceinline__ bool push_solve(const double (&ns)[3][3], const double* b, int s,
                                           double (&t)[3], double& lam_min) {
    double g[3][3];
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < s; ++j)
            g[i][j] =
                __fma_rn(ns[i][2], ns[j][2], __fma_rn(ns[i][1], ns[j][1], ns[i][0] * ns[j][0]));
    double lam[3] = {0.0, 0.0, 0.0};
    // Keep the 2x2 minors unfused: fusing one product would round only the other.
    if (s == 1) {
        if (!(fabs(g[0][0]) >= 1e-10)) return false;
        lam[0] = b[0] / g[0][0];
    } else if (s == 2) {
        const double det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
        if (!(fabs(det) >= 1e-10)) return false;
        lam[0] = (b[0] * g[1][1] - g[0][1] * b[1]) / det;
        lam[1] = (g[0][0] * b[1] - b[0] * g[1][0]) / det;
    } else {
        const double c00 = g[1][1] * g[2][2] - g[1][2] * g[2][1];
        const double c01 = g[1][2] * g[2][0] - g[1][0] * g[2][2];
        const double c02 = g[1][0] * g[2][1] - g[1][1] * g[2][0];
        const double det = __fma_rn(g[0][2], c02, __fma_rn(g[0][1], c01, g[0][0] * c00));
        if (!(fabs(det) >= 1e-10)) return false;
        for (int k = 0; k < 3; ++k) {
            double m[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) m[i][j] = j == k ? b[i] : g[i][j];
            lam[k] = __fma_rn(m[0][2], m[1][0] * m[2][1] - m[1][1] * m[2][0],
                              __fma_rn(-m[0][1], m[1][0] * m[2][2] - m[1][2] * m[2][0],
                                       m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]))) /
                     det;
        }
    }
    lam_min = lam[0];
    for (int i = 1; i < s; ++i) lam_min = fmin(lam_min, lam[i]);
    for (int c = 0; c < 3; ++c) {
        t[c] = 0.0;
        for (int i = 0; i < s; ++i) t[c] = __fma_rn(ns[i][c], lam[i], t[c]);
    }
    return true;
}

// One block per pose: its least casing distance; when short of clearance - tol, the push, added
// to its frame. status: 0 clear, 1 moved, 2 too many contacts for the block (the host solves it),
// 3 no translation clears it.
__global__ void __launch_bounds__(kBlock)
    casing_push_kernel(const float4* __restrict__ con, int n_casing, double clearance,
                       double reach, double tol, double* __restrict__ frames,
                       int* __restrict__ status, double* __restrict__ moved,
                       float* __restrict__ clear) {
    __shared__ PushRow rows[kPushRows];
    __shared__ int order[kPushRows];
    __shared__ int n_rows, n_groups, n_idx;
    __shared__ int idx[kPushRows];
    __shared__ float red_f[kBlock / kWarp];
    __shared__ double red_d[kBlock / kWarp];
    __shared__ long long red_r[kBlock / kWarp];
    const int p = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % kWarp, warp = tid / kWarp;
    con += static_cast<std::int64_t>(p) * n_casing;
    float m = CUDART_INF_F;
    for (int t = tid; t < n_casing; t += kBlock) m = fminf(m, con[t].x);
    for (int off = kWarp / 2; off > 0; off /= 2) m = fminf(m, __shfl_xor_sync(kFullWarp, m, off));
    if (lane == 0) red_f[warp] = m;
    if (tid == 0) n_rows = 0;
    __syncthreads();
    m = red_f[0];
    for (int w = 1; w < kBlock / kWarp; ++w) m = fminf(m, red_f[w]);
    if (tid == 0) {
        clear[p] = m;
        moved[p] = 0.0;
        status[p] = 0;
    }
    // The host compares in fp32, as numpy does an fp32 array with a Python float.
    if (!(m < static_cast<float>(clearance - tol))) return;
    // The contacts in reach, in casing order.
    const float lim = static_cast<float>(clearance + reach);
    for (int base = 0; base < n_casing; base += kBlock) {
        const int t = base + tid;
        const bool take = t < n_casing && con[t].x < lim;
        const unsigned bal = __ballot_sync(kFullWarp, take);
        if (lane == 0) red_f[warp] = __int_as_float(__popc(bal));
        __syncthreads();
        int before = n_rows;
        for (int w = 0; w < warp; ++w) before += __float_as_int(red_f[w]);
        const int r = before + __popc(bal & ((1u << lane) - 1u));
        if (take && r < kPushRows) {
            const float4 c = con[t];
            PushRow& row = rows[r];
            row.n[0] = c.y;
            row.n[1] = c.z;
            row.n[2] = c.w;
            row.need = clearance + 0.5 * tol - static_cast<double>(c.x);
            for (int k = 0; k < 3; ++k) row.key[k] = llrint(row.n[k] / 0.01);
        }
        __syncthreads();
        if (tid == 0) {
            int add = 0;
            for (int w = 0; w < kBlock / kWarp; ++w) add += __float_as_int(red_f[w]);
            n_rows += add;
        }
        __syncthreads();
    }
    const int nr = n_rows;
    if (nr > kPushRows) {
        if (tid == 0) status[p] = 2;
        return;
    }
    // A row stands for its group when no row of the same key has a larger need, or the same
    // need earlier; its rank among the groups is their key order.
    for (int r = tid; r < nr; r += kBlock) {
        bool wins = true;
        for (int q = 0; q < nr && wins; ++q) {
            if (q == r || rows[q].key[0] != rows[r].key[0] || rows[q].key[1] != rows[r].key[1] ||
                rows[q].key[2] != rows[r].key[2])
                continue;
            wins = !(rows[q].need > rows[r].need || (rows[q].need == rows[r].need && q < r));
        }
        order[r] = wins ? 0 : -1;
    }
    __syncthreads();
    for (int r = tid; r < nr; r += kBlock) {
        if (order[r] < 0) continue;
        int rank = 0;
        for (int q = 0; q < nr; ++q) rank += order[q] >= 0 && key_less(rows[q].key, rows[r].key);
        idx[rank] = r;
    }
    __syncthreads();
    if (tid == 0) {
        int g = 0;
        for (int r = 0; r < nr; ++r) g += order[r] >= 0;
        n_groups = g;
        bool any = false;
        int k = 0;
        for (int i = 0; i < g; ++i) {
            const double need = rows[idx[i]].need;
            any |= need > 0.0;
            if (need > -1.0) order[k++] = idx[i];
        }
        n_idx = any ? k : -1;
    }
    __syncthreads();
    const int ng = n_groups, ni = n_idx;
    if (ni < 0) {
        if (tid == 0) status[p] = 3;
        return;
    }
    // idx holds the groups in key order; order[0, ni) the candidates among them.
    for (int size = 1; size <= 3; ++size) {
        const long long total = size == 1 ? ni : size == 2 ? static_cast<long long>(ni) * ni
                                                            : static_cast<long long>(ni) * ni * ni;
        double best = CUDART_INF;
        long long best_rank = LLONG_MAX;
        double best_t[3] = {0.0, 0.0, 0.0};
        for (long long r = tid; r < total; r += kBlock) {
            int a[3] = {static_cast<int>(r % ni), 0, 0};
            if (size >= 2) {
                a[0] = static_cast<int>(r / ni % ni);
                a[1] = static_cast<int>(r % ni);
            }
            if (size == 3) {
                a[0] = static_cast<int>(r / (static_cast<long long>(ni) * ni));
                a[1] = static_cast<int>(r / ni % ni);
                a[2] = static_cast<int>(r % ni);
            }
            if ((size >= 2 && a[0] >= a[1]) || (size == 3 && a[1] >= a[2])) continue;
            double ns[3][3], b[3];
            for (int i = 0; i < size; ++i) {
                const PushRow& row = rows[order[a[i]]];
                for (int c = 0; c < 3; ++c) ns[i][c] = row.n[c];
                b[i] = row.need;
            }
            double t[3], lam_min;
            if (!push_solve(ns, b, size, t, lam_min) || lam_min < -1e-12) continue;
            bool good = true;
            for (int q = 0; q < ng && good; ++q) {
                const PushRow& row = rows[idx[q]];
                good = __fma_rn(row.n[2], t[2], __fma_rn(row.n[1], t[1], row.n[0] * t[0])) >=
                       row.need - 1e-9;
            }
            if (!good) continue;
            const double len = __fma_rn(t[2], t[2], __fma_rn(t[1], t[1], t[0] * t[0]));
            if (len < best || (len == best && r < best_rank)) {
                best = len;
                best_rank = r;
                for (int c = 0; c < 3; ++c) best_t[c] = t[c];
            }
        }
        const long long mine = best_rank;
        for (int off = kWarp / 2; off > 0; off /= 2) {
            const double ob = __shfl_xor_sync(kFullWarp, best, off);
            const long long orank = __shfl_xor_sync(kFullWarp, best_rank, off);
            if (ob < best || (ob == best && orank < best_rank)) {
                best = ob;
                best_rank = orank;
            }
        }
        if (lane == 0) {
            red_d[warp] = best;
            red_r[warp] = best_rank;
        }
        __syncthreads();
        double gb = red_d[0];
        long long gr = red_r[0];
        for (int w = 1; w < kBlock / kWarp; ++w) {
            if (red_d[w] < gb || (red_d[w] == gb && red_r[w] < gr)) {
                gb = red_d[w];
                gr = red_r[w];
            }
        }
        if (gr != LLONG_MAX) {
            if (mine == gr) {
                double* f = frames + 16 * static_cast<std::int64_t>(p);
                f[3] += best_t[0];
                f[7] += best_t[1];
                f[11] += best_t[2];
                moved[p] = sqrt(best);
                status[p] = 1;
            }
            return;
        }
        __syncthreads();
    }
    if (tid == 0) status[p] = 3;
}

// active[t] for a casing triangle a push of at most the largest move can bring within reach.
__global__ void casing_active_kernel(const float4* __restrict__ con, int n_frames, int n_casing,
                                     const double* __restrict__ moved, double limit,
                                     unsigned char* __restrict__ active) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_casing) return;
    double mv = 0.0;
    for (int f = 0; f < n_frames; ++f) mv = fmax(mv, moved[f]);
    const float lim = static_cast<float>(limit + mv);
    bool on = false;
    for (int f = 0; f < n_frames; ++f) {
        on |= con[static_cast<std::int64_t>(f) * n_casing + t].x < lim;
    }
    active[t] = on;
}

}  // namespace

void launch_casing_clearance(const double* frame, int n_frames, const float* casing,
                             int n_casing, const float* scalp, const float* scalp_n,
                             const int* cell_ptr, const int* cell_tri, const float* sphere,
                             const ScalpBins& bins, float reach, const unsigned char* active,
                             float* out, cudaStream_t stream) {
    if (n_frames <= 0 || n_casing <= 0) return;
    const dim3 cull(grid_for(static_cast<std::int64_t>(n_casing)), n_frames);
    const int runs_per_pose = static_cast<int>(cull.x) * (kBlock / kWarp);
    const ScratchBuffer<unsigned char> near_run = scratch_alloc<unsigned char>(
        static_cast<std::size_t>(runs_per_pose) * n_frames, stream, "casing_clearance", "near");
    casing_cull_kernel<<<cull, kBlock, 0, stream>>>(frame, casing, n_casing, cell_ptr,
                                                    reinterpret_cast<const float4*>(sphere), bins,
                                                    reach, active, near_run.get(),
                                                    reinterpret_cast<float4*>(out));
    const dim3 grid(grid_for(static_cast<std::int64_t>(n_casing) * kWarp), n_frames);
    casing_clearance_kernel<<<grid, kBlock, 0, stream>>>(
        frame, casing, n_casing, scalp, scalp_n, cell_ptr, cell_tri,
        reinterpret_cast<const float4*>(sphere), bins, reach, active, near_run.get(),
        runs_per_pose, reinterpret_cast<float4*>(out));
}

void launch_casing_push(const float* con, int n_frames, int n_casing, double clearance,
                        double reach, double tol, double* frames, int* status, double* moved,
                        float* clear, unsigned char* active, cudaStream_t stream) {
    if (n_frames <= 0) return;
    casing_push_kernel<<<n_frames, kBlock, 0, stream>>>(reinterpret_cast<const float4*>(con),
                                                        n_casing, clearance, reach, tol, frames,
                                                        status, moved, clear);
    if (n_casing > 0)
        casing_active_kernel<<<grid_for(n_casing), kBlock, 0, stream>>>(
            reinterpret_cast<const float4*>(con), n_frames, n_casing, moved, clearance + reach,
            active);
}
