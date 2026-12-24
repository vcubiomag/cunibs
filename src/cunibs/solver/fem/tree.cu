#include "coil/coil.hpp"
#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <cuda/cmath>
#include <cuda/std/array>

#include <array>
#include <bit>
#include <cstdint>

// The reciprocity field Q(p) = mu0/4pi sum_n W_n x (p - r_n) / |p - r_n|^3 by a tree code over the
// sources n, summed at coils' dipoles and at the nodes of field lattices.
//
// Q is the curl of three Laplace potentials with charges W_n, so a cell of sources far enough from
// a group of points acts as its Chebyshev equivalents: weights at the P^3 Chebyshev nodes of the
// cell, anterpolated from the cell's own (bbFMM). They are records like the sources' own, so a cell
// is summed the same way whichever stand for it.
//
// The groups are fixed by what the points belong to, and a group's sums run in the order its walk
// of the tree meets the cells, so a point's value depends neither on the other points of a call nor
// on the device.

namespace {

// Tree coordinates are mm, and (p - r) / |p - r|^3 in mm^-2 is 1e-6 of it in m^-2.
constexpr float kFieldScale = static_cast<float>(kMu0Over4Pi * 1e6);

constexpr int kOrder = 5;
static_assert(kOrder * kOrder * kOrder == kTreeEquivalents);

template <int D>
constexpr int kRecordFloats = tree_record_floats(D);

// The Chebyshev nodes x_k = cos(pi (2 k + 1) / 10), and 1 / prod_{j != k} (x_k - x_j).
__constant__ const float kNode[kOrder] = {0.951056516f, 0.587785252f, 0.0f, -0.587785252f,
                                          -0.951056516f};
__constant__ const float kNodeScale[kOrder] = {0.988854382f, -2.588854382f, 3.2f, -2.588854382f,
                                               0.988854382f};

// At x, the polynomials that are one at a node and zero at the others.
__device__ __forceinline__ cuda::std::array<float, kOrder> node_basis(float x) {
    cuda::std::array<float, kOrder> s;
#pragma unroll
    for (int k = 0; k < kOrder; ++k) {
        s[k] = kNodeScale[k];
#pragma unroll
        for (int j = 0; j < kOrder; ++j) {
            if (j != k) s[k] *= x - kNode[j];
        }
    }
    return s;
}

// The equivalents of cells whose children's are built, a warp a cell. Lane l owns the line of nodes
// (l / P, l % P, 0 .. P - 1). A source is staged as its basis on each axis and its weights.
template <int D>
__global__ void __launch_bounds__(kWarp)
    tree_equivalents_kernel(const int* __restrict__ cells, const float4* __restrict__ box,
                            const int4* __restrict__ link, float* rec) {
    constexpr int P = kOrder;
    constexpr int R = kRecordFloats<D>;
    constexpr int W = 3 * D;
    static_assert(P * P <= kWarp, "a lane per line of nodes");
    __shared__ float axis[3][P][kWarp];
    __shared__ float weight[W][kWarp];
    const int lane = static_cast<int>(threadIdx.x);
    const int line = min(lane, P * P - 1);
    const int kx = line / P, ky = line % P;
    const int cell = cells[blockIdx.x];
    const float4 b = box[cell];
    const int4 l = link[cell];
    const float inv = 1.0f / b.w;
    float acc[P][W] = {};
    for (int c = l.z; c < l.z + l.w; ++c) {
        const int4 child = link[c];
        for (int lo = 0; lo < child.y; lo += kWarp) {
            const int n = min(child.y - lo, kWarp);
            if (lane < n) {
                const cuda::std::array<float, R> r = load_row<R>(rec, child.x + lo + lane);
                const float u[3] = {(r[0] - b.x) * inv, (r[1] - b.y) * inv, (r[2] - b.z) * inv};
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    const cuda::std::array<float, P> s = node_basis(u[a]);
#pragma unroll
                    for (int k = 0; k < P; ++k) axis[a][k][lane] = s[k];
                }
#pragma unroll
                for (int t = 0; t < W; ++t) weight[t][lane] = r[3 + t];
            }
            __syncwarp();
            for (int i = 0; i < n; ++i) {
                const float sxy = axis[0][kx][i] * axis[1][ky][i];
                float w[W];
#pragma unroll
                for (int t = 0; t < W; ++t) w[t] = weight[t][i];
#pragma unroll
                for (int z = 0; z < P; ++z) {
                    const float s = sxy * axis[2][z][i];
#pragma unroll
                    for (int t = 0; t < W; ++t) acc[z][t] = fmaf(s, w[t], acc[z][t]);
                }
            }
            __syncwarp();
        }
    }
    if (lane >= P * P) return;
#pragma unroll
    for (int z = 0; z < P; ++z) {
        cuda::std::array<float, R> r{};
        r[0] = fmaf(b.w, kNode[kx], b.x);
        r[1] = fmaf(b.w, kNode[ky], b.y);
        r[2] = fmaf(b.w, kNode[z], b.z);
#pragma unroll
        for (int t = 0; t < W; ++t) r[3 + t] = acc[z][t];
        store_row<R>(rec, l.x + line * P + z, r);
    }
}

// A walk of the tree is short beside the sums it leads to, so every warp of a block repeats it and
// sums each kShares-th cell. With one warp a group, a call of few groups would wait on the longest.
constexpr int kShares = 4;
constexpr int kFamily = 8;
// A step opens at most a warp's worth of cells and the deepest families are taken first, so no
// level ever has more than that waiting.
constexpr int kStack = kWarp * kTreeDepth;

// The cells that together stand for the tree at points inside the sphere g, in a fixed order: sum
// takes the first record and the number of records of each that is this share's. A cell is summed
// when its radius is at most theta of its centre's distance to the nearest point of g, or when it
// has no children. Otherwise its children, which are consecutive, wait on the stack as one entry:
// the first of them times 16, plus their number.
template <typename Sum>
__device__ __forceinline__ void walk_tree(const SourceTree& tree, float theta, float4 g, int share,
                                          int (&stack)[kStack], Sum&& sum) {
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    if (lane == 0) stack[0] = 1;
    __syncwarp();
    int top = 1, turn = 0;
    while (top > 0) {
        const int take = min(top, kWarp / kFamily);
        top -= take;
        const int family = lane / kFamily < take ? stack[top + lane / kFamily] : 0;
        int4 l{};
        bool whole = false, open = false;
        if (lane % kFamily < family % 16) {
            const int cell = family / 16 + lane % kFamily;
            const float4 b = tree.box[cell];
            l = tree.link[cell];
            const float dx = b.x - g.x, dy = b.y - g.y, dz = b.z - g.z;
            const float d = sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
            // A cube of half-width h fits in a sphere of radius h sqrt(3).
            whole = l.w == 0 || 1.7320508f * b.w <= theta * (d - g.w);
            open = !whole;
        }
        const unsigned opened = __ballot_sync(kFullWarp, open);
        if (open) stack[top + __popc(opened & ((1u << lane) - 1u))] = l.z * 16 + l.w;
        __syncwarp();
        top += __popc(opened);
        for (unsigned cells = __ballot_sync(kFullWarp, whole); cells != 0; cells &= cells - 1) {
            if (turn++ % kShares != share) continue;
            const int from = __ffs(cells) - 1;
            sum(__shfl_sync(kFullWarp, l.x, from), __shfl_sync(kFullWarp, l.y, from));
        }
    }
}

// out (f, c, d): what cluster c's dipoles add to functional d with the coil at frame f, the sum of
// m_j . Q_d(s_j), a block each. As m . (W x g) = W . (g x m), a lane holds a source, sums g x m
// over the dipoles once for every functional, and takes the product with its weights last.
template <int D>
__global__ void __launch_bounds__(kShares * kWarp)
    functional_kernel(SourceTree tree, float theta, DipoleClusters coil,
                      const Affine* __restrict__ frames, float* __restrict__ out) {
    constexpr int R = kRecordFloats<D>;
    __shared__ int stacks[kShares][kStack];
    __shared__ float4 dipoles[kClusterSize][2];  // about the sphere's centre, and the moment
    const int t = static_cast<int>(threadIdx.x), share = t / kWarp, lane = t % kWarp;
    const std::int64_t group = blockIdx.x;
    const int cluster = static_cast<int>(group % coil.count);
    const Affine frame = frames[group / coil.count];
    const float4 s = coil.spheres[cluster];
    const float3 centre = make_float3(s.x, s.y, s.z), c = frame(centre);
    const float4 g = make_float4(c.x, c.y, c.z, s.w);
    const int first = coil.ptr[cluster], n = coil.ptr[cluster + 1] - first;
    if (t < n) {
        const float3 p = frame.turn(coil.pos[first + t] - centre);
        const float3 m = kFieldScale * frame.turn(coil.mom[first + t]);
        dipoles[t][0] = make_float4(p.x, p.y, p.z, 0.0f);
        dipoles[t][1] = make_float4(m.x, m.y, m.z, 0.0f);
    }
    __syncthreads();
    cuda::std::array<float, D> e{};
    walk_tree(tree, theta, g, share, stacks[share], [&](int from, int count) {
        for (int i = lane; i < count; i += kWarp) {
            const cuda::std::array<float, R> r = load_row<R>(tree.rec, std::int64_t{from} + i);
            const float x = r[0] - g.x, y = r[1] - g.y, z = r[2] - g.z;
            float ax = 0.0f, ay = 0.0f, az = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float4 p = dipoles[j][0], m = dipoles[j][1];
                const float dx = p.x - x, dy = p.y - y, dz = p.z - z;
                const float inv = rsqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
                const float w = inv * inv * inv;
                ax = fmaf(w, fmaf(dy, m.z, -dz * m.y), ax);
                ay = fmaf(w, fmaf(dz, m.x, -dx * m.z), ay);
                az = fmaf(w, fmaf(dx, m.y, -dy * m.x), az);
            }
#pragma unroll
            for (int d = 0; d < D; ++d) {
                e[d] = fmaf(r[3 + 3 * d], ax,
                            fmaf(r[4 + 3 * d], ay, fmaf(r[5 + 3 * d], az, e[d])));
            }
        }
    });
    e = block_fold<kShares * kWarp>(e, SumEach{});
    if (t == 0) store_row<D>(out, group, e);
}

// The level holding entry i of the numbering whose per-level start is the member `off`.
__device__ __forceinline__ const FieldLevel& lattice_level(std::int64_t i, const FieldLevel* lv,
                                                           int n_levels,
                                                           long long FieldLevel::* off) {
    int l = 0;
    while (l + 1 < n_levels && i >= lv[l + 1].*off) ++l;
    return lv[l];
}

template <int D>
constexpr int kNodeFloats = field_node_floats(D);

// Q at the nodes of the field lattices' blocks that a marked cell's poses need, in the lattices'
// own frame, a block each. A node without a value is NaN.
//
// Several lanes share a node and split a cell's records, which are staged a warp's worth at a time.
constexpr int kBlockNodes = kLatticeBlock * kLatticeBlock * kLatticeBlock;
constexpr int kColumns = kWarp / kBlockNodes;
// A search moves on from the cells it marked and stops for more nodes when it runs out, so the
// blocks this many cells around are sampled with them.
constexpr int kMargin = 2;

template <int D>
__global__ void __launch_bounds__(kShares * kWarp)
    lattice_sample_kernel(SourceTree tree, float theta, const FieldLevel* __restrict__ levels,
                          int n_levels, const unsigned char* __restrict__ need, Affine to_tree,
                          float* __restrict__ q) {
    constexpr int R = kRecordFloats<D>;
    constexpr int W = 3 * D;
    constexpr int F = kNodeFloats<D>;
    constexpr int B = kLatticeBlock;
    __shared__ int stacks[kShares][kStack];
    alignas(16) __shared__ float tiles[kShares][kWarp][R];
    __shared__ cuda::std::array<float, W> part[kShares][kBlockNodes];
    const int t = static_cast<int>(threadIdx.x), share = t / kWarp, lane = t % kWarp;
    const FieldLevel L = lattice_level(blockIdx.x, levels, n_levels, &FieldLevel::block_off);
    const int b = static_cast<int>(blockIdx.x - L.block_off);
    const int by = cuda::ceil_div(L.ny, B), bz = cuda::ceil_div(L.nz, B);
    const int x0 = b / (by * bz) * B, y0 = b / bz % by * B, z0 = b % bz * B;
    const auto node = [&](int x, int y, int z) {
        return L.node_off + (static_cast<std::int64_t>(x) * L.ny + y) * L.nz + z;
    };
    if (!isnan(q[node(x0, y0, z0) * F])) return;
    // A pose in cell c reads its refinement up to the far corner, which is the next cell's, and so
    // through their cubics nodes c - 1 to c + 3.
    const int cx = max(x0 - 3 - kMargin, 0), cy = max(y0 - 3 - kMargin, 0),
              cz = max(z0 - 3 - kMargin, 0);
    const int nx = min(x0 + B + 1 + kMargin, L.nx) - cx, ny = min(y0 + B + 1 + kMargin, L.ny) - cy,
              nz = min(z0 + B + 1 + kMargin, L.nz) - cz;
    int wanted = 0;
    for (int i = t; i < nx * ny * nz; i += kShares * kWarp) {
        wanted |= need[node(cx + i / (ny * nz), cy + i / nz % ny, cz + i % nz)];
    }
    if (!__syncthreads_or(wanted)) return;

    const float half = 0.5f * L.step * (B - 1);
    const float3 c = to_tree(make_float3(fmaf(L.step, x0, L.x0) + half,
                                         fmaf(L.step, y0, L.y0) + half,
                                         fmaf(L.step, z0, L.z0) + half));
    const float4 g = make_float4(c.x, c.y, c.z, 1.7320508f * half);
    const int point = lane % kBlockNodes, column = lane / kBlockNodes;
    const int ox = point / (B * B), oy = point / B % B, oz = point % B;
    const float3 p = to_tree.turn(
        make_float3(L.step * ox - half, L.step * oy - half, L.step * oz - half));
    float(*const tile)[R] = tiles[share];
    cuda::std::array<float, W> v{};
    walk_tree(tree, theta, g, share, stacks[share], [&](int from, int count) {
        for (int lo = 0; lo < count; lo += kWarp) {
            const int n = min(count - lo, kWarp);
            if (lane < n) {
                cuda::std::array<float, R> r =
                    load_row<R>(tree.rec, std::int64_t{from} + lo + lane);
                r[0] -= g.x;
                r[1] -= g.y;
                r[2] -= g.z;
                store_row<R>(tile[0], lane, r);
            }
            __syncwarp();
            for (int j = column; j < n; j += kColumns) {
                const cuda::std::array<float, R> r = load_row<R>(tile[0], j);
                const float dx = p.x - r[0], dy = p.y - r[1], dz = p.z - r[2];
                // A lattice reaches into the head, where a node can sit on a source.
                const float inv = rsqrtf(fmaxf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)), 1e-6f));
                const float s = inv * inv * inv;
                const float gx = s * dx, gy = s * dy, gz = s * dz;
#pragma unroll
                for (int d = 0; d < D; ++d) {
                    const float wx = r[3 + 3 * d], wy = r[4 + 3 * d], wz = r[5 + 3 * d];
                    v[3 * d] = fmaf(wy, gz, fmaf(-wz, gy, v[3 * d]));
                    v[3 * d + 1] = fmaf(wz, gx, fmaf(-wx, gz, v[3 * d + 1]));
                    v[3 * d + 2] = fmaf(wx, gy, fmaf(-wy, gx, v[3 * d + 2]));
                }
            }
            __syncwarp();
        }
    });
    warp_reduce_sum<kWarp, kBlockNodes>(v);
    if (lane < kBlockNodes) part[share][lane] = v;
    __syncthreads();
    if (t >= kBlockNodes || x0 + ox >= L.nx || y0 + oy >= L.ny || z0 + oz >= L.nz) return;
#pragma unroll
    for (int other = 1; other < kShares; ++other) v = SumEach{}(v, part[other][t]);
    const auto axis = [&](int i) {
        const float4 r = to_tree.row[i];
        return make_float3(r.x, r.y, r.z);
    };
    cuda::std::array<float, F> out{};
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const float3 back = kFieldScale * mul_add(v[3 * d], axis(0),
                                                  mul_add(v[3 * d + 1], axis(1),
                                                          v[3 * d + 2] * axis(2)));
        out[3 * d] = back.x;
        out[3 * d + 1] = back.y;
        out[3 * d + 2] = back.z;
    }
    store_row<F>(q, node(x0 + ox, y0 + oy, z0 + oz), out);
}

// The cubic's weights of nodes -1, 0, 1, 2 at a fine node beside node 0: on it, or halfway to 1.
__device__ __forceinline__ float midpoint_weight(int odd, int k) {
    if (!odd) return k == 1 ? 1.0f : 0.0f;
    return k == 0 || k == 3 ? -0.0625f : 0.5625f;
}

// Each lattice cell's eight nodes of the lattice of half the spacing, a lane each, by the tensor
// cubic through the 64 about the cell. The cell's far nodes are its neighbours'. A node the cubic
// has no value for leaves the result without one.
template <int D>
__global__ void lattice_refine_kernel(const FieldLevel* __restrict__ lv, int n_levels,
                                      std::int64_t n, const float* __restrict__ q,
                                      float* __restrict__ fine) {
    constexpr int F = kNodeFloats<D>;
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = t / 8;
    if (i >= n || isnan(q[i * F])) return;
    const FieldLevel& L = lattice_level(i, lv, n_levels, &FieldLevel::node_off);
    const std::int64_t nx = L.nx, ny = L.ny, nz = L.nz, off = L.node_off;
    const std::int64_t k = i - off, cx = k / (ny * nz), cy = (k / nz) % ny, cz = k % nz;
    if (cx < 1 || cy < 1 || cz < 1 || cx > nx - 3 || cy > ny - 3 || cz > nz - 3) return;
    const int ox = static_cast<int>(t & 1), oy = static_cast<int>((t >> 1) & 1),
              oz = static_cast<int>((t >> 2) & 1);
    const std::int64_t at =
        L.fine_off + ((2 * cx + ox) * (2 * ny - 1) + 2 * cy + oy) * (2 * nz - 1) + 2 * cz + oz;
    if (!isnan(fine[at * F])) return;
    cuda::std::array<float, F> sum{};
    for (int a = 1 - ox; a < 2 + 2 * ox; ++a) {
        const float wa = midpoint_weight(ox, a);
        for (int b = 1 - oy; b < 2 + 2 * oy; ++b) {
            const float wb = wa * midpoint_weight(oy, b);
            for (int c = 1 - oz; c < 2 + 2 * oz; ++c) {
                const float w = wb * midpoint_weight(oz, c);
                const auto v =
                    load_row<F>(q, off + ((cx + a - 1) * ny + cy + b - 1) * nz + cz + c - 1);
#pragma unroll
                for (int j = 0; j < F; ++j) sum[j] = fmaf(w, v[j], sum[j]);
            }
        }
    }
    store_row<F>(fine, at, sum);
}

// Every element's adjoint current -neg_vc[e] G_e lambda_d for each weight set d, (n_tet, D) float4s
// with w = 0.
template <int D>
__global__ void adjoint_element_kernel(const double* __restrict__ lam,
                                       const int4* __restrict__ tet_nodes,
                                       const float3* __restrict__ g,
                                       const float* __restrict__ neg_vc, int n_tet,
                                       float4* __restrict__ w) {
    const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_tet) return;
    const auto grad = element_gradient<D>(lam, tet_nodes[e], g + std::int64_t{4} * e);
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const float3 j = -neg_vc[e] * grad[d];
        w[static_cast<std::int64_t>(e) * D + d] = make_float4(j.x, j.y, j.z, 0.0f);
    }
}

// The target's own term: less alpha times direction d on each of its elements.
template <int D>
__global__ void adjoint_target_kernel(const int* __restrict__ elem, const float* __restrict__ alpha,
                                      const float3* __restrict__ dirs, int n,
                                      float4* __restrict__ w) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
#pragma unroll
    for (int d = 0; d < D; ++d) {
        float4& c = w[static_cast<std::int64_t>(elem[i]) * D + d];
        const float3 j = mul_add(-alpha[i], dirs[d], make_float3(c.x, c.y, c.z));
        c = make_float4(j.x, j.y, j.z, 0.0f);
    }
}

// Record p: node order[p]'s position src[p], then for every set 1/4 the sum of its elements'
// currents. A node has some 22 corners, which a thread walking them in turn would wait on one by
// one.
constexpr int kRecordLanes = 8;

template <int D>
__global__ void __launch_bounds__(kBlock)
    adjoint_record_kernel(const float4* __restrict__ w, const int* __restrict__ ptr,
                          const int* __restrict__ idx, const int* __restrict__ order,
                          const float3* __restrict__ src, int n_src, float* __restrict__ rec) {
    constexpr int R = kRecordFloats<D>;
    const int p = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kRecordLanes);
    const int lane = static_cast<int>(threadIdx.x % kRecordLanes);
    cuda::std::array<float, 3 * D> v{};
    if (p < n_src) {
        const int node = order[p];
        const int end = ptr[node + 1];
        for (int k = ptr[node] + lane; k < end; k += kRecordLanes) {
            const float4* const we = w + static_cast<std::int64_t>(idx[k] >> 2) * D;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const float4 x = we[d];
                v[3 * d] += x.x;
                v[3 * d + 1] += x.y;
                v[3 * d + 2] += x.z;
            }
        }
    }
    warp_reduce_sum<kRecordLanes>(v);
    if (p >= n_src || lane > 0) return;
    const float3 at = src[p];
    cuda::std::array<float, R> r{at.x, at.y, at.z};
#pragma unroll
    for (int t = 0; t < 3 * D; ++t) r[3 + t] = 0.25f * v[t];
    store_row<R>(rec, p, r);
}

}  // namespace

void launch_tree_equivalents(const int* cells, int n_cells, const SourceTree& tree, float* rec,
                             int n_dir, cudaStream_t stream) {
    dispatch<kTargetDirections>(n_dir, "tree_equivalents: n_dir must be 1 or 3", [&]<int D>() {
        launch_threads<kWarp>(std::int64_t{n_cells} * kWarp, tree_equivalents_kernel<D>, stream,
                              cells, tree.box, tree.link, rec);
    });
}

void launch_dipole_functional(const SourceTree& tree, float theta, const DipoleClusters& coil,
                              const float4* frames, int n_frames, float* out, int n_dir,
                              cudaStream_t stream) {
    dispatch<kTargetDirections>(n_dir, "dipole_functional: n_dir must be 1 or 3", [&]<int D>() {
        launch_threads<kShares * kWarp>(std::int64_t{n_frames} * coil.count * kShares * kWarp,
                                        functional_kernel<D>, stream, tree, theta, coil,
                                        reinterpret_cast<const Affine*>(frames), out);
    });
}

void launch_lattice_sample(const SourceTree& tree, float theta, unsigned char* need,
                           std::int64_t n_nodes, const FieldLevel* levels, int n_levels,
                           int n_blocks, const std::array<float, 12>& to_tree, float* q,
                           float* fine, int n_dir, cudaStream_t stream) {
    dispatch<kTargetDirections>(n_dir, "lattice_sample: n_dir must be 1 or 3", [&]<int D>() {
        launch_threads<kShares * kWarp>(std::int64_t{n_blocks} * kShares * kWarp,
                                        lattice_sample_kernel<D>, stream, tree, theta, levels,
                                        n_levels, need, std::bit_cast<Affine>(to_tree), q);
        zero_async(need, static_cast<std::size_t>(n_nodes), stream, "lattice_sample", "need");
        launch_threads(n_nodes * 8, lattice_refine_kernel<D>, stream, levels, n_levels, n_nodes, q,
                       fine);
    });
}

void launch_adjoint_records(const double* lam, const int4* tet_nodes, const float3* g,
                            const float* neg_vc, int n_tet, const int* elem, const float* alpha,
                            int n_elem, const float3* dirs, const int* ptr, const int* idx,
                            const int* order, const float3* src, int n_src, float* rec, int n_dir,
                            cudaStream_t stream) {
    dispatch<kTargetDirections>(n_dir, "adjoint_records: n_dir must be 1 or 3", [&]<int D>() {
        const ScratchBuffer<float4> w = scratch_alloc<float4>(
            static_cast<std::size_t>(n_tet) * D, stream, "adjoint_records", "elements");
        launch_threads(n_tet, adjoint_element_kernel<D>, stream, lam, tet_nodes, g, neg_vc, n_tet,
                       w.get());
        launch_threads(n_elem, adjoint_target_kernel<D>, stream, elem, alpha, dirs, n_elem,
                       w.get());
        launch_threads(std::int64_t{n_src} * kRecordLanes, adjoint_record_kernel<D>, stream,
                       w.get(), ptr, idx, order, src, n_src, rec);
    });
}
