#include "core/device_math.cuh"
#include "core/launch.cuh"
#include "fem/fem.hpp"

#include <climits>
#include <cstdint>

// CSR rows that are unions of lists of nodes: the stiffness pattern's, the nodes of a node's
// tetrahedra, and the recovery patches', the nodes of a slot's neighbours' rings.
//
// kLanes lanes merge a row. Each names the least node in its own lists that is not below `from`,
// and the least of the lanes' is the row's next, which moves `from` past it. Nothing is stored, so
// a row can have any length: the centre of a sphere meshed as a fan has tens of thousands of nodes.

namespace {

constexpr int kLanes = 16;

// Past every node.
constexpr unsigned kNone = INT_MAX;

// A segment of a corner CSR as a row: the four nodes of each of its corners' tetrahedra. The first
// tetrahedron a lane takes stays in its registers, which on a head mesh is most of them.
struct IncidentNodes {
    const int4* __restrict__ tet_nodes;
    const int* __restrict__ ptr;
    const int* __restrict__ idx;

    struct Lane {
        int4 first = {-1, -1, -1, -1};
        int next = 0, end = 0;
    };

    __device__ Lane lists(int row, int lane) const {
        const int p = ptr[row] + lane, end = ptr[row + 1];
        return p < end ? Lane{tet_nodes[idx[p] >> 2], p + kLanes, end} : Lane{};
    }

    __device__ unsigned least(const Lane& lane, unsigned from) const {
        // Unsigned, a node below `from` is farther past it than any other can be.
        const auto past = [&](const int4& t) {
            return min(min(unsigned(t.x) - from, unsigned(t.y) - from),
                       min(unsigned(t.z) - from, unsigned(t.w) - from));
        };
        unsigned d = past(lane.first);
        for (int p = lane.next; p < lane.end; p += kLanes) d = min(d, past(tet_nodes[idx[p] >> 2]));
        return d < kNone ? from + d : kNone;
    }
};

// A slot's patch as a row: its own ring, or the rings of all its neighbours where that has fewer
// than kMinPatchNodes. A lane takes one ring, whose nodes increase, so it moves on by one at most.
struct PatchNodes {
    const int* __restrict__ ptr;
    const int* __restrict__ idx;

    struct Lane {
        unsigned node = kNone;
        int at = 0, end = 0;
    };

    __device__ unsigned node_at(int p, int end) const { return p < end ? idx[p] : kNone; }

    __device__ Lane lists(int slot, int lane) const {
        const int begin = ptr[slot], ring = ptr[slot + 1] - begin;
        const bool grows = ring < kMinPatchNodes;
        if (lane >= (grows ? ring : 1)) return {};
        const int of = grows ? idx[begin + lane] : slot;
        const int at = ptr[of], end = ptr[of + 1];
        return {node_at(at, end), at, end};
    }

    __device__ unsigned least(Lane& lane, unsigned from) const {
        if (lane.node < from) lane.node = node_at(++lane.at, lane.end);
        return lane.node;
    }
};
static_assert(kMinPatchNodes <= kLanes, "a growing slot's neighbours take a lane each");

// Without `out`, out_ptr[row + 1] takes the row's length; with it, the rows out_ptr offsets are
// written.
template <typename Rows>
__global__ void merge_rows_kernel(Rows rows, int* __restrict__ out_ptr, int* __restrict__ out,
                                  int n_rows) {
    const int row = blockIdx.x * (kBlock / kLanes) + threadIdx.x / kLanes;
    const int lane = threadIdx.x % kLanes;
    const bool live = row < n_rows;
    int* const dst = live && out ? out + out_ptr[row] : nullptr;
    auto mine = live ? rows.lists(row, lane) : typename Rows::Lane{};

    const auto next = [&](unsigned from) {
        unsigned node = rows.least(mine, from);
#pragma unroll
        for (int o = kLanes / 2; o > 0; o >>= 1) {
            node = min(node, __shfl_xor_sync(kFullWarp, node, o));
        }
        return node;
    };
    int length = 0;
    // A warp's rows end together: past its last node a row goes on finding none.
    for (unsigned node = next(0); __any_sync(kFullWarp, node < kNone); node = next(node + 1)) {
        if (node == kNone) continue;
        if (dst && lane == 0) dst[length] = node;
        ++length;
    }
    if (live && !dst && lane == 0) out_ptr[row + 1] = length;
}

template <typename Rows>
void launch_merge_rows(const Rows& rows, int* out_ptr, int* out, int n_rows, cudaStream_t stream) {
    launch_threads(std::int64_t{n_rows} * kLanes, merge_rows_kernel<Rows>, stream, rows, out_ptr,
                   out, n_rows);
}

}  // namespace

void launch_incident_nodes(const int4* tet_nodes, const int* ptr, const int* idx, int* out_ptr,
                           int* out, int n_rows, cudaStream_t stream) {
    launch_merge_rows(IncidentNodes{tet_nodes, ptr, idx}, out_ptr, out, n_rows, stream);
}

void launch_patch_nodes(const int* ring_ptr, const int* ring_idx, int* out_ptr, int* out,
                        int n_slots, cudaStream_t stream) {
    launch_merge_rows(PatchNodes{ring_ptr, ring_idx}, out_ptr, out, n_slots, stream);
}
