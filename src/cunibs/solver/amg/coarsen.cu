#include "amg/coarsen.hpp"
#include "core/launch.cuh"
#include "core/scan.cuh"

// What smoothed aggregation takes from a level's matrix: the smoother's scaling, and the map of its
// rows onto the next level's.
//
// The aggregates grow around a distance-2 maximal independent set of the strong couplings (Bell,
// Dalton and Olson, SIAM J. Sci. Comput. 34, C123, 2012). No row is strongly coupled to two of its
// roots, so each takes all the rows coupled to it. Any other row has a neighbour that was taken,
// and follows the one it is most strongly coupled to.
//
// Every kernel gives a row one thread, which fixes the order the sums are taken in. A library
// product with |A| would not, and a change in the scaling's last bits reaches every level.

namespace {

// A coupling is strong when it is at least this part of the l1 norms of both rows, about a twelfth
// of a head mesh's mean. Most weaker ones lead from one tissue into another that conducts far
// better, and aggregates that reach across them cost iterations.
constexpr float kStrong = 0.003f;

// What a row is, ordered so that the greatest near it decides what it becomes: no root, undecided
// with a priority, or a root, which carries its own index. The rows with a strong coupling have the
// higher priorities.
constexpr unsigned kNoRoot = 0;
constexpr unsigned kCoupled = 1u << 30;
constexpr unsigned kRoot = 1u << 31;

__global__ void l1_dinv_kernel(Csr a, float* __restrict__ dinv) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n) return;
    float norm = 0.f, diagonal = 0.f;
    const int end = a.row_ptr[row + 1];
    for (int p = a.row_ptr[row]; p < end; ++p) {
        norm += fabsf(a.values[p]);
        if (a.col_idx[p] == row) diagonal = a.values[p];
    }
    dinv[row] = norm == 0.f ? 1.f : copysignf(1.f / norm, diagonal);
}

// A weak coupling's link leads back to its own row, which is how the kernels below pass over it.
// A row with no other keeps them all, so that it follows a neighbour instead of being a root: a
// dense coarse matrix has many such rows, and would never get smaller.
__global__ void link_kernel(Csr a, const float* __restrict__ dinv, int* __restrict__ links,
                            unsigned* __restrict__ state) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n) return;
    const float mine = fabsf(dinv[row]);
    const int begin = a.row_ptr[row], end = a.row_ptr[row + 1];
    bool coupled = false;
    for (int p = begin; p < end; ++p) {
        const int col = a.col_idx[p];
        const float part = fabsf(a.values[p]) * fminf(mine, fabsf(dinv[col]));
        const bool strong = part >= kStrong && col != row;
        links[p] = strong ? col : row;
        coupled |= strong;
    }
    if (!coupled) {
        for (int p = begin; p < end; ++p) links[p] = a.col_idx[p];
    }
    // The factor is odd, so no two rows get the same priority.
    state[row] = (row + 1) * 0x9e3779b1u % kCoupled + (coupled ? kCoupled : 0);
}

__device__ __forceinline__ unsigned greatest(const int* __restrict__ row_ptr,
                                             const int* __restrict__ links,
                                             const unsigned* __restrict__ state, int row) {
    unsigned best = state[row];
    const int end = row_ptr[row + 1];
    for (int p = row_ptr[row]; p < end; ++p) best = max(best, state[links[p]]);
    return best;
}

__global__ void greatest_kernel(int n, const int* __restrict__ row_ptr,
                                const int* __restrict__ links, const unsigned* __restrict__ state,
                                unsigned* __restrict__ next_to) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) next_to[row] = greatest(row_ptr, links, state, row);
}

__global__ void settle_kernel(int n, const int* __restrict__ row_ptr, const int* __restrict__ links,
                              const unsigned* __restrict__ next_to, unsigned* __restrict__ state,
                              int* __restrict__ is_root, int* __restrict__ found_undecided) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool undecided = false;
    if (row < n) {
        unsigned mine = state[row];
        undecided = mine != kNoRoot && mine < kRoot;
        if (undecided) {
            const unsigned best = greatest(row_ptr, links, next_to, row);
            if (best >= kRoot) state[row] = mine = kNoRoot;
            if (best == mine) state[row] = mine = kRoot + row;
        }
        is_root[row] = mine >= kRoot;
    }
    if (__syncthreads_or(undecided) && threadIdx.x == 0) *found_undecided = 1;
}

__global__ void join_kernel(Csr a, const int* __restrict__ links,
                            const unsigned* __restrict__ next_to, const int* __restrict__ rank,
                            int* __restrict__ aggregates) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n) return;
    unsigned root = next_to[row];
    if (root == kNoRoot) {
        float strongest = 0.f;
        const int end = a.row_ptr[row + 1];
        for (int p = a.row_ptr[row]; p < end; ++p) {
            const unsigned theirs = next_to[links[p]];
            const float coupling = fabsf(a.values[p]);
            if (theirs != kNoRoot && coupling > strongest) {
                strongest = coupling;
                root = theirs;
            }
        }
    }
    aggregates[row] = rank[root - kRoot];
}

}  // namespace

int aggregate_rows(const Csr& a, float* dinv, int* aggregates, cudaStream_t stream) {
    constexpr const char* kOrigin = "aggregate_rows";
    const int n = a.n;
    const ScratchBuffer<int> links = scratch_alloc<int>(a.nnz, stream, kOrigin, "links");
    const ScratchBuffer<unsigned> state = scratch_alloc<unsigned>(n, stream, kOrigin, "states");
    const ScratchBuffer<unsigned> next_to = scratch_alloc<unsigned>(n, stream, kOrigin, "roots");
    const std::size_t counts = static_cast<std::size_t>(n) + 1;
    const ScratchBuffer<int> is_root = scratch_alloc<int>(counts, stream, kOrigin, "root flags");
    const ScratchBuffer<int> rank = scratch_alloc<int>(counts, stream, kOrigin, "root ranks");
    const ScratchBuffer<int> undecided = scratch_alloc<int>(1, stream, kOrigin, "flag");

    launch_threads(n, l1_dinv_kernel, stream, a, dinv);
    launch_threads(n, link_kernel, stream, a, dinv, links.get(), state.get());
    // The last round decides nothing, so its first pass has seen every root and leaves in next_to
    // the one each row is next to.
    do {
        zero_async(undecided.get(), 1, stream, kOrigin, "flag");
        launch_threads(n, greatest_kernel, stream, n, a.row_ptr, links.get(), state.get(),
                       next_to.get());
        launch_threads(n, settle_kernel, stream, n, a.row_ptr, links.get(), next_to.get(),
                       state.get(), is_root.get(), undecided.get());
    } while (read_back(undecided.get(), stream, kOrigin, "flag"));

    const int n_coarse = scan_counts(n, is_root.get(), rank.get(), stream, kOrigin);
    launch_threads(n, join_kernel, stream, a, links.get(), next_to.get(), rank.get(), aggregates);
    return n_coarse;
}
