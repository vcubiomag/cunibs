#pragma once
#include "core/common.hpp"

struct FieldLevel;

// Launchers for the mesh-side stages: the P1 operator, the assembled system, and the
// post-processing that turns a solved potential back into a field.

// nodes_mm is (n_nodes, 3) in millimetres; g is (n_tet, 4, 3) in 1/m and vols is (n_tet,) in m^3.
void launch_p1_gradients(const double* nodes_mm, const int* tet_nodes, double* g, double* vols,
                         int n_tet, cudaStream_t stream);

// out (k, n_roi): each draw's volume-weighted mean over ROI r, whose elements and weights are
// [roi_ptr[r], roi_ptr[r + 1]) of elem and weight.
void launch_roi_means(const Pack<const float>& fields, int k, const int* roi_ptr, const int* elem,
                      const float* weight, int n_roi, float* out, cudaStream_t stream);

// b (n_parts, n_nodes): the RHS of each part's elements, part[e] in [0, n_parts).
inline constexpr int kMaxRhsParts = 12;
void launch_rhs_parts(const float* dadt_elm, const float* g, const float* neg_vc,
                      const std::int8_t* part, const int* ptr, const int* idx, float* b,
                      int n_parts, int n_nodes, cudaStream_t stream);

// The forward path's RHS as an assembled operator on the nodal dA/dt (see rhs.cu). op is
// (nnz, 4) float32 over the stiffness pattern indptr/indices, one packed (Bx, By, Bz, column)
// per nonzero; scale[e] = neg_vc[e] / 4 in float64. a is (n_nodes, k, 3) and b is (n_nodes, k).
void launch_rhs_operator_fill(const double* g, const double* scale, const int* tet_nodes,
                              const int* ptr, const int* idx, const int* indptr,
                              const int* indices, float* op, int n_rows, cudaStream_t stream);
void launch_rhs_operator(const int* indptr, const float* op, const float* a, float* b,
                         int n_nodes, int k, cudaStream_t stream);

// inverse maps a mesh node to its position in the node permutation; lowest[e] is the smallest such
// position over tetrahedron e's four nodes, which is the key its own permutation sorts by.
void launch_tet_lowest_node(const int* inverse, const int* tet_nodes, int* lowest, int n_tet,
                            cudaStream_t stream);

// Each builder comes in two halves, because how many distinct values a segment holds is not known
// until it has been sorted. `count` fills out_ptr with the exclusive scan of the row lengths and
// returns nnz, which is the length the caller then allocates out_idx at; `fill` writes the rows
// out_ptr describes. A segment's candidates stay in shared memory unless it is far wider than a
// head mesh's, which is the only case that materialises them. Both synchronise the stream: each
// sizes its shared-memory sort from the widest segment, and `count` also reads back nnz.

// Distinct nodes of the tetrahedra in each segment of a corner CSR (c = 4e + i), every corner of
// a segment being one of the same node's. ptr/idx is the node2corner map for the stiffness
// pattern, or a per-(node, tissue) corner CSR for the recovery slots.
int count_incident_node_csr(const int* tet_nodes, const int* ptr, const int* idx, int* out_ptr,
                            int n_seg, cudaStream_t stream);
void fill_incident_node_csr(const int* tet_nodes, const int* ptr, const int* idx,
                            const int* out_ptr, int* out_idx, int n_seg, cudaStream_t stream);

// Recovery patches over the first-ring CSR built above. neighbour[j] is the slot of the same
// tissue centred on r1_idx[j]. A slot reaching fewer than min_nodes grows to the union of its
// neighbours' rings.
int count_patch_csr(const int* r1_ptr, const int* r1_idx, const int* neighbour, int min_nodes,
                    int* out_ptr, int n_slots, cudaStream_t stream);
void fill_patch_csr(const int* r1_ptr, const int* r1_idx, const int* neighbour, int min_nodes,
                    const int* out_ptr, int* out_idx, int n_slots, cudaStream_t stream);

// indptr/indices must have sorted column indices per row and cover every (i, j) the tets touch;
// nothing checks it, and a missing column corrupts a neighbouring entry.
// data is overwritten. scale[e] = vols[e] * cond[e]. ptr/idx are the node2corner map.
void launch_stiffness_rows(const double* g, const double* scale, const int* tet_nodes,
                           const int* ptr, const int* idx, const int* indptr, const int* indices,
                           double* data, int n_rows, cudaStream_t stream);

// E and |E| of k placements from their potentials and nodal dA/dt, averaged onto each element in
// the kernel. g must be P1 basis gradients, whose four corners sum to zero: the kernel
// differences the potential against corner 0 and never reads g[e, 0]. v_block is row-major
// (n_nodes, k) float64, and dadt_nodes is interleaved (n_nodes, k, 3), or one (n_nodes, 3) field
// every placement shares when `shared`. A null e_out[c] or magn_out[c] is not written.
void launch_reconstruct_nodal_block(const double* v_block, const int* tet_nodes, const float* g,
                                    const float* dadt_nodes, bool shared, float* const* e_out,
                                    float* const* magn_out, int n_tet, int k,
                                    cudaStream_t stream);

// A "slot" is what a patch is fitted around: a node in the global mode, a (node, tissue) pair in
// the tissue-restricted ones. The SPR entry points take a corner CSR over slots, in the same
// c = 4e + i encoding rhs.cu uses; the harmonic ones take a CSR of patch nodes. Either way the
// per-slot reduction order is fixed by the CSR's build.

// Sets is_boundary[n] = 1 for every node of a face that only one tet owns; entries for other nodes
// are left alone, so is_boundary arrives zeroed. ptr/idx is the node2corner map, over which
// a face's owners are counted from the incidence list of one of its nodes.
void launch_mark_outer_boundary(const int* tet_nodes, const int* ptr, const int* idx,
                                int* is_boundary, int n_tet, cudaStream_t stream);

// One scalar weight per corner, from a linear least-squares fit over each slot's patch.
// slot_node may be null when a slot is a node. is_boundary is indexed by node, not by slot, and
// is read through slot_node. n_fallback counts slots that took the volume-weighted average.
void launch_spr_weights(const double* nodes_mm, const int* tet_nodes, const float* vols,
                        const int* ptr, const int* idx, const int* slot_node,
                        const int* is_boundary, float* w, int* n_fallback, int n_slots,
                        cudaStream_t stream);

// e_slots[c] is (n_slots, 3); e_in[c] is (n_tet, 3). k <= kMaxStageBlock, every width compiled.
void launch_recover_nodes(const float* const* e_in, const float* w, const int* ptr, const int* idx,
                          float* const* e_slots, int n_slots, int k, cudaStream_t stream);

// Smoothed outward normals for the skin surface, one per triangle. node_ptr/node_idx is a CSR
// over mesh nodes whose entries are triangle corner ids c = 3t + i, and whose order fixes the
// summation order every node's smoothing runs in.
void launch_skin_normals(const double* nodes_mm, const int* tris, const int* node_ptr,
                         const int* node_idx, double* out_tri_normals, int n_tri, int n_nodes,
                         cudaStream_t stream);

// Harmonic-constrained potential recovery. pptr/pidx is a CSR of patch NODES per slot, not
// corners, and w carries a 3-vector per entry: grad_v[s] = sum_m w[s,m] * v[m]. nodes_m is in
// metres, unlike every other nodal input here: w differentiates, so it carries a length unit, and
// E has to come out in V/m.
//
// The fit takes the widest basis its patch can carry and drops a rung where it cannot. status[s]
// records which one it took, counted down from the widest: 0 harmonic cubic, 1 harmonic quadratic,
// 2 linear, 3 no gradient determined.
// The fitted slots are active[0, n), or every slot when active is null and n is the slot count.
void launch_hpr_weights(const double* nodes_m, const int* pptr, const int* pidx,
                        const int* slot_node, float* w, int* status, const int* active, int n,
                        cudaStream_t stream);

// v_block is row-major (n_nodes, stride) float64; stride is the width of v_block, which exceeds k
// when the block was padded. Column c's dA/dt at node n starts at
// dadt_nodes[n * dadt_row + c * dadt_column], so an interleaved (n_nodes, k, 3) block has strides
// (3k, 3) and one field shared by every column has (3, 0). work holds hpr_grad_work_size.
// Only the slots active[0, n) are written, or all n_slots when active is null.
std::size_t hpr_grad_work_size(int n_nodes, int k);
void launch_hpr_grad(const double* v_block, const float* w, const int* pptr, const int* pidx,
                     const int* slot_node, const float* dadt_nodes, std::int64_t dadt_row,
                     int dadt_column, float* const* e_slots, int n_slots, const int* active,
                     int n, int k, int stride, int n_nodes, float* work, cudaStream_t stream);

// slot_of_corner is (4 * n_tet,): the slot each corner reads back from. A null e_out[c] or
// magn_out[c] is not written.
// Only the elements active[0, n) are written, or all n_tet when active is null.
void launch_recover_elements(const float* const* e_slots, const int* slot_of_corner,
                             float* const* e_out, float* const* magn_out, int n_tet,
                             const int* active, int n, int k, cudaStream_t stream);

// verts is (n_tri, 3, 3), the three corner coordinates of each triangle; out_t is one distance
// per ray, in the units origins and verts carry, and is +inf where the ray misses. Hits nearer
// than min_t are skipped, so a ray leaving one surface does not hit the one it started on.
void launch_ray_first_hit(const double* origins, const double* directions, const double* verts,
                          double* out_t, int n_rays, int n_tri, double min_t,
                          cudaStream_t stream);

// Statistics of k fields (n_tet,) over the region of n elements index. w are the elements' volumes
// in fixed point, scale units per m^3 and summing to total, and bary their barycentres. out
// is (k, kSummaryQuantiles + n_q + n_f): the peak, its element's barycentre, the centre of gravity
// of the elements at or above cog_frac times quantile qs[anchor], mean and std, then the
// volume-weighted quantiles qs and the volume at or above fracs[f] times quantile qs[anchor]. work
// holds region_stats_work_size(k) bytes.
inline constexpr int kSummaryPeak = 0;
inline constexpr int kSummaryPeakLocation = 1;
inline constexpr int kSummaryCenterOfGravity = 4;
inline constexpr int kSummaryMean = 7;
inline constexpr int kSummaryStd = 8;
inline constexpr int kSummaryQuantiles = 9;
inline constexpr int kMaxSummaryQuantiles = 16;
std::size_t region_stats_work_size(int k);
void launch_region_stats(const Pack<const float>& fields, int k, int n, const int* index,
                         const std::uint32_t* w, const float3* bary, std::uint64_t total,
                         double scale, const double* qs, int n_q, int anchor, const double* fracs,
                         int n_f, double cog_frac, void* work, double* out, cudaStream_t stream);
// Takes k more fields, in order, into the running mean and sum of squared deviations (n,) of the
// `count` before them, at the elements index, or at every element when it is null.
void launch_accumulate_moments(const Pack<const float>& fields, int k, const int* index,
                               int count, float* mean, float* squares, int n,
                               cudaStream_t stream);

// out (n, k) fp64 = a s^T for fp32 a (n, p) and s (k, p), each entry summed in fp32 in term order.
void launch_row_dot_f32(const float* a, const float* s, double* out, int n, int p, int k,
                        cudaStream_t stream);

// out (m, k) = v^T w for a tall, narrow fp64 v (n, m), with w given as column pieces in order, each
// (n, k_i) or, transposed, (k_i, n). With `upper` (k == m) only a <= b is summed and mirrored.
// Every entry is summed in an order set by n alone. work holds gram_work_size(m, k) doubles.
inline constexpr int kGramMaxCols = 32;
inline constexpr int kGramMaxPieces = 4;
struct GramPieces {
    const double* ptr[kGramMaxPieces];
    int k[kGramMaxPieces];
    bool transposed[kGramMaxPieces];
    int n_pieces;
};
std::size_t gram_work_size(int m, int k);
void launch_gram(const double* v, int n, int m, const GramPieces& w, bool upper, double* work,
                 double* out, cudaStream_t stream);
// x0 (n, k) = q (q^T b) for an A-orthonormal fp32 basis q (n, m) and b (n, k), each column's
// arithmetic independent of k. work holds sweep_seed_work_size(n, m, k) doubles.
std::int64_t sweep_seed_work_size(int n, int m, int k);
void launch_sweep_seed(const float* q, const double* b, int n, int m, int k, double* work,
                       double* x0, cudaStream_t stream);

// An octree of point sources (tree.cu), mm about its centre. rec holds a record per source, a
// position and n_dir weight vectors in tree_record_floats(n_dir) floats, then the
// kTreeEquivalents Chebyshev equivalents of every cell that has them. box is a cell's centre and
// half-width, and link its first record, how many follow, its first child and how many it has. The
// records are its equivalents', or else its own sources'.
inline constexpr int kTreeEquivalents = 125;
inline constexpr int kTreeDepth = 10;
struct SourceTree {
    const float4* box;
    const int4* link;
    const float* rec;
};
constexpr int tree_record_floats(int n_dir) { return whole_quads(3 + 3 * n_dir); }

// Fills in rec the equivalents of cells, whose children's must be there.
void launch_tree_equivalents(const int* cells, int n_cells, const SourceTree& tree, float* rec,
                             int n_dir, cudaStream_t stream);

// Dipoles in the coil's frame, mm and A m^2, in count clusters of at most kClusterSize:
// [ptr[c], ptr[c + 1]), inside spheres[c] (centre, radius).
inline constexpr int kClusterSize = 16;
struct DipoleClusters {
    const float3* pos;
    const float3* mom;
    const int* ptr;
    const float4* spheres;
    int count;
};
// out (n_frames, coil.count, n_dir): what each cluster adds to the functional of every weight set,
// per A/s, with the coil at each of frames (n_frames, 3), the rows of the affines from it to mm
// about the tree's centre.
void launch_dipole_functional(const SourceTree& tree, float theta, const DipoleClusters& coil,
                              const float4* frames, int n_frames, float* out, int n_dir,
                              cudaStream_t stream);

// A field lattice is sampled in blocks of this many nodes a side.
inline constexpr int kLatticeBlock = 2;
// Samples the field lattices where poses will read them. A pose marks in need the cells it reads,
// each at its lowest corner; every block of nodes that serves one is summed whole, in
// the lattices' own frame, into q, and the cells whose neighbourhoods are then complete fill fine,
// the lattices of half the spacing. Both hold NaN where there is no value yet. need is cleared.
// to_tree holds the rows of the affine from the lattices' frame to mm about the tree's centre.
void launch_lattice_sample(const SourceTree& tree, float theta, unsigned char* need,
                           std::int64_t n_nodes, const FieldLevel* levels, int n_levels,
                           int n_blocks, const std::array<float, 12>& to_tree, float* q,
                           float* fine, int n_dir, cudaStream_t stream);

// The source records of the adjoint potentials lam (n_nodes, n_dir): record p is node order[p] at
// src[p], weighted by a quarter of its elements' currents -neg_vc G lam, less alpha[i] dirs[d] on
// the target's own elements elem[i].
void launch_adjoint_records(const double* lam, const int4* tet_nodes, const float3* g,
                            const float* neg_vc, int n_tet, const int* elem, const float* alpha,
                            int n_elem, const float3* dirs, const int* ptr, const int* idx,
                            const int* order, const float3* src, int n_src, float* rec, int n_dir,
                            cudaStream_t stream);
