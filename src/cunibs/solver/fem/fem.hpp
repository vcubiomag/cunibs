#pragma once
#include "core/common.hpp"

// Launchers for the mesh-side stages: the P1 operator, the assembled system, and the
// post-processing that turns a solved potential back into a field.

// nodes_mm is (n_nodes, 3) in millimetres; g is (n_tet, 4, 3) in 1/m and vols is (n_tet,) in m^3.
void launch_p1_gradients(const double* nodes_mm, const int* tet_nodes, double* g, double* vols,
                         int n_tet, cudaStream_t stream);

// The per-element RHS gathered at each node; UQ forms its per-tissue right-hand sides with it, one
// call per tissue's conductivities.
// One block of k <= kMaxStageBlock conductivity draws, in three passes over the fields. The running
// moments: sum_e and sumsq_e (n_mom) take every draw's |E| and |E|^2, in draw order, at the
// elements mom_idx (every element when null). Over the region (n elements, index; gm_pos maps each
// moment element to its region position or -1; wq the volumes in fixed point, scale units per
// m^3, summing to total; w in m^3): the weighted quantiles qs[t] for t < nt, the first n_q of them
// written to out, then the volume at or above frac times quantile qs[anchor] and that volume's
// centre of gravity. out is (k, n_q + 4). n == 0 does the moments alone. work holds
// draw_stats_work_size(k, nt, n) bytes. The quantiles are the sorted summary's (summary.cu).
inline constexpr int kMaxSelectTargets = 16;
std::size_t draw_stats_work_size(int k, int n_targets, int n);
void launch_draw_stats(const float* const* fields, int k, int n_mom, const int* mom_idx,
                       const int* gm_pos, double* sum_e, double* sumsq_e, int n,
                       const int* index, const std::uint64_t* wq, const double* w,
                       const double* bary, std::uint64_t total, double scale, const double* qs,
                       int nt, int n_q, int anchor, double frac, void* work,
                       std::size_t work_bytes, double* out, cudaStream_t stream);
// out (k, n_roi): each draw's volume-weighted mean over ROI r, whose elements and weights are
// [roi_ptr[r], roi_ptr[r + 1]) of elem and weight.
void launch_roi_means(const float* const* fields, int k, const int* roi_ptr, const int* elem,
                      const double* weight, int n_roi, double* out, cudaStream_t stream);

// b (n_parts, n_nodes): the RHS of each part's elements, part[e] in [0, n_parts).
inline constexpr int kMaxRhsParts = 12;
void launch_rhs_parts(const float* dadt_elm, const float* g, const float* neg_vc,
                      const std::int8_t* part, const int* ptr, const int* idx, float* b,
                      int n_parts, int n_nodes, cudaStream_t stream);
void launch_rhs(const float* dadt_elm, const float* g, const float* neg_vc, const int* ptr,
                const int* idx, float* b, int n_nodes, cudaStream_t stream);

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
// a segment being one of the same node's. ptr/idx is rhs.cu's node2corner map for the stiffness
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
// data is overwritten. scale[e] = vols[e] * cond[e]. ptr/idx are rhs.cu's node2corner map.
void launch_stiffness_rows(const double* g, const double* scale, const int* tet_nodes,
                           const int* ptr, const int* idx, const int* indptr, const int* indices,
                           double* data, int n_rows, cudaStream_t stream);

// g must be P1 basis gradients, whose four corners sum to zero: the kernels difference the
// potential against corner 0 and never read g[e, 0].
void launch_reconstruct(const double* v, const int* tet_nodes, const float* g,
                        const float* dadt_elm, float* e_out, float* magn_out, int n_tet,
                        cudaStream_t stream);

// The same for k placements from nodal dA/dt, averaged onto each element in the kernel. v_block
// is row-major (n_nodes, k) float64, and dadt_nodes is interleaved (n_nodes, k, 3), or one
// (n_nodes, 3) field every placement shares when `shared`. A null e_out[c] or magn_out[c] is not
// written.
void launch_reconstruct_nodal_block(const double* v_block, const int* tet_nodes, const float* g,
                                    const float* dadt_nodes, bool shared, float* const* e_out,
                                    float* const* magn_out, int n_tet, int k,
                                    cudaStream_t stream);

// A "slot" is what a patch is fitted around: a node in the global mode, a (node, tissue) pair in
// the tissue-restricted ones. The SPR entry points take a corner CSR over slots, in the same
// c = 4e + i encoding rhs.cu uses; the harmonic ones take a CSR of patch nodes. Either way the
// per-slot reduction order is fixed by the CSR's build.

// Sets is_boundary[n] = 1 for every node of a face that only one tet owns; entries for other nodes
// are left alone, so is_boundary arrives zeroed. ptr/idx is rhs.cu's node2corner map, over which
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
// (3k, 3) and one field shared by every column has (3, 0). work holds hpr_grad_work_floats.
// Only the slots active[0, n) are written, or all n_slots when active is null.
std::size_t hpr_grad_work_floats(int n_nodes, int k);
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

// corner is indexed by corner id c = 4e + i, not by element.
void launch_node_gather(const double* corner, const int* ptr, const int* idx, double* out,
                        int n_nodes, cudaStream_t stream);

// node_w (n_nodes, 3) = 1/4 sum over each node's corners of its element's reciprocity weight
// vol*sigma*(G_e lam) - alpha_e * direction. roi_elems (n_roi,) are the ROI elements in ascending
// order and roi_alpha their weights; direction is 3 host doubles.
void launch_node_weight(const double* lam, const int* tet_nodes, const float* g,
                        const float* neg_vc, int n_tet, const int* ptr, const int* idx,
                        const int* roi_elems, const double* roi_alpha, int n_roi,
                        const double* direction, double* node_w, int n_nodes,
                        cudaStream_t stream);

// A regular grid, as the ADM kernels see it: index (i, j, k) sits at origin + (i, j, k) * spacing,
// in metres, and a point's values are row-major over (i, j, k). The kernels that work in grid index
// units need the spacing equal on every axis.
struct GridGeom {
    double origin[3];
    double spacing[3];
    int n[3];

    __host__ __device__ std::int64_t points() const {
        return static_cast<std::int64_t>(n[0]) * n[1] * n[2];
    }
};

// Candidate evaluation against a sampled reciprocity field. q is (nx, ny, nz, n_dir, 3) and cell_ok
// one byte per cell, set when all eight of its corners were sampled. cell_slot is -1 or the cell's
// slot: q_near (n_slots, 8, n_dir, 3) holds its corners without the sources in its 27 neighbours,
// and list_ptr delimits those sources in entries, adm_entry_floats(n_dir) floats each: the
// position in grid index units, then the n_dir weight vectors. frames are (n_frames, 4, 4)
// coil-to-head affines with the translation in mm; coil_pos/coil_mom are the coil-frame dipoles in
// metres. out is (n_frames, n_dir). fault is two device ints the caller sets to n_frames: they
// receive the lowest candidate with a dipole off the grid, and the lowest with one in an unsampled
// cell.
void launch_adm_evaluate(const double* frames, int n_frames, const float* coil_pos,
                         const float* coil_mom, int n_dip, const float* q,
                         const unsigned char* cell_ok, const int* cell_slot, const float* q_near,
                         const int* list_ptr, const float* entries, const GridGeom& g, int n_dir,
                         double didt, double* out, int* fault, cudaStream_t stream);
// Floats per packed slot entry.
int adm_entry_floats(int n_dir);
// Sources per adm_sample tile.
int adm_sample_tile();
// Samples the reciprocity field at the flat grid indices points, each from every source outside
// its eight cells, into q (nx, ny, nz, n_dir, 3). src is (n_src, 3) in grid index units, sorted by
// cell, and src_w (n_dir, n_src, 3); tile_box is (ceil(n_src / adm_sample_tile()), 6), each tile's
// floor(src) bounding box as lo xyz then hi xyz. points must be sorted.
void launch_adm_sample(const float* src, const float* src_w, int n_src, int n_dir,
                       const int* tile_box, const std::int64_t* points, int n_points,
                       const GridGeom& g, float* q, cudaStream_t stream);
// out (n_points, n_dir, 3) = scale * sum over every source of W x (p - s) / |p - s|^3, with src
// (n_src, 3), src_w (n_dir, n_src, 3) and points (n_points, 3) in one frame and unit.
void launch_adm_q_points(const float* src, const float* src_w, int n_src, int n_dir,
                         const float* points, int n_points, double scale, float* out,
                         cudaStream_t stream);
// Fills q_near for slots first_slot .. n_slots - 1, whose flat cell indices are slot_cells, from
// q and each slot's entries. The slots' corners must already be sampled.
void launch_adm_slot_corners(const std::int64_t* slot_cells, int first_slot, int n_slots,
                             const int* list_ptr, const float* entries, int n_dir, const float* q,
                             const GridGeom& g, float* q_near, cudaStream_t stream);
// Sets need[p] = 1 for every grid point some dipole's interpolation reads.
void launch_adm_mark(const double* frames, int n_frames, const float* coil_pos, int n_dip,
                     const GridGeom& g, unsigned char* need, cudaStream_t stream);
// mask[p] = 1 where a grid point falls in the coil's swept (rho, h) profile about any centre's
// axis. profile is (n_rho, n_h) over rho = ir * cell, h = h0 + ih * cell.
void launch_adm_reach(const GridGeom& g, const double* origins, const double* axes, int n_centers,
                      const unsigned char* profile, int n_rho, int n_h, double h0, double cell,
                      unsigned char* mask, cudaStream_t stream);

// out is (k, n_out) float64 with n_out = kSummaryQuantiles + n_q + n_f: the peak, its element's
// barycentre, the centre of gravity of the elements at or above cog_frac times quantile qs[anchor],
// mean and std, then the n_q quantiles qs and the volume at or above fracs[f] times quantile
// qs[anchor]. fields are k (n_tet,) arrays, float64 when f64 and
// float32 otherwise, read at index (n,); w and bary are the region's volumes (n,) and barycentres
// (n, 3). work holds region_summary_work_size(n, k, f64) bytes.
inline constexpr int kSummaryPeak = 0;
inline constexpr int kSummaryPeakLocation = 1;
inline constexpr int kSummaryCenterOfGravity = 4;
inline constexpr int kSummaryMean = 7;
inline constexpr int kSummaryStd = 8;
inline constexpr int kSummaryQuantiles = 9;
inline constexpr int kMaxSummaryQuantiles = 16;
std::size_t region_summary_work_size(int n, int k, bool f64);
void launch_region_summary(const void* const* fields, bool f64, int k, int n, const int* index,
                           const double* w, const double* bary, const double* qs, int n_q,
                           int anchor, const double* fracs, int n_f, double cog_frac, void* work,
                           std::size_t work_bytes, double* out, cudaStream_t stream);

// sum_e += magn[c] and sumsq_e += magn[c]^2 for k <= kMaxStageBlock draws, folded in draw order.
void launch_accumulate_moments_block(const float* const* magn, int k, double* sum_e,
                                     double* sumsq_e, int n, cudaStream_t stream);
// out (n, k) = a (n, p) times s (k, p) transposed, each entry summed in term order.
void launch_row_dot(const double* a, const double* s, double* out, int n, int p, int k,
                    cudaStream_t stream);
// out (n, k) fp64 = a s^T for fp32 a (n, p) and s (k, p), each entry summed in fp32 in term order.
void launch_row_dot_f32(const float* a, const float* s, double* out, int n, int p, int k,
                        cudaStream_t stream);

// out (m, k) = v^T w for a tall, narrow fp64 v (n, m), with w given as column pieces in order, each
// (n, k_i) or, transposed, (k_i, n). With `upper` (k == m) only a <= b is summed and mirrored.
// Every entry is summed in an order set by n alone. work holds gram_work_size(m, k) doubles.
inline constexpr int kGramRows = 32;
inline constexpr int kGramMaxCols = 32;
inline constexpr int kGramThreads = 256;
inline constexpr int kGramBlocks = 256;
inline constexpr int kGramMaxPieces = 4;
inline constexpr int kRowDotRows = 32;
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

// Reciprocity tree code (qtree.cu). Cells are (center xyz, half-width) boxes in mm; a leaf has
// child_lo = -1 and owns points [pt_lo, pt_hi). Sources live in one record array rec: the n_src
// point records, then order^3 equivalent records for each cell of more than order^3 points, at
// that cell's slot (-1 for the others), each qtree_record_floats(n_dir) floats (position, then
// n_dir weight vectors, zero-padded).

int qtree_record_floats(int n_dir);

// Equivalents of the cells listed in `cells`, all of one level and all with a slot; their
// children's must be built.
void launch_qtree_equiv(const int* cells, int n_cells, const float* box, const int* pt_lo,
                        const int* pt_hi, const int* child_lo, const int* child_hi,
                        const int* slot, int n_src, int order, int n_dir, float* rec,
                        cudaStream_t stream);

// Samples the tree field at the wanted nodes of graded lattices and stores it, rotated into the
// lattices' frame, in q (nf floats a node), marking them sampled; clears need; returns how many.
// A node is wanted when unsampled and a corner of a cell need marks by its lowest corner, or within
// dilate nodes of one. Level l: lv[l] = (nx, ny, nz, node offset) (int64), lf[l] = (x0, y0, z0,
// spacing) in the frame (origin, basis: world = origin + basis p), cut into blocks of
// group_nodes a side, blk[l] = (nbx, nby, nbz, block offset). A block's wanted nodes are one group
// of the traversal, so a node's value depends on its block alone. center is the tree's centre,
// scale multiplies the field.
std::int64_t launch_lattice_sample(unsigned char* need, unsigned char* sampled, std::int64_t n_all,
                                   const std::int64_t* lv, const double* lf,
                                   const std::int64_t* blk, int n_levels, std::int64_t n_blocks,
                                   int group_nodes, int dilate, const double* origin,
                                   const double* basis, const double* center, const float* box,
                                   const int* pt_lo, const int* pt_hi, const int* child_lo,
                                   const int* child_hi, const int* slot, float theta, int n_src,
                                   int order, const float* rec, int n_dir, double scale, float* q,
                                   int nf, cudaStream_t stream);

// The tree field at points (n, 3) (world mm), out (n, 3 n_dir) = scale * Q: each point grouped
// with those of its set (set_id, below 2^15) in its cube of side group_mm about the tree's
// centre, so that its value depends on that cube alone.
void launch_qtree_at(const double* points, const double* group_mm, const std::int64_t* set_id,
                     int n, const double* center, const float* box, const int* pt_lo,
                     const int* pt_hi, const int* child_lo, const int* child_hi, const int* slot,
                     float theta, int n_src, int order, const float* rec, int n_dir,
                     double scale, float* out, cudaStream_t stream);

// The tree's point records (see qtree_record_floats) of the adjoint weights of the potentials lam
// (n_dir, n_nodes): record p is node order[p] at src[p] (fp32, 3 floats), with each set's 1/4 sum
// of its elements' currents, computed once for every set and gathered over the node-to-corner CSR.
// roi_slot (n_tet,) is each element's index into roi_alpha, or -1; dirs is (n_dir, 3).
void launch_adjoint_records(const double* lam, int n_nodes, const int* tet_nodes, const float* g,
                            const float* neg_vc, int n_tet, const int* roi_slot,
                            const double* roi_alpha, const double* dirs, int n_dir,
                            const int* ptr, const int* idx, const std::int64_t* order,
                            const float* src, int n_src, float* rec, cudaStream_t stream);
