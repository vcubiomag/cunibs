#pragma once
#include "core/common.hpp"

struct FieldLevel;

// Launchers for the mesh-side stages: the P1 operator, the assembled system, and the
// post-processing that turns a solved potential back into a field.

// Per tetrahedron, its basis functions' gradients (n_tet, 4, 3) in 1/m, volume in m^3 and
// barycentre in mm.
void launch_tet_geometry(const double3* nodes_mm, const int4* tet_nodes, float3* g, float* vols,
                         double3* centers_mm, int n_tet, cudaStream_t stream);

// The stiffness matrix's values over its pattern indptr/indices, whose rows cover every (i, j) the
// tetrahedra touch, and unless op is null the forward right-hand side's operator over the same,
// (Bx, By, Bz, column's bits). vc[e] = vols[e] * cond[e], and ptr/idx is the node2corner map.
void launch_assemble_rows(const float3* g, const float* vc, const int4* tet_nodes, const int* ptr,
                          const int* idx, const int* indptr, const int* indices, float* values,
                          float4* op, int n_rows, cudaStream_t stream);

// out (k, n_roi): each draw's volume-weighted mean over ROI r, whose elements and weights are
// [roi_ptr[r], roi_ptr[r + 1]) of elem and weight.
void launch_roi_means(const Pack<const float>& fields, int k, const int* roi_ptr, const int* elem,
                      const float* weight, int n_roi, float* out, cudaStream_t stream);

// b (n_parts, n_nodes): the RHS of each part's elements for one nodal dA/dt, part[e] being in
// [0, n_parts).
inline constexpr int kMaxRhsParts = 12;
void launch_rhs_parts(const float3* dadt, const float3* g, const float* neg_vc,
                      const std::int8_t* part, const int4* tet_nodes, const int* ptr,
                      const int* idx, float* b, int n_parts, int n_nodes, cudaStream_t stream);

// b = B a, (n_nodes, k), for the operator op of launch_assemble_rows and a nodal dA/dt a,
// (n_nodes, k, 3).
void launch_rhs_operator(const int* indptr, const float4* op, const float* a, float* b,
                         int n_nodes, int k, cudaStream_t stream);

// The CSR rows below are built in two passes. Without `out`, out_ptr[i + 1] takes row i's length,
// and with it the rows that out_ptr then offsets are written, their nodes increasing.

// Row i: the nodes of the tetrahedra in segment i of a corner CSR (c = 4e + i), node2corner's for
// the stiffness pattern.
void launch_incident_nodes(const int4* tet_nodes, const int* ptr, const int* idx, int* out_ptr,
                           int* out, int n_rows, cudaStream_t stream);

// Row i: slot i's recovery patch, over the first rings as a CSR of slots. A slot whose ring has
// fewer than kMinPatchNodes takes the union of its neighbours' rings.
//
// A fit through barely more nodes than it has terms interpolates rather than averages. 16 leaves
// the quadratic rung's 9 terms that margin, and most of a head mesh's slots on the cubic rung,
// which wants 20 nodes for its 16.
constexpr int kMinPatchNodes = 16;
void launch_patch_nodes(const int* ring_ptr, const int* ring_idx, int* out_ptr, int* out,
                        int n_slots, cudaStream_t stream);

// E and |E| on the elements for k placements, from their potentials v (n_nodes, k) and nodal dA/dt
// (n_nodes, n_dadt), of which an element takes its nodes' mean. n_dadt is k, or 1 for one field
// that every placement shares. A null column of e_out or magn_out is not written.
void launch_reconstruct(const double* v, const int4* tet_nodes, const float3* g,
                        const float3* dadt, int n_dadt, const Pack<float3>& e_out,
                        const Pack<float>& magn_out, int n_tet, int k, cudaStream_t stream);

// A "slot" is what a patch is fitted around: a node in the global mode, a (node, tissue) pair in
// the tissue-restricted ones. The SPR entry points take a corner CSR over slots, in the same
// c = 4e + i encoding rhs.cu uses; the harmonic ones take a CSR of patch nodes. Either way the
// per-slot reduction order is fixed by the CSR's build.

// One scalar weight per corner, from a linear least-squares fit over each slot's patch. A slot
// whose status is 1 on entry takes the volume-weighted average, and one whose patch determines no
// fit is set to 1 and takes it too.
void launch_spr_weights(const double3* barycenters_mm, const double3* nodes_mm, const float* vols,
                        const int* ptr, const int* idx, const int* slot_node, float* w,
                        std::int8_t* status, int n_slots, cudaStream_t stream);

// e_in is on the elements and e_slots on the slots.
void launch_recover_nodes(const Pack<const float3>& e_in, const float* w, const int* ptr,
                          const int* idx, const Pack<float3>& e_slots, int n_slots, int k,
                          cudaStream_t stream);

// Harmonic-constrained potential recovery. pptr/pidx is a CSR of patch NODES per slot, not
// corners, and w carries a 3-vector per entry, per metre: grad_v[s] = sum_m w[s,m] * v[m].
//
// The slots active[0, n) are fitted, each in the widest basis its patch can carry, which status[s]
// records: 0 harmonic cubic, 1 harmonic quadratic, 2 linear, 3 no gradient determined.
void launch_hpr_weights(const double3* nodes_mm, const int* pptr, const int* pidx,
                        const int* slot_node, float* w, std::int8_t* status, const int* active,
                        int n, cudaStream_t stream);

// v and dadt are as in launch_reconstruct, and work holds two floats per value of v. Only the slots
// active[0, n) are written, or the first n when active is null.
void launch_hpr_grad(const double* v, const float3* w, const int* pptr, const int* pidx,
                     const int* slot_node, const float3* dadt, int n_dadt,
                     const Pack<float3>& e_slots, const int* active, int n, int k, int n_nodes,
                     float* work, cudaStream_t stream);

// slots holds the slot that each of an element's corners reads back from. A null column of e_out or
// magn_out is not written. Only the elements active[0, n) are written, or the first n when active
// is null.
void launch_recover_elements(const Pack<const float3>& e_slots, const int4* slots,
                             const Pack<float3>& e_out, const Pack<float>& magn_out,
                             const int* active, int n, int k, cudaStream_t stream);

// Queries of a surface of triangles, three corners each in tris, in fp32.

// The triangle nearest each point, the lowest index among equals, its squared distance and its
// nearest point.
struct NearestTriangle {
    float d2;
    int tri;
    float3 at;
};
void launch_nearest_triangle(const float3* points, int n_points, const float3* tris, int n_tri,
                             NearestTriangle* out, cudaStream_t stream);

// How far along each ray it first meets the surface past min_t, infinity where it does not. to_ray
// (n_rays, 3) holds the rows of the affines that take a ray's start to the origin and its direction
// to z.
void launch_ray_first_hit(const float4* to_ray, int n_rays, const float3* tris, int n_tri,
                          float min_t, float* out, cudaStream_t stream);

// Twice the vector area of the triangles that come within radius of each point and face along its
// direction.
void launch_disc_areas(const float3* points, const float3* facing, int n_points,
                       const float3* tris, int n_tri, float radius, float3* out,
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

// y (m, k) = q^T b for q (n, m), b (n, k), all fp32, k <= kMaxStageBlock and each column's
// arithmetic independent of k. partials (tiles, m, k) is scratch: the rows are summed in `tiles`
// runs.
void launch_basis_project(const float* q, const float* b, int n, int m, int k, int tiles,
                          float* partials, float* y, cudaStream_t stream);
// out (n, k) = q y for q (n, m) and y (m, k), under the same rules.
void launch_basis_expand(const float* q, const float* y, int n, int m, int k, float* out,
                         cudaStream_t stream);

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
