#pragma once
#include "core/common.hpp"

// Launchers for the coil-side stages: where the coil sits on the scalp, and the field its
// dipoles induce.

// dA/dt at n_nodes nodes (fp64, mm) for k placements of one coil: pos_m and mom are its (n_dip, 3)
// coil-frame dipoles in fp64, transforms the k (4, 4) coil-to-head affines in mm. Column c of node
// n lands at out[n * out_stride + 3 c], so out_stride = 3k fills an interleaved (n, k, 3) block.
void launch_dadt_block(const double* pos_m, const double* mom, const double* transforms,
                       int n_dip, int k, const double* nodes_mm, int n_nodes, float* out,
                       int out_stride, float didt, cudaStream_t stream);

void launch_dadt_element_average(const float* dadt_nodes, const int* tet_nodes, float* dadt_elm,
                                 int n_tet, cudaStream_t stream);

// handles may be null, for callers that want only the scalp projection and normal; the frame
// then takes an arbitrary but deterministic in-plane axis. degenerate (n_pl) is set to 1 where
// a supplied handle left the in-plane axis undefined and that same fallback was used instead;
// pass null alongside a null handles, where the flag would carry no information. The transform
// is orthonormal either way, except that a non-finite centre gets an all-NaN transform and the
// flag.
// verts is (n_tri, 3, 3) and tnorm (n_tri, 3); out is (n_pl, 4, 4).
void launch_place(const double* centers, const double* handles, const double* dists,
                  const double* verts, const double* tnorm, double* out, int* degenerate,
                  int n_pl, int n_tri, cudaStream_t stream);

// A lattice across the press axis in the map frame, in mm: node (i, j) sits at
// (x0 + i step, y0 + j step), and arrays over it are (nx, ny) row-major.
struct ContactMapGeom {
    float x0;
    float y0;
    float step;
    int nx;
    int ny;
};

// The map frame in world mm: its origin on the scalp, the two axes across the press axis and the
// outward press axis itself.
struct ContactFrame {
    double origin[3];
    double t1[3];
    double t2[3];
    double n0[3];
};

// The height along the press axis below which a point comes within clearance of the scalp, at
// each lattice node (-inf where no scalp lies under it). verts (n_tri, 3, 3) and normals
// (n_tri, 3) are the scalp in the map frame; bits is (nx * ny) scratch.
void launch_contact_map(const float* verts, const float* normals, int n_tri,
                        const ContactMapGeom& g, float clearance, unsigned* bits, float* height,
                        cudaStream_t stream);

// The map's sparse table: out (levels, nx, ny), level k at (i, j) the largest height over the
// 2^k x 2^k nodes from (i, j), clipped at the lattice edge; level 0 is the map itself.
void launch_contact_rmq(const float* height, const ContactMapGeom& g, int levels, float* out,
                        cudaStream_t stream);

// Frames (n_poses, 4, 4) world mm, seats (n_poses,) and fault flags for poses (n_poses, 5) =
// (u, v, theta, a, b) seated on the map. nmap is (ng.nx, ng.ny, 3) unnormalised local normals in
// the map frame; clusters (n_clusters, 4) are each cluster's coil-frame box centre (and radius) in
// mm and cl_ext (n_clusters, 4) its half-extents, cl_ptr its CSR into points (n_points, 3)
// coil-frame mm, with each cluster's head-most point first. rmq is the map's sparse table.
void launch_contact_pose(const double* params, int n_poses, const ContactFrame& frame,
                         const float* height, const ContactMapGeom& g, const float* rmq,
                         int rmq_levels, const float* nmap, const ContactMapGeom& ng,
                         const float* clusters, const float* cl_ext, const int* cl_ptr,
                         int n_clusters, const float* points, double* frames, float* seat,
                         int* flags, cudaStream_t stream);

// One level of a graded field lattice in the map frame: node (i, j, k) at
// (x0, y0, z0) + step (i, j, k), inv = 1 / step, nodes numbered from node_off in C order.
struct FieldLevel {
    float x0;
    float y0;
    float z0;
    float inv;
    int nx;
    int ny;
    int nz;
    int pad;
    long long node_off;
};

// Everything a pose's seat and functional read: the contact map and its sparse table, the local
// normals, the coil's contact clusters and dipoles (coil frame, mm and A m^2), and the graded
// field lattices: q holds n_dir * 3 map-frame components per node, sampled marks the nodes that
// hold them, and need receives the unsampled corners a pose would read.
struct PoseArgs {
    const float* height;
    ContactMapGeom g;
    // The map's sparse table, rmq_levels levels of (nx, ny).
    const float* rmq;
    int rmq_levels;
    const float* nmap;
    ContactMapGeom ng;
    // Each cluster's box centre (and radius) and half-extents, its CSR into points.
    const float4* clusters;
    const float4* cl_ext;
    const int* cl_ptr;
    int n_clusters;
    const float* points;
    // Clusters grouped into superclusters, each its box, its CSR of clusters, and the index of
    // its head-most point.
    const float4* supers;
    const float4* sup_ext;
    const int* sup_ptr;
    const int* sup_rep;
    int n_supers;
    const float* dip_pos;
    const float* dip_mom;
    int n_dip;
    const FieldLevel* levels;
    int n_levels;
    float r0;
    const float* q;
    const unsigned char* sampled;
    unsigned char* need;
    double didt;
};

// Seats and functional (n_poses, n_dir) of poses (n_poses, 5); a pose reading an unsampled cell
// gets flag 4. With mark, only the corners every pose needs are marked, and out is not written.
void launch_contact_evaluate(const double* params, int n_poses, const PoseArgs& args,
                             int n_dir, bool mark, const float* seat_in, double* out, float* seat,
                             int* flags, cudaStream_t stream);

// n_iter trust-region iterations in place from each start, every live start's 32 candidates
// scored in one launch per iteration. x, step and model are (n_starts, 5), fx, iters, done,
// flags and contact (n_starts,), cand (n_starts, 32, 5), score and cand_contact (n_starts, 32)
// scratch; contact starts at -1 and carries each start's seating point between calls; step0
// (5,) the first steps and fit (21, 31) the stencil's least-squares quadratic fit. A start is
// done when its step falls below tol or it reaches max_iter; flag 4 means a pose read an unsampled
// cell, which it marked: sample, clear done and flags, and call again to resume. A candidate whose
// hotspot (hx, hy), turned by its handle angle, lies past window from the press axis is pulled
// back to it.
void launch_contact_refine(double* x, double* fx, double* step, double* model, int* iters,
                           int* done, int* flags, double* cand, double* score, int* contact,
                           int* cand_contact, int n_starts,
                           const double* step0, const double* fit, const PoseArgs& args,
                           int n_dir, bool magnitude, double cap, double window, double hx,
                           double hy, double tol, double gain, int n_iter, int max_iter,
                           cudaStream_t stream);

// Floats per graded-field node for n_dir weight sets (3 n_dir, padded to whole float4s).
int field_node_floats(int n_dir);

// A uniform grid of scalp triangles: cells of side size from origin (world mm), n per axis.
struct ScalpBins {
    double origin[3];
    float size;
    int n[3];
};

// For each frame (n_frames, 4, 4) placing the casing triangles (n_casing, 3, 3) (coil-frame mm),
// each casing triangle's least distance to the scalp triangles (bin-relative mm, binned by
// cell_ptr / cell_tri, each entry's triangle's bounding sphere (centre, radius) in sphere) and the
// unit vector from the scalp's closest point to the casing's, out (n_frames, n_casing, 4);
// distance inf when nothing lies within reach, or for a triangle active (optional) leaves out.
void launch_casing_clearance(const double* frame, int n_frames, const float* casing,
                             int n_casing, const float* scalp, const float* scalp_n,
                             const int* cell_ptr, const int* cell_tri, const float* sphere,
                             const ScalpBins& bins, float reach, const unsigned char* active,
                             float* out, cudaStream_t stream);

// From the contacts con (n_frames, n_casing, 4) of launch_casing_clearance: each pose's least
// distance (clear), and for one short of clearance - tol the shortest first-order push clearing
// its contacts within clearance + reach, added to its frame (moved its length). status: 0 clear,
// 1 moved, 2 too many contacts for the device (solve on the host), 3 no translation clears it.
// active (n_casing) then marks the triangles the largest move can bring within clearance + reach.
void launch_casing_push(const float* con, int n_frames, int n_casing, double clearance,
                        double reach, double tol, double* frames, int* status, double* moved,
                        float* clear, unsigned char* active, cudaStream_t stream);
