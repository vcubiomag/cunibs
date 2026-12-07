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

// out (n_points, 3): for each point, the sum of the area-weighted normals of the scalp triangles
// that have a positive component along the point's `facing` direction and whose closest point to
// it lies within `radius`. verts is (n_tri, 3, 3) and tnorm (n_tri, 3). A point's sum does not
// depend on the others in the call.
void launch_disc_normals(const double* points, const double* facing, const double* verts,
                         const double* tnorm, double radius, double* out, int n_points, int n_tri,
                         cudaStream_t stream);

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

// The map's bounds on a lattice of tiles, tile (i, j) centred at (x0, y0) + step (i, j) and taken
// over the map's nodes within half of it: planes (nx * ny, 4) its plane (height at the centre, the
// two slopes) and how far the map rises above it, tops (nx * ny) its largest height.
struct SeatTiles {
    const float4* planes;
    const float* tops;
    ContactMapGeom g;
    float inv;
};

void launch_contact_tiles(const float* height, const ContactMapGeom& g, const ContactMapGeom& t,
                          int half, float* planes, float* tops, cudaStream_t stream);

// Groups of clusters a pose's seat can open at once.
constexpr int kMaxSupers = 2048;

// Everything a pose's seat reads: the contact map and its tiles (for clusters, then for groups of
// them, each tile's window covering a cluster's or a group's box), the unnormalised local normals
// in the map frame, and the coil's contact points in clusters, the clusters in groups (coil frame,
// mm). A box is its centre and three half-axis vectors, 12 floats; sup_rep is each group's
// head-most point.
struct SeatArgs {
    const float* height;
    ContactMapGeom g;
    float inv_step;
    SeatTiles tiles[2];
    const float* nmap;
    ContactMapGeom ng;
    const float4* clusters;
    const int* cl_ptr;
    const float4* points;
    const float4* supers;
    const int* sup_ptr;
    const int* sup_rep;
    int n_supers;
};

// Frames (n_poses, 4, 4) world mm, seats (n_poses,) and fault flags for poses (n_poses, 5) =
// (u, v, theta, a, b) seated on the map.
void launch_contact_pose(const double* params, int n_poses, const ContactFrame& frame,
                         const SeatArgs& args, double* frames, float* seat, int* flags,
                         cudaStream_t stream);

// One level of a graded field lattice in the map frame: node (i, j, k) at
// (x0, y0, z0) + step (i, j, k), inv = 1 / step, nodes numbered from node_off in C order. Its
// refinement has half the step and (2 nx - 1, 2 ny - 1, 2 nz - 1) nodes from fine_off. The
// sampler cuts a level into blocks of its group size a side, numbered from block_off.
struct FieldLevel {
    float x0;
    float y0;
    float z0;
    float inv;
    int nx;
    int ny;
    int nz;
    float step;
    long long node_off;
    long long fine_off;
    long long block_off;
};
// The Python side packs a level as this many int64 words.
inline constexpr int kFieldLevelWords = 7;
static_assert(sizeof(FieldLevel) == kFieldLevelWords * sizeof(long long));

// What a pose's functional reads beside its seat's arrays: the coil's dipoles (coil frame, mm and
// A m^2) and the graded field lattices. fine holds n_dir * 3 map-frame components per node of the
// lattices' refinements, NaN where not sampled, and need receives the lattice cells a pose would
// read, each marked at its lowest corner.
struct PoseArgs : SeatArgs {
    const float* dip_pos;
    const float* dip_mom;
    int n_dip;
    const FieldLevel* levels;
    int n_levels;
    float r0;
    const float* fine;
    unsigned char* need;
    double didt;
};

// Contact points that held up a generation's best candidates, which the next one's try first.
constexpr int kHints = 8;

// n_gen generations of a CMA-ES search in place for each of n_runs runs, lam candidates each, every
// live run's candidates scored in one launch per generation. A run searches in mm: its hotspot
// (hx, hy in the coil frame) across the press axis, kept within window, then the handle angle and
// the two tilts times lever, the tilt kept under cap. mean, path_c, path_s and best_x are
// (n_runs, 5), cov and its lower Cholesky factor (n_runs, 5, 5), contact (n_runs, kHints), sigma,
// width, best_f, gen, done and flags (n_runs,); cand (n_runs, lam, 5), score and cand_contact
// (n_runs, lam) are scratch. Start with cov and factor the identity, the paths 0, best_f -inf,
// contact -1 and flags 4: a run with flag 4 waits for the nodes its generation reads, whose cells a
// call with mark marks; sample them, clear the flag, and call again. A run is done when its width,
// the largest standard deviation of a coordinate, falls below sigma_stop or after max_gen
// generations. Draws depend on seed, search, the run, its generation and the candidate only.
void launch_contact_evolve(float* mean, float* sigma, float* cov, float* factor, float* width,
                           float* path_c, float* path_s, float* best_x, double* best_f, int* gen,
                           int* done, int* flags, int* contact, float* cand, double* score,
                           int* cand_contact, int n_runs, int lam, const PoseArgs& args, int n_dir,
                           bool magnitude, double lever, double cap, double window, double hx,
                           double hy, double sigma_stop, int max_gen, unsigned seed,
                           unsigned search, int n_gen, bool mark, cudaStream_t stream);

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
