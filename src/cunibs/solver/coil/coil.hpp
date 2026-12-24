#pragma once
#include "core/common.hpp"

#include <array>
#include <vector>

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

// The scalp's triangles, three corners each in mm in the head's frame, wound so that their normals
// point out, and a grid of cubic cells of side `size` from `low` over them: cell c holds triangles
// [cell_ptr[c], cell_ptr[c + 1]), each in the cell of its centroid, cells in C order. sphere is
// each triangle's centroid and radius about it, and max_radius the largest.
struct Scalp {
    const float3* tris;
    int n_tri;
    const float4* sphere;
    const int* cell_ptr;
    float low[3];
    float size;
    int n[3];
    float max_radius;
};

// The height of a map node with no scalp under it, below any head.
inline constexpr float kNoScalp = -1e3f;

// height[j * pitch + i], for nodes at step (i, j) - step (n - 1) / 2 across the press axis: the
// highest point along the axis within `clearance` of the scalp, or kNoScalp. to_map holds the rows
// of the affine that takes the head's frame to the map's, whose z axis is the press axis.
void launch_contact_map(const Scalp& scalp, const std::array<float, 12>& to_map, int n, int pitch,
                        float step, float clearance, float* height, cudaStream_t stream);

// A contact map as a pose reads it: a texture that interpolates between its nodes, a point x mm
// from the press axis at coordinate inv x + mid. normal_mm is the radius of the disc a pose's local
// normal is taken over, or 0 for a map whose normal is the press axis everywhere.
struct MapView {
    cudaTextureObject_t height;
    float inv;
    float mid;
    float normal_mm;
};

// A coil's contact points, in mm in its own frame.
struct ContactPoints {
    const float4* at;
    int n;
};

// Where poses (n_poses, 5) = (u, v, theta, a, b) rest on the map: out (n_poses, 3) holds the rows
// of the affines from the coil's frame to the map's, NaN for a pose that cannot rest.
void launch_contact_pose(const float* params, int n_poses, const MapView& map,
                         const ContactPoints& points, float4* out, cudaStream_t stream);

// One level of a graded field lattice in the map frame: node (i, j, k) at
// (x0, y0, z0) + step (i, j, k), inv = 1 / step, nodes numbered from node_off in C order. Its
// refinement has half the step and (2 nx - 1, 2 ny - 1, 2 nz - 1) nodes from fine_off. The
// sampler cuts a level into blocks of LatticeBlock nodes, numbered from block_off.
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

// A field node holds n_dir vectors in the map frame.
constexpr int field_node_floats(int n_dir) { return whole_quads(3 * n_dir); }

// What a pose's functional reads: the coil's dipoles (its own frame, mm and A m^2) and the graded
// field lattices. fine holds the nodes of the lattices' refinements, NaN where not sampled, and
// need receives the unsampled lattice cells a pose reads, each marked at its lowest corner.
struct CoilField {
    const float3* dip_pos;
    const float3* dip_mom;
    int n_dip;
    const FieldLevel* levels;
    int n_levels;
    float r0;
    const float* fine;
    unsigned char* need;
    float didt;
};

// One CMA-ES run, all in mm: the coil's hotspot across the press axis, then the handle angle and
// the two tilts times the lever. factor is the lower Cholesky factor of cov, width the largest
// standard deviation of a coordinate. A run whose last generation read unsampled field nodes is
// `waiting` and repeats that generation at the next call.
struct EvolveRun {
    float mean[5];
    float cov[5][5];
    float factor[5][5];
    float path_c[5];
    float path_s[5];
    float best_x[5];
    float best_f;
    float sigma;
    float width;
    int gen;
    int done;
    int waiting;
};
// The Python side packs a run as this many 4-byte words.
inline constexpr int kEvolveRunWords = 76;
static_assert(sizeof(EvolveRun) == kEvolveRunWords * 4);

// How runs search: candidates a generation, the hotspot (hx, hy) in the coil's frame, kept within
// `window` of the press axis, the tilt kept under `cap`, and the width at which, or the generation
// after which, a run is done. Draws depend on seed, search, the run, its generation and the
// candidate only.
struct EvolveSettings {
    int population;
    float lever;
    float cap;
    float window;
    float hx;
    float hy;
    float stop_width;
    int max_gen;
    unsigned seed;
    unsigned search;
};

// n_gen generations of every live run, in place.
void launch_contact_evolve(EvolveRun* runs, int n_runs, const EvolveSettings& settings,
                           const MapView& map, const ContactPoints& points,
                           const CoilField& field, int n_dir, int n_gen, cudaStream_t stream);

// A coil's casing triangles, three corners each in mm in its own frame, in poses (n_poses, 3), the
// rows of the affines from it to the head's.
struct PosedCasing {
    const float3* tris;
    int n_tri;
    const float4* poses;
    int n_poses;
};

// A pose's least distance from the casing to the scalp, inf where that is past the reach it was
// looked for in, and the shortest translation that, to first order, moves every pair of triangles
// within that reach at least the clearance apart.
using CasingPush = std::pair<float, std::array<double, 3>>;
std::vector<CasingPush> launch_casing_push(const Scalp& scalp, const PosedCasing& casing,
                                           double clearance, float reach, cudaStream_t stream);

// Lowers within[pose] to the pose's least distance from the casing to the scalp where that is less.
void launch_casing_distance(const Scalp& scalp, const PosedCasing& casing, float* within,
                            cudaStream_t stream);
