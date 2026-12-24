"""The GPU state every solve on one mesh shares."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import cupy as cp

from cunibs._common import DEFAULT_REGION, shared_on_host
from cunibs._memory import Arena, build_arena
from cunibs._morton import spatial_order
from cunibs.fem.assembly import (
    build_node2corner,
    conductivity_per_tet,
    fill_stiffness,
    stiffness_pattern,
    tet_geometry,
)
from cunibs.fem.potential import PotentialSolver, prepare_solver
from cunibs.mesh import SKIN_SURFACE_TAG, HeadMesh
from cunibs.metrics import RegionSlice, region_slice, region_tag
from cunibs.solver import recover_nodes

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

    from cunibs.adm.target import ResolvedTarget
    from cunibs.fem.recovery import Recovery, RecoveryOperator
    from cunibs.fem.sweep import SweepBasis
    from cunibs.simulation import Subject


@dataclass(eq=False)
class SolverContext:
    """GPU state shared by all placements for one mesh, laid out along a Morton curve."""

    nodes_mm: cp.ndarray
    tet_nodes: cp.ndarray
    tet_tags: cp.ndarray
    surf_tris: cp.ndarray
    surf_tags: cp.ndarray
    g: cp.ndarray
    vols: cp.ndarray
    # Where every metric and ROI locates an element. HeadMesh computes the same thing on the
    # host, which costs a second on a head mesh, so device consumers take it from here.
    tet_barycenters_mm: cp.ndarray
    neg_vc: cp.ndarray
    solver: PotentialSolver
    node2corner_ptr: cp.ndarray
    node2corner_idx: cp.ndarray
    # The forward RHS operator from fill_stiffness, over the stiffness pattern's rows.
    rhs_indptr: cp.ndarray
    rhs_op: cp.ndarray
    # (n_tri, 3, 3) corner coordinates of the scalp triangles, and their outward normals, in fp32.
    skin_verts: cp.ndarray
    skin_tri_normals: cp.ndarray
    # What every field is summarised over, which a mesh without gray matter leaves empty.
    gray_matter: RegionSlice
    # Filled on first use by ensure_recovery, never by build_context, so a run that asks for no
    # recovery pays neither the build nor the memory. Subject populates it under its own lock. The
    # tissues are those the operator is limited to, or None.
    recovery: dict[tuple[Recovery, frozenset[int] | None], RecoveryOperator] = field(
        default_factory=dict
    )
    # Set only by ensure_sweep_basis. While present, every placement block solve starts from its
    # Galerkin seed rather than from zero.
    sweep_basis: SweepBasis | None = None

    @property
    def n_nodes(self) -> int:
        return int(self.nodes_mm.shape[0])

    def tissues_read(self, rois: Iterable[ResolvedTarget]) -> frozenset[int]:
        """The tissues that a field's summary and its means over ``rois`` are taken in."""
        tags = set() if self.gray_matter.empty else {region_tag(self.gray_matter.region)}
        for roi in rois:
            tags.update(cp.asnumpy(cp.unique(self.tet_tags[roi.elem_idx])).tolist())
        return frozenset(tags)

    @cached_property
    def mesh(self) -> HeadMesh:
        """The mesh on the host, in the order every array here and every field is indexed by."""
        arrays = (self.nodes_mm, self.tet_nodes, self.tet_tags, self.surf_tris, self.surf_tags)
        return HeadMesh(*map(cp.asnumpy, arrays))

    @cached_property
    def host_elements(self) -> dict[str, npt.NDArray[Any]]:
        """What locates a field's elements, as the arrays that every result keeping one shares."""
        return {
            "vols": shared_on_host(self.vols),
            "tet_tags": shared_on_host(self.tet_tags),
            "barycenters_mm": shared_on_host(self.tet_barycenters_mm),
        }


def context_of(subject: Subject | SolverContext) -> SolverContext:
    """The solver context of ``subject``, which may also be a context already.

    Lets every public function that needs the mesh's GPU state take the :class:`Subject` a user
    holds, rather than making them reach for ``subject.context``.
    """
    return subject if isinstance(subject, SolverContext) else subject.context


def _spatially_ordered(
    mesh: HeadMesh, arena: Arena
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Reorder a mesh along a Morton curve, as device arrays the arena keeps.

    This order is the one every array in the context carries, and so the one a caller reads
    results against. Surface rows keep their file order; only the node ids they name move, so the
    surface tags do not move at all.
    """
    nodes_in = cp.asarray(mesh.nodes_mm)
    tets_in = cp.asarray(mesh.tet_nodes)
    node_perm, inverse, tet_perm = spatial_order(nodes_in, tets_in)
    tets_permuted = tets_in[tet_perm]
    tags_in = cp.asarray(mesh.tet_tags)
    surf = cp.asarray(mesh.surf_tris)
    with arena.resident():
        nodes_mm = cp.ascontiguousarray(nodes_in[node_perm])
        tet_nodes = cp.ascontiguousarray(inverse[tets_permuted])
        tet_tags = cp.ascontiguousarray(tags_in[tet_perm])
        surf_tris = cp.ascontiguousarray(inverse[surf]) if surf.shape[0] else surf
        surf_tags = cp.asarray(mesh.surf_tags)
    return nodes_mm, tet_nodes, tet_tags, surf_tris, surf_tags


def skin_triangle_normals(nodes_mm: cp.ndarray, skin_tris: cp.ndarray) -> cp.ndarray:
    """Smoothed outward unit normal ``(n_tri, 3)`` of each skin triangle, fp32.

    Twice over, each node takes the sum of its triangles' vectors, their areas and then their
    normals, and each triangle the direction of the sum of its nodes'.
    """
    tris = cp.ascontiguousarray(skin_tris, dtype=cp.int32)
    if tris.shape[0] == 0:
        return cp.empty((0, 3), dtype=cp.float32)
    ptr, corner = build_node2corner(tris, int(nodes_mm.shape[0]))
    # recover_nodes names an element by any of its corners, four to an element.
    element, ones = 4 * (corner // 3), cp.ones(corner.shape, dtype=cp.float32)

    def at_nodes(v: cp.ndarray) -> cp.ndarray:
        out = cp.empty(nodes_mm.shape, dtype=cp.float32)
        recover_nodes([v], ones, ptr, element, [out], cp.cuda.get_current_stream().ptr)
        return out

    def unit(v: cp.ndarray) -> cp.ndarray:
        # A vector that cancelled stays zero.
        return v / cp.maximum(cp.linalg.norm(v, axis=1, keepdims=True), 1e-30)

    def over_triangles(v: cp.ndarray) -> cp.ndarray:
        return unit(v[tris].sum(axis=1))

    a, b, c = (nodes_mm[tris[:, i]] for i in range(3))
    areas = cp.ascontiguousarray(cp.cross(b - a, c - a), dtype=cp.float32)
    return over_triangles(unit(at_nodes(over_triangles(at_nodes(areas)))))


def build_context(mesh: HeadMesh) -> SolverContext:
    """Build the GPU state shared by all placements.

    The mesh is first laid out along a Morton curve, and every array here and every field a solve
    returns is indexed by that order.

    The context's arrays come from the caller's allocator; everything else is a temporary of the
    build's arena.
    """
    with build_arena() as arena:
        nodes_mm, tet_nodes, tet_tags, surf_tris, surf_tags = _spatially_ordered(mesh, arena)
        n_nodes = int(nodes_mm.shape[0])

        with arena.resident():
            g, vols, barycenters = tet_geometry(nodes_mm, tet_nodes)
        n_invalid = int(cp.count_nonzero((vols <= 0.0) | ~cp.isfinite(vols)))
        if n_invalid:
            subject = "tetrahedron has" if n_invalid == 1 else "tetrahedra have"
            raise ValueError(f"{n_invalid} {subject} zero or non-finite volume")
        ptr, idx = (arena.keep(a) for a in build_node2corner(tet_nodes, n_nodes))
        stiffness = stiffness_pattern(tet_nodes, n_nodes, ptr, idx)
        rhs_indptr = arena.keep(stiffness.indptr)
        vc = vols * conductivity_per_tet(tet_tags)
        with arena.resident():
            neg_vc = -vc
            rhs_op = cp.empty((stiffness.nnz, 4), dtype=cp.float32)
        fill_stiffness(stiffness, g, vc, tet_nodes, ptr, idx, rhs_op)
        del vc
        with arena.resident():
            solver = prepare_solver(stiffness)
            gray_matter = region_slice(vols, barycenters, tet_tags, DEFAULT_REGION)
        del stiffness

        skin_tris = surf_tris[surf_tags == SKIN_SURFACE_TAG]
        skin_verts = arena.keep(nodes_mm[skin_tris].astype(cp.float32))
        skin_tri_normals = arena.keep(skin_triangle_normals(nodes_mm, skin_tris))
    return SolverContext(
        nodes_mm=nodes_mm,
        tet_nodes=tet_nodes,
        tet_tags=tet_tags,
        surf_tris=surf_tris,
        surf_tags=surf_tags,
        g=g,
        vols=vols,
        tet_barycenters_mm=barycenters,
        neg_vc=neg_vc,
        solver=solver,
        node2corner_ptr=ptr,
        node2corner_idx=idx,
        rhs_indptr=rhs_indptr,
        rhs_op=rhs_op,
        skin_verts=skin_verts,
        skin_tri_normals=skin_tri_normals,
        gray_matter=gray_matter,
    )
