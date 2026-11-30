"""The reciprocity field at arbitrary points by a tree code over the head nodes.

``Q(p) = (μ0/4π) Σ_n W_n × (p - r_n) / |p - r_n|³`` is the curl of three Laplace potentials with
charges ``W_n``. The nodes are sorted into an octree once per subject. For each target, every
cell gets Chebyshev equivalents of its weights. A group of points then sums a far cell's
equivalents, and a near leaf's nodes directly. Groups are fixed cubes of space, so a point's value
does not depend on what is evaluated with it.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs.solver import (
    adjoint_records,
    qtree_at,
    qtree_equiv,
    qtree_record_floats,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.fem.solve import SolverContext

# μ0/4π with coordinates in mm: (p - r) / |p - r|^3 in mm^-2 is 1e-6 of it in m^-2.
_SCALE_MM = 1e-7 * 1e6
_DEPTH = 10
LEAF_SIZE = 48
ORDER = 5
THETA = 0.5
GROUP_MM = 4.0


@dataclass(frozen=True, eq=False)
class SourceTree:
    """An octree over a subject's nodes: their order, positions about ``center`` (fp32 mm), and per
    cell a box ``(center, half-width)``, its node range and, for internal cells, its children."""

    center: npt.NDArray[np.float64]
    order: cp.ndarray
    src: cp.ndarray
    box: cp.ndarray
    pt_lo: cp.ndarray
    pt_hi: cp.ndarray
    child_lo: cp.ndarray
    child_hi: cp.ndarray
    levels: list[cp.ndarray]  # cell ids per level, root first
    # Per order: each cell's equivalent slot and the slotted cells of each level (see _equiv_plan).
    plans: dict = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True, eq=False)
class _EquivPlan:
    slot: cp.ndarray
    n_equiv: int
    levels: list[cp.ndarray]  # deepest first, none empty


def _equiv_plan(tree: SourceTree, order: int) -> _EquivPlan:
    """Which cells carry Chebyshev equivalents: those of more than order^3 nodes, since the
    traversal sums a smaller cell through its nodes."""
    plan = tree.plans.get(order)
    if plan is None:
        big = (tree.pt_hi - tree.pt_lo) > order**3
        slot = cp.where(big, cp.cumsum(big) - 1, -1).astype(cp.int32)
        levels = [lv[big[lv]] for lv in reversed(tree.levels)]
        plan = _EquivPlan(
            slot=slot,
            n_equiv=int(big.sum()),
            levels=[lv for lv in levels if int(lv.shape[0])],
        )
        tree.plans[order] = plan
    return plan


# The tree-ordered node records: position, then each direction's weights, zero-padded to width.
_point_records = cp.ElementwiseKernel(
    "raw float32 src, raw float64 w, raw int64 order, int32 n_src, int32 n_dir, int32 width",
    "raw float32 rec",
    """
    const long long p = i / width;
    const int f = i % width;
    float v = 0.0f;
    if (f < 3) {
        v = src[3 * p + f];
    } else if (f < 3 + 3 * n_dir) {
        const int d = (f - 3) / 3, a = (f - 3) % 3;
        const long long node = order[p];
        v = (float)w[((long long)d * n_src + node) * 3 + a];
    }
    rec[i] = v;
    """,
    "cunibs_qtree_point_records",
)


def _morton(q: cp.ndarray) -> cp.ndarray:
    code = cp.zeros(q.shape[0], dtype=cp.int64)
    for b in range(_DEPTH):
        for d in range(3):
            code |= ((q[:, d] >> b) & 1) << (3 * b + (2 - d))
    return code


def build_source_tree(nodes_mm: cp.ndarray, leaf_size: int = LEAF_SIZE) -> SourceTree:
    """The octree of ``nodes_mm`` with leaves of at most ``leaf_size`` nodes."""
    nodes = cp.asarray(nodes_mm, dtype=cp.float64)
    lo, hi = cp.asnumpy(nodes.min(0)), cp.asnumpy(nodes.max(0))
    center = 0.5 * (lo + hi)
    half = 0.5 * float((hi - lo).max()) * (1.0 + 1e-6) + 1e-6
    rel = nodes - cp.asarray(center)
    q = cp.clip(
        ((rel + half) / (2.0 * half) * (1 << _DEPTH)).astype(cp.int64), 0, (1 << _DEPTH) - 1
    )
    code = _morton(q)
    order = cp.argsort(code, kind="stable")
    code = code[order]
    n = int(code.shape[0])

    boxes, lo_l, hi_l, leaf_l, prefix_l = [], [], [], [], []
    starts = cp.zeros(1, dtype=cp.int64)
    ends = cp.asarray([n], dtype=cp.int64)
    prefix = cp.zeros(1, dtype=cp.int64)
    for level in range(_DEPTH + 1):
        size = 2.0 * half / (1 << level)
        ijk = cp.zeros((prefix.shape[0], 3), dtype=cp.int64)
        for b in range(level):
            for d in range(3):
                ijk[:, d] |= ((prefix >> (3 * b + (2 - d))) & 1) << b
        ctr = -half + (ijk.astype(cp.float64) + 0.5) * size
        boxes.append(cp.concatenate([ctr, cp.full((ctr.shape[0], 1), 0.5 * size)], axis=1))
        count = ends - starts
        leaf = (count <= leaf_size) | (level == _DEPTH)
        lo_l.append(starts)
        hi_l.append(ends)
        leaf_l.append(leaf)
        prefix_l.append(prefix)
        if bool(leaf.all()):
            break
        # The next level: every internal cell's points, split where their prefix changes.
        par_lo, par_hi = starts[~leaf], ends[~leaf]
        seg = par_hi - par_lo
        offsets = cp.concatenate([cp.zeros(1, dtype=cp.int64), cp.cumsum(seg)])
        total = int(offsets[-1])
        owner = cp.searchsorted(offsets[1:], cp.arange(total), side="right")
        idx = par_lo[owner] + (cp.arange(total) - offsets[owner])
        pre = code[idx] >> (3 * (_DEPTH - level - 1))
        new = cp.ones(total, dtype=cp.bool_)
        new[1:] = pre[1:] != pre[:-1]
        first = cp.flatnonzero(new)
        starts = idx[first]
        last = cp.concatenate([first[1:], cp.asarray([total])]) - 1
        ends = idx[last] + 1
        prefix = pre[first]

    # Flatten, root first, and link children: a cell's children are the next level's cells whose
    # prefix, shifted down a level, is its own.
    base = np.cumsum([0] + [int(b.shape[0]) for b in boxes])
    child_lo = []
    child_hi = []
    for level in range(len(boxes)):
        nl = int(boxes[level].shape[0])
        clo = cp.full(nl, -1, dtype=cp.int64)
        chi = cp.full(nl, -1, dtype=cp.int64)
        if level + 1 < len(boxes):
            parent_of = prefix_l[level + 1] >> 3
            a = cp.searchsorted(parent_of, prefix_l[level], side="left")
            b = cp.searchsorted(parent_of, prefix_l[level], side="right")
            internal = ~leaf_l[level]
            clo = cp.where(internal, a + base[level + 1], -1)
            chi = cp.where(internal, b + base[level + 1], -1)
        child_lo.append(clo)
        child_hi.append(chi)
    levels = [cp.arange(base[i], base[i + 1], dtype=cp.int32) for i in range(len(boxes))]
    return SourceTree(
        center=center,
        order=order,
        src=cp.ascontiguousarray(rel[order], dtype=cp.float32),
        box=cp.ascontiguousarray(cp.concatenate(boxes), dtype=cp.float32),
        pt_lo=cp.concatenate(lo_l).astype(cp.int32),
        pt_hi=cp.concatenate(hi_l).astype(cp.int32),
        child_lo=cp.concatenate(child_lo).astype(cp.int32),
        child_hi=cp.concatenate(child_hi).astype(cp.int32),
        levels=levels,
    )


_tree_cache: dict[int, SourceTree] = {}


def source_tree(ctx: SolverContext) -> SourceTree:
    """The subject's node octree, built once per context."""
    key = id(ctx)
    tree = _tree_cache.get(key)
    if tree is None:
        tree = build_source_tree(ctx.nodes_mm)
        _tree_cache[key] = tree
        weakref.finalize(ctx, _tree_cache.pop, key, None)
    return tree


@dataclass(frozen=True, eq=False)
class TreeField:
    """One target's reciprocity field over a source tree: one record array of the nodes (in tree
    order) and every cell's Chebyshev equivalents, each a position and its weights."""

    tree: SourceTree
    rec: cp.ndarray
    slot: cp.ndarray
    n_directions: int
    order: int
    theta: float

    def at(self, points_mm: npt.ArrayLike, group_mm: float = GROUP_MM) -> cp.ndarray:
        """``Q`` at world points ``(N, 3)`` in mm, as ``(N, D, 3)`` float32 in SI units."""
        return self.at_sets([(points_mm, group_mm)])[0]

    def at_sets(self, sets: list[tuple[npt.ArrayLike, float]]) -> list[cp.ndarray]:
        """``Q`` at several point sets, each grouped in cubes of its own size, in one pass."""
        pts = [cp.asarray(p, dtype=cp.float64).reshape(-1, 3) for p, _ in sets]
        sizes = [int(p.shape[0]) for p in pts]
        d = self.n_directions
        if sum(sizes) == 0:
            return [cp.empty((n, d, 3), dtype=cp.float32) for n in sizes]
        res = self.at_grouped(
            cp.concatenate(pts),
            cp.concatenate(
                [cp.full(n, g, dtype=cp.float64) for n, (_, g) in zip(sizes, sets, strict=True)]
            ),
            cp.concatenate([cp.full(n, k, dtype=cp.int64) for k, n in enumerate(sizes)]),
        )
        bounds = np.cumsum([0, *sizes])
        return [res[bounds[k] : bounds[k + 1]].reshape(-1, d, 3) for k in range(len(sets))]

    def at_grouped(
        self, points_mm: cp.ndarray, group_mm: cp.ndarray, set_id: cp.ndarray
    ) -> cp.ndarray:
        """``Q`` at world points ``(N, 3)`` as ``(N, D * 3)``, each point grouped with those of its
        set in its cube of side ``group_mm``. A point's value depends only on its cube."""
        tree = self.tree
        n = int(points_mm.shape[0])
        out = cp.empty((n, 3 * self.n_directions), dtype=cp.float32)
        qtree_at(
            cp.ascontiguousarray(points_mm, dtype=cp.float64),
            cp.ascontiguousarray(group_mm, dtype=cp.float64),
            cp.ascontiguousarray(set_id, dtype=cp.int64),
            cp.asarray(np.asarray(tree.center, dtype=np.float64)),
            tree.box,
            tree.pt_lo,
            tree.pt_hi,
            tree.child_lo,
            tree.child_hi,
            self.slot,
            float(self.theta),
            int(tree.src.shape[0]),
            self.order,
            self.rec,
            self.n_directions,
            _SCALE_MM,
            out,
            cp.cuda.get_current_stream().ptr,
        )
        return out


def _records(tree: SourceTree, n_dir: int, order: int) -> cp.ndarray:
    """An uninitialised record array for the tree's points and its slotted cells' equivalents."""
    n_equiv = _equiv_plan(tree, order).n_equiv
    width = qtree_record_floats(n_dir)
    return cp.empty((int(tree.src.shape[0]) + n_equiv * order**3) * width, dtype=cp.float32)


def _with_equivalents(
    tree: SourceTree, rec: cp.ndarray, n_dir: int, order: int, theta: float
) -> TreeField:
    """The field of records whose point part is filled, once its cells' equivalents are built."""
    plan = _equiv_plan(tree, order)
    n_src = int(tree.src.shape[0])
    stream = cp.cuda.get_current_stream().ptr
    for cells in plan.levels:
        qtree_equiv(
            cells,
            tree.box,
            tree.pt_lo,
            tree.pt_hi,
            tree.child_lo,
            tree.child_hi,
            plan.slot,
            n_src,
            plan.n_equiv,
            order,
            n_dir,
            rec,
            stream,
        )
    return TreeField(
        tree=tree, rec=rec, slot=plan.slot, n_directions=n_dir, order=order, theta=theta
    )


def tree_field(
    ctx: SolverContext, node_weights: cp.ndarray, order: int = ORDER, theta: float = THETA
) -> TreeField:
    """The tree-code field of nodal weights ``(D, n_nodes, 3)``."""
    tree = source_tree(ctx)
    w = cp.ascontiguousarray(cp.asarray(node_weights, dtype=cp.float64))
    d = int(w.shape[0])
    n_src = int(tree.src.shape[0])
    width = qtree_record_floats(d)
    rec = _records(tree, d, order)
    _point_records(
        tree.src,
        w,
        tree.order,
        np.int32(n_src),
        np.int32(d),
        np.int32(width),
        rec,
        size=n_src * width,
    )
    return _with_equivalents(tree, rec, d, order, theta)


def adjoint_tree_field(
    ctx: SolverContext,
    target,
    order: int = ORDER,
    theta: float = THETA,
    tolerance: float | None = None,
) -> TreeField:
    """The tree-code field of a resolved target's adjoint: the adjoint solves, every direction one
    column of a block, then each element's adjoint current once for every direction, its corners
    gathered straight into the tree's records."""
    from cunibs.adm.reciprocity import (
        ADJOINT_MAX_ITERS,
        ADJOINT_TOLERANCE,
        _adjoint_rhs,
        _sorted_roi,
    )
    from cunibs.fem.solve import _pad_block, _solve_grounded_block_mat

    solver = ctx.solver
    tree = source_tree(ctx)
    n_dir = int(target.directions.shape[0])
    roi, roi_order = _sorted_roi(target)
    reduced = _adjoint_rhs(ctx, target, roi, roi_order)[solver.idx]
    x, _ = _solve_grounded_block_mat(
        solver,
        _pad_block(reduced, n_dir),
        n_dir,
        tolerance=ADJOINT_TOLERANCE if tolerance is None else tolerance,
        max_iters=ADJOINT_MAX_ITERS,
    )
    del reduced
    lams = cp.zeros((n_dir, ctx.n_nodes), dtype=cp.float64)
    lams[:, solver.idx] = x[:, :n_dir].T
    del x
    n_tet = int(ctx.tet_nodes.shape[0])
    slot = cp.full(n_tet, -1, dtype=cp.int32)
    slot[target.elem_idx] = cp.arange(int(target.elem_idx.size), dtype=cp.int32)
    rec = _records(tree, n_dir, order)
    adjoint_records(
        lams,
        ctx.tet_nodes,
        ctx.g,
        ctx.neg_vc,
        slot,
        cp.ascontiguousarray(target.weights, dtype=cp.float64),
        cp.ascontiguousarray(target.directions, dtype=cp.float64),
        ctx.node2corner_ptr,
        ctx.node2corner_idx,
        tree.order,
        tree.src,
        rec,
        cp.cuda.get_current_stream().ptr,
    )
    del lams
    return _with_equivalents(tree, rec, n_dir, order, theta)


def node_weights(field: TreeField) -> cp.ndarray:
    """A field's nodal weights ``(D, n_nodes, 3)``, as its records hold them."""
    tree = field.tree
    d = field.n_directions
    n_src = int(tree.src.shape[0])
    width = qtree_record_floats(d)
    w = field.rec[: n_src * width].reshape(n_src, width)[:, 3 : 3 + 3 * d]
    out = cp.empty((d, n_src, 3), dtype=cp.float64)
    out[:, tree.order] = w.reshape(n_src, d, 3).transpose(1, 0, 2)
    return out
