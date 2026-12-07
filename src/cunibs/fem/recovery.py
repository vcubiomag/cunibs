"""Patch-recovery post-processing for the per-tetrahedron E-field.

The raw FEM field is constant over each tetrahedron. Recovery fits a local patch around every
node and interpolates from it, which is what SimNIBS's surface- and volume-interpolation path
does before reporting a field.

For node ``n`` the SPR modes least-squares fit ``p(x) = [1, x, y, z]`` over the barycentres of
the incident tetrahedra and evaluate it at the node::

    A_n  = sum_{e in n} p(b_e) p(b_e)^T          (4x4 SPD)
    E*_n = p(x_n)^T A_n^-1 sum_{e in n} p(b_e) E_e

That is linear in ``E_e``, so it collapses to one *scalar* weight per (node, element)
incidence::

    w_c  = p(x_n)^T A_n^-1 p(b_e)     for corner c = 4e + i with tet_nodes[e, i] = n
    E*_n = sum_{c in n} w_c E_{c>>2}

The same weight serves all three components and none of it depends on the placement, so the
whole operator is one float per corner laid over a corner CSR, built once per mesh and reused.
Nodes on the boundary of the volume the patch is drawn from take a volume-weighted average
instead, which is also a scalar per corner, so one array covers both rules. That volume is the
whole mesh for ``"spr_global"`` and one tissue for ``"spr_tissue"``.

The fit runs in the node-centred, radius-scaled frame ``[1, (b_e - x_n) / h]``. That is an
affine change of basis, so the recovered value is unchanged in exact arithmetic, but it leaves
the normal matrix far better conditioned on head-mesh coordinates.

Harmonic recovery
-----------------

Two properties of this PDE make recovering ``v`` better than recovering ``E`` directly.

``dA/dt`` is analytic and perfectly smooth, so every discontinuity in ``E`` lives in
``grad(v)``; recovering the potential and adding the exact nodal ``dA/dt`` afterwards keeps the
smooth part exact. And inside a region of constant sigma, ``v`` is *harmonic*: the weak form
gives ``div(sigma grad v) = -div(sigma dA/dt)``, and a magnetic dipole's ``A`` is
divergence-free away from its source, so ``lap(v) = 0``. Restricting the fit to the harmonic
polynomials, 9 of the 10 quadratics, 16 of the 20 cubics, since those of degree exactly ``l``
span ``2l + 1`` dimensions, therefore encodes the solution rather than regularising it.

That constraint is also what makes the fit well posed where the plain one is not. At an
interface or outer-boundary node the same-tissue patch is a half-ball, which cannot determine
the curvature normal to the flat side; Laplace's equation ties that unknown to the in-plane
curvature the patch does resolve.

The assumption is specific to the magneto-quasistatic TMS formulation, where the source sits
outside the head. It would not carry to a problem with interior current sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

import cupy as cp

from cunibs._memory import build_arena
from cunibs.fem.assembly import build_node2corner, incident_node_csr
from cunibs.solver import (
    count_patch_csr,
    fill_patch_csr,
    hpr_grad,
    hpr_grad_work_size,
    hpr_weights,
    mark_outer_boundary,
    recover_elements,
    recover_nodes,
    spr_weights,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from cunibs.fem.solve import SolverContext

type Recovery = Literal["raw", "spr_global", "spr_tissue", "harmonic"]
"""How the reported E-field is derived from the FEM solution.

``"raw"``
    The per-tetrahedron field straight from the solve, constant over each element. Its peak is
    the largest element *average* rather than a value at a point, so it overstates the pointwise
    maximum and moves with mesh resolution.
``"spr_global"``
    Zienkiewicz-Zhu superconvergent patch recovery over patches spanning every incident
    tetrahedron regardless of tissue, smearing the genuine E discontinuity at a conductivity
    jump. Corresponds to SimNIBS's ``interpolate_scattered(..., continuous=True)``.
``"spr_tissue"``
    The same fit with each patch restricted to one tissue, so the discontinuity survives. ``E``
    is genuinely two-valued at a conductivity jump (the tangential component is continuous
    while the normal one jumps by the conductivity ratio), and a patch spanning the jump fits a
    discontinuous function with a linear polynomial. This is what SimNIBS's surface and volume
    overlays report, down to the boundary rule: a tissue-interface node lies on the cropped
    tissue's boundary, so each of its slots takes that tissue's own volume-weighted average
    rather than a fit, and what survives the jump is two one-sided averages.
``"harmonic"``
    Recovers the *potential* over a same-tissue node patch and differentiates it, in the
    16-dimensional space of harmonic cubics, dropping to the 9-dimensional harmonic quadratics on
    a patch too small to carry them. The default. See the module docstring.
"""

RECOVERY_MODES: tuple[Recovery, ...] = get_args(Recovery.__value__)

#: Modes whose slots are (node, tissue) pairs rather than plain nodes.
TISSUE_SLOT_MODES: tuple[Recovery, ...] = ("spr_tissue", "harmonic")


def validate_recovery(recovery: str) -> Recovery:
    """Check a recovery mode."""
    if recovery not in RECOVERY_MODES:
        raise ValueError(
            f"Unknown recovery {recovery!r}; use one of {', '.join(map(repr, RECOVERY_MODES))}."
        )
    return recovery


def outer_boundary_nodes(
    tet_nodes: cp.ndarray,
    n_nodes: int,
    node2corner: tuple[cp.ndarray, cp.ndarray] | None = None,
) -> cp.ndarray:
    """Mark nodes lying on the outer boundary of the tetrahedral volume.

    A boundary face is one that only a single tetrahedron owns, and every owner of a face holds
    each of its three nodes, so the owners are counted by walking one node's segment of the
    node-to-corner incidence CSR. ``node2corner`` is that CSR, ``build_node2corner``'s result;
    pass it when the caller already holds one, otherwise it is built here.

    ``mesh.skin_tris`` is not a substitute: it carries surface tag 1005 alone, while the
    volume's boundary also includes whatever the loader's volume-tag filtering exposed.
    """
    is_boundary = cp.zeros(n_nodes, dtype=cp.int32)
    if int(tet_nodes.shape[0]) == 0:
        return is_boundary

    ptr, idx = node2corner if node2corner is not None else build_node2corner(tet_nodes, n_nodes)
    mark_outer_boundary(tet_nodes, ptr, idx, is_boundary, cp.cuda.get_current_stream().ptr)
    return is_boundary


def tissue_boundary_nodes(
    tet_nodes: cp.ndarray,
    n_nodes: int,
    slot_node: cp.ndarray,
    node2corner: tuple[cp.ndarray, cp.ndarray] | None = None,
) -> cp.ndarray:
    """Mark nodes lying on the boundary of *their own tissue's* submesh.

    This is the set SimNIBS's tissue path sees: it crops the mesh to one tag and runs
    ``elm_data2node_data`` there, where ``get_outside_faces`` returns the cropped volume's
    boundary, so a tissue-interface node takes the volume-weighted average just as an
    outer-surface node does.

    One node mask serves every tag, and no per-tag face count is needed, because a node is on the
    tag-``T`` submesh's boundary exactly when it is on the whole volume's outer boundary or it
    touches more than one tag, whichever ``T`` is. Forwards: a face with a single tag-``T`` owner
    either has one owner in total, or a second owner carrying another tag. Backwards: were a mixed
    node's tag-``T`` faces all doubly owned, its tag-``T`` tetrahedra would close into a
    neighbourhood ball around it and leave a conforming mesh nowhere to put the other tag's.

    ``slot_node`` is :func:`tissue_slots`' sorted map from slot to node, so a node carrying more
    than one tag repeats.
    """
    is_boundary = outer_boundary_nodes(tet_nodes, n_nodes, node2corner=node2corner)
    if int(slot_node.shape[0]) < 2:
        return is_boundary

    repeated = slot_node[:-1][slot_node[1:] == slot_node[:-1]]
    is_boundary[repeated] = 1
    return is_boundary


class TissueSlots(NamedTuple):
    """A corner CSR grouped by (node, tissue), plus the maps back to node and tag."""

    ptr: cp.ndarray
    idx: cp.ndarray
    slot_of_corner: cp.ndarray
    slot_node: cp.ndarray
    slot_tag: cp.ndarray


def tissue_slots(tet_nodes: cp.ndarray, tet_tags: cp.ndarray) -> TissueSlots:
    """Group corners by (node, tissue) instead of by node alone.

    The sort key is ``node * K + tag``, a refinement of the plain node order, so this is the
    CSR ``build_node2corner`` produces with each node's segment further split by tissue. The
    sort is stable for the same reason that one is: it fixes which corner contributes when, and
    so keeps the weights and every field built from them reproducible run to run.
    """
    n_tet = int(tet_nodes.shape[0])
    if n_tet == 0:
        empty = cp.empty(0, dtype=cp.int32)
        return TissueSlots(cp.zeros(1, dtype=cp.int32), empty, empty, empty, empty)

    corner_node = tet_nodes.reshape(-1).astype(cp.int64)
    corner_tag = cp.repeat(tet_tags.astype(cp.int64), 4)
    stride = cp.int64(int(tet_tags.max()) + 1)
    key = corner_node * stride + corner_tag

    order = cp.argsort(key, kind="stable")
    sorted_key = key[order]
    starts = cp.flatnonzero(
        cp.concatenate([cp.ones(1, dtype=bool), sorted_key[1:] != sorted_key[:-1]])
    )
    n_slots = int(starts.shape[0])

    slot_of_sorted = cp.zeros(sorted_key.shape[0], dtype=cp.int32)
    slot_of_sorted[starts] = 1
    slot_of_sorted = cp.cumsum(slot_of_sorted, dtype=cp.int32) - 1

    ptr = cp.zeros(n_slots + 1, dtype=cp.int32)
    ptr[:-1] = starts.astype(cp.int32)
    ptr[-1] = cp.int32(sorted_key.shape[0])
    idx = order.astype(cp.int32)

    slot_of_corner = cp.empty(4 * n_tet, dtype=cp.int32)
    slot_of_corner[order] = slot_of_sorted
    return TissueSlots(
        ptr=ptr,
        idx=idx,
        slot_of_corner=slot_of_corner,
        slot_node=cp.ascontiguousarray((sorted_key[starts] // stride).astype(cp.int32)),
        slot_tag=cp.ascontiguousarray((sorted_key[starts] % stride).astype(cp.int32)),
    )


# Escalate to the 2-ring below this many patch nodes. A fit over a patch barely larger than its
# basis interpolates rather than averages, so a determined but too-flat patch passes the pivot test
# and still returns weights of order 1e10. 16 gives the quadratic rung's 9 terms that margin, and
# leaves the great majority of a head mesh's slots on the cubic rung, which wants 20 nodes for its
# 16 terms.
_MIN_PATCH_NODES = 16


def _neighbour_slots(
    r1_ptr: cp.ndarray,
    r1_idx: cp.ndarray,
    slot_key: cp.ndarray,
    slot_tag: cp.ndarray,
    stride: int,
) -> cp.ndarray:
    """For each first-ring entry, the slot of the same tissue centred on that node.

    Every such slot exists: a first-ring node was reached through a tetrahedron of the slot's own
    tissue, so it carries that tissue itself.
    """
    counts = cp.diff(r1_ptr)
    owner = cp.repeat(cp.arange(int(counts.shape[0]), dtype=cp.int32), counts)
    key = r1_idx.astype(cp.int64) * stride + slot_tag[owner].astype(cp.int64)
    return cp.searchsorted(slot_key, key).astype(cp.int32)


def node_patches(ctx: SolverContext, slots: TissueSlots) -> tuple[cp.ndarray, cp.ndarray]:
    """Build the per-slot node patch the potential is fitted over.

    Starts from the nodes of the slot's own tetrahedra and grows to the next ring wherever that
    holds fewer than ``_MIN_PATCH_NODES``. Growing means taking the union of the neighbours' own
    first rings, which reaches the same nodes as re-walking the same-tissue tetrahedra around the
    slot without touching the mesh a second time.

    Returns ``(pptr, pidx)``. The patch is emitted sorted by node within each slot, so the
    reduction order every weight and field is built on is fixed by construction.
    """
    n_slots = int(slots.slot_node.shape[0])
    if n_slots == 0:
        return cp.zeros(1, dtype=cp.int32), cp.empty(0, dtype=cp.int32)

    r1_ptr, r1_idx = incident_node_csr(ctx.tet_nodes, slots.ptr, slots.idx)
    stride = int(slots.slot_tag.max()) + 1
    slot_key = slots.slot_node.astype(cp.int64) * stride + slots.slot_tag.astype(cp.int64)
    neighbour = _neighbour_slots(r1_ptr, r1_idx, slot_key, slots.slot_tag, stride)

    stream = cp.cuda.get_current_stream().ptr
    pptr = cp.empty(n_slots + 1, dtype=cp.int32)
    nnz = count_patch_csr(r1_ptr, r1_idx, neighbour, _MIN_PATCH_NODES, pptr, stream)
    pidx = cp.empty(nnz, dtype=cp.int32)
    fill_patch_csr(r1_ptr, r1_idx, neighbour, _MIN_PATCH_NODES, pptr, pidx, stream)
    return pptr, pidx


@dataclass(frozen=True, eq=False)
class RecoveryOperator:
    """The precomputed patch weights for one mesh and one recovery mode.

    ``ptr``/``idx`` is a CSR over slots, where a slot is whatever a patch is fitted around: a
    node for ``"spr_global"``, a (node, tissue) pair for the tissue-restricted modes. What it
    indexes differs by mode, and so does the shape of ``w``:

    * SPR modes index *corners* (``c = 4e + i``, the map the RHS assembly already builds) and
      ``w`` is one scalar per corner.
    * ``"harmonic"`` indexes patch *nodes* and ``w`` is ``(nnz, 3)``, since it differentiates.

    ``slot_of_corner`` always says which slot each corner reads back from when the recovered
    field is sampled at the barycentres.

    ``n_fallback`` counts slots that did not take the mode's own fit: for the SPR modes the
    volume-weighted average, for ``"harmonic"`` the linear rung or nothing at all. A slot lands
    there either because it sits on its patch volume's boundary or because the patch could not
    support the fit. For the SPR modes the boundary term dominates and is a rule rather than a
    failure, so subtract ``is_boundary[slot_node].sum()`` to isolate the rejections;
    ``"harmonic"`` has no boundary rule, so every one of its fallbacks is a rejection.

    A harmonic rejection means the patch could not carry either harmonic rung even after growing,
    which on a head mesh is a tissue fragment too small to fit anything to rather than a bad patch
    around a good one; the patch is typically the whole same-tissue connected component, so the
    linear rung is the only thing available there.

    ``n_undetermined`` counts slots where no gradient was determined at all, leaving ``-dA/dt``
    there; that takes an all-coplanar patch, so anything but zero is worth investigating.

    ``status`` is the harmonic mode's per-slot rung and is ``None`` elsewhere: 0 harmonic cubic,
    1 harmonic quadratic, 2 linear, 3 undetermined, and -1 for a slot not fitted yet. It is the
    array the two counts above are reductions of, and what makes a rejected fit attributable to a
    place on the mesh rather than only countable.

    A harmonic operator fits its slots per tissue, on demand: ``fitted`` holds the tissues done so
    far and ``tags`` every tissue the mesh has. A slot's fit reads only its own patch, so fitting
    another tissue later leaves the earlier weights exactly as they were.
    """

    mode: Recovery
    ptr: cp.ndarray
    idx: cp.ndarray
    w: cp.ndarray
    slot_of_corner: cp.ndarray
    slot_node: cp.ndarray
    n_slots: int
    n_nodes: int
    slot_tag: cp.ndarray | None = None
    status: cp.ndarray | None = None
    spr_fallbacks: int = 0
    fitted: set[int] | None = None
    tags: frozenset[int] = frozenset()
    # The slots and elements of each tissue set an apply was restricted to, keyed by the set.
    active: dict[frozenset[int], tuple[cp.ndarray, cp.ndarray]] = field(
        default_factory=dict, repr=False
    )

    @property
    def n_fallback(self) -> int:
        if self.status is None:
            return self.spr_fallbacks
        return int((self.status >= 2).sum())

    @property
    def n_undetermined(self) -> int:
        return 0 if self.status is None else int((self.status == 3).sum())

    def restricted_to(self, tissues: Collection[int]) -> tuple[cp.ndarray, cp.ndarray]:
        """The slots and elements of ``tissues``, for an apply that needs only those."""
        key = frozenset(int(t) for t in tissues)
        cached = self.active.get(key)
        if cached is None:
            assert self.slot_tag is not None
            with build_arena() as arena:
                wanted = cp.asarray(sorted(key), dtype=self.slot_tag.dtype)
                slots = cp.flatnonzero(cp.isin(self.slot_tag, wanted)).astype(cp.int32)
                element_tag = self.slot_tag[self.slot_of_corner[::4]]
                elements = cp.flatnonzero(cp.isin(element_tag, wanted)).astype(cp.int32)
                cached = (arena.keep(slots), arena.keep(elements))
            self.active[key] = cached
        return cached

    @property
    def on_potential(self) -> bool:
        """Whether the operator consumes the nodal potential rather than the per-element field."""
        return self.mode == "harmonic"


def _build_harmonic_operator(
    ctx: SolverContext, tissues: Collection[int] | None
) -> RecoveryOperator:
    """Fit the potential over same-tissue node patches, in the harmonic-polynomial space.

    Only the slots of ``tissues`` are fitted, or every slot when it is ``None``.
    """
    with build_arena() as arena:
        slots = tissue_slots(ctx.tet_nodes, ctx.tet_tags)
        pptr, pidx = node_patches(ctx, slots)
        n_slots = int(slots.slot_node.shape[0])
        with arena.resident():
            w = cp.empty((int(pidx.shape[0]), 3), dtype=cp.float32)
            status = cp.full(n_slots, -1, dtype=cp.int32)
        op = RecoveryOperator(
            mode="harmonic",
            ptr=arena.keep(pptr),
            idx=arena.keep(pidx),
            w=w,
            slot_of_corner=arena.keep(slots.slot_of_corner),
            slot_node=arena.keep(slots.slot_node),
            slot_tag=arena.keep(slots.slot_tag),
            n_slots=n_slots,
            n_nodes=int(ctx.n_nodes),
            status=status,
            fitted=set(),
            tags=frozenset(int(t) for t in cp.asnumpy(cp.unique(slots.slot_tag))),
        )
    fit_harmonic(ctx, op, op.tags if tissues is None else tissues)
    return op


def fit_harmonic(ctx: SolverContext, op: RecoveryOperator, tissues: Collection[int]) -> None:
    """Fit the slots of whichever of ``tissues`` ``op`` has not fitted yet."""
    assert op.fitted is not None and op.slot_tag is not None and op.status is not None
    missing = sorted(({int(t) for t in tissues} & op.tags) - op.fitted)
    if not missing:
        return
    # The fit writes into op's own arrays, so nothing allocated here outlives it.
    with build_arena():
        wanted = cp.asarray(missing, dtype=op.slot_tag.dtype)
        active = cp.flatnonzero(cp.isin(op.slot_tag, wanted)).astype(cp.int32)
        # In metres, not millimetres. These weights differentiate, so unlike the SPR ones they
        # carry a length unit: v is in volts and E has to come out in V/m. The scaling cancels in
        # any check whose reference gradient is also per millimetre, so it stays invisible until
        # dA/dt is added.
        nodes_m = cp.ascontiguousarray(ctx.nodes_mm * 1e-3)
        hpr_weights(
            nodes_m,
            op.ptr,
            op.idx,
            op.slot_node,
            op.w,
            op.status,
            cp.cuda.get_current_stream().ptr,
            active,
        )
    op.fitted.update(missing)


def _build_spr_operator(ctx: SolverContext, mode: Recovery) -> RecoveryOperator:
    """Fit the per-element field over each slot's incident tetrahedra, linearly."""
    n_nodes = int(ctx.n_nodes)
    with build_arena() as arena:
        if mode in TISSUE_SLOT_MODES:
            slots = tissue_slots(ctx.tet_nodes, ctx.tet_tags)
            ptr, idx, slot_of_corner, slot_node, slot_tag = (arena.keep(a) for a in slots)
            slot_arg = slot_node
            del slots
        else:
            # A slot is a node, so the corner CSR is the one the RHS assembly already carries and
            # a corner reads back from its own node, a view of the connectivity.
            ptr, idx = ctx.node2corner_ptr, ctx.node2corner_idx
            slot_of_corner = ctx.tet_nodes.reshape(-1)
            with arena.resident():
                slot_node = cp.arange(n_nodes, dtype=cp.int32)
            slot_tag = None
            slot_arg = None

        node2corner = (ctx.node2corner_ptr, ctx.node2corner_idx)
        is_boundary = (
            tissue_boundary_nodes(ctx.tet_nodes, n_nodes, slot_node, node2corner=node2corner)
            if mode in TISSUE_SLOT_MODES
            else outer_boundary_nodes(ctx.tet_nodes, n_nodes, node2corner=node2corner)
        )
        with arena.resident():
            w = cp.empty(int(idx.shape[0]), dtype=cp.float32)
        counter = cp.zeros(1, dtype=cp.int32)
        spr_weights(
            ctx.nodes_mm,
            ctx.tet_nodes,
            ctx.vols,
            ptr,
            idx,
            slot_arg,
            is_boundary,
            w,
            counter,
            cp.cuda.get_current_stream().ptr,
        )
        n_fallback = int(counter[0])
    return RecoveryOperator(
        mode=mode,
        ptr=ptr,
        idx=idx,
        w=w,
        slot_of_corner=slot_of_corner,
        slot_node=slot_node,
        slot_tag=slot_tag,
        n_slots=int(slot_node.shape[0]),
        n_nodes=n_nodes,
        spr_fallbacks=n_fallback,
    )


def build_recovery_operator(
    ctx: SolverContext, mode: Recovery, tissues: Collection[int] | None = None
) -> RecoveryOperator:
    """Build the patch weights for ``mode``. Costs one pass over the mesh, once per subject.

    ``tissues`` limits a harmonic operator's fit to those tissues' slots; the SPR modes always
    fit every slot.
    """
    mode = validate_recovery(mode)
    if mode == "raw":
        raise ValueError("The raw mode has no recovery operator to build.")
    if mode == "harmonic":
        return _build_harmonic_operator(ctx, tissues)
    return _build_spr_operator(ctx, mode)


def ensure_recovery(
    ctx: SolverContext, mode: Recovery, tissues: Collection[int] | None = None
) -> RecoveryOperator:
    """Return ``mode``'s operator for ``ctx``, building and caching it on first use.

    The operator returned is fitted at least for ``tissues``, or for every tissue when it is
    ``None``, and holds the slot and element lists an apply restricted to ``tissues`` reads, so
    building those never lands in a later call's allocator.

    Callers that hold a :class:`~cunibs.simulation.Subject` should go through it instead, so the
    build is serialised by its lock and lands outside any scratch allocator.
    """
    cached = ctx.recovery.get(mode)
    if cached is None:
        cached = build_recovery_operator(ctx, mode, tissues)
        ctx.recovery[mode] = cached
    elif cached.fitted is not None:
        fit_harmonic(ctx, cached, cached.tags if tissues is None else tissues)
    if tissues is not None and cached.fitted is not None:
        cached.restricted_to(frozenset(int(t) for t in tissues) & cached.tags)
    return cached


class RecoveredField(NamedTuple):
    """One recovered field per placement, on slots and sampled back at the barycentres.

    The names match what these arrays become downstream (``PlacementResult["E_slots"]`` and
    :attr:`~cunibs.FieldResult.E_slots`, and likewise for ``E`` and ``magnE``), so nothing has
    to be renamed as a field flows out of the solver. ``E`` is empty when the caller reads only
    the magnitude.
    """

    E_slots: list[cp.ndarray]
    E: list[cp.ndarray]
    magnE: list[cp.ndarray]

    @classmethod
    def allocate(
        cls,
        op: RecoveryOperator,
        n_tet: int,
        k: int = 1,
        *,
        zeroed: bool = False,
        vectors: bool = True,
        magnE: list[cp.ndarray] | None = None,
    ) -> RecoveredField:
        """Buffers for ``k`` placements against ``op``.

        A recovery limited to some tissues leaves the other elements unwritten; ``zeroed`` makes
        those read as zero for a caller that reduces over every element. ``vectors=False`` leaves
        out the per-element field, which is the largest of the three, for a caller that reads only
        ``magnE``. ``magnE`` gives the ``k`` magnitude buffers for a caller that owns them.
        """
        new = cp.zeros if zeroed else cp.empty
        return cls(
            E_slots=[cp.empty((op.n_slots, 3), dtype=cp.float32) for _ in range(k)],
            E=[new((n_tet, 3), dtype=cp.float32) for _ in range(k)] if vectors else [],
            magnE=[new(n_tet, dtype=cp.float32) for _ in range(k)] if magnE is None else magnE,
        )


def apply_recovery_into(
    op: RecoveryOperator,
    out: RecoveredField,
    *,
    elements: Sequence[cp.ndarray] | None = None,
    potential: cp.ndarray | None = None,
    dadt_nodes: cp.ndarray | None = None,
    tissues: Collection[int] | None = None,
) -> None:
    """Recover a block of placements into caller-allocated buffers.

    The operator decides which inputs it reads, so a caller never branches on the mode. An
    element-consuming operator needs ``elements``, the per-tetrahedron field; a
    potential-consuming one needs ``potential``, the row-major ``(n_nodes, stride)`` float64
    block the solve already produces, together with ``dadt_nodes``, the exact nodal dA/dt the
    placements were built from: float32, interleaved ``(n_nodes, k, 3)``, or ``(n_nodes, 3)``
    for one field every placement shares. Passing all three is fine.

    Both kernels read the shared operator once for the whole block, and each column's reduction
    order is the one the width-1 path would use, so a placement's recovered field does not
    depend on who it was batched with.

    The buffer-taking form exists for the UQ loop, which reuses one set of arrays across every
    draw rather than allocating per sample.

    ``tissues`` limits a harmonic operator to those tissues' slots and elements; every other entry
    of the outputs is left unwritten, so pass it only when nothing reads them.
    """
    stream = cp.cuda.get_current_stream().ptr
    slots = elements_out = None
    if op.fitted is not None:
        wanted = op.tags if tissues is None else frozenset(int(t) for t in tissues) & op.tags
        if not wanted <= op.fitted:
            raise ValueError(
                f"recovery={op.mode!r} is fitted for tissues {sorted(op.fitted)}, not "
                f"{sorted(wanted)}. Get the operator from ensure_recovery(ctx, mode, tissues)."
            )
        if tissues is not None:
            slots, elements_out = op.restricted_to(wanted)
    if op.on_potential:
        if potential is None or dadt_nodes is None:
            missing = "potential" if potential is None else "dadt_nodes"
            raise ValueError(
                f"recovery={op.mode!r} reads the nodal potential, so apply_recovery needs "
                f"{missing}=. Pass the solve's v block and the nodal dA/dt it was built from."
            )
        dadt = dadt_nodes.reshape(dadt_nodes.shape[0], -1, 3)
        # The patches index nodes, and nothing on the device bounds them.
        if potential.shape[0] != op.n_nodes or dadt.shape[0] != op.n_nodes:
            raise ValueError(
                f"potential and dadt_nodes must have one row for each of the mesh's "
                f"{op.n_nodes} nodes, got {potential.shape[0]} and {dadt.shape[0]}."
            )
        if dadt.shape[1] != 1:
            _check_width(int(dadt.shape[1]), out, op.mode)
        k = len(out.E_slots)
        work = cp.empty(hpr_grad_work_size(op.n_nodes, k), dtype=cp.float32)
        hpr_grad(
            potential,
            op.w,
            op.ptr,
            op.idx,
            op.slot_node,
            dadt,
            out.E_slots,
            work,
            stream,
            slots,
        )
    else:
        if elements is None:
            raise ValueError(
                f"recovery={op.mode!r} reads the per-element field, so apply_recovery needs "
                "elements=."
            )
        _check_width(len(elements), out, op.mode)
        n_tet = int(op.slot_of_corner.shape[0]) // 4
        if any(e.shape[0] != n_tet for e in elements):
            raise ValueError(
                f"Each of elements must have one row for each of the mesh's {n_tet} "
                f"tetrahedra, got {[int(e.shape[0]) for e in elements]}."
            )
        recover_nodes(list(elements), op.w, op.ptr, op.idx, out.E_slots, stream)
    recover_elements(out.E_slots, op.slot_of_corner, out.E, out.magnE, stream, elements_out)


def _check_width(k: int, out: RecoveredField, mode: Recovery) -> None:
    if k != len(out.E_slots):
        raise ValueError(
            f"recovery={mode!r} was given {k} placements but buffers for {len(out.E_slots)}. "
            "Allocate with RecoveredField.allocate(op, n_tet, k)."
        )


def apply_recovery(
    op: RecoveryOperator,
    n_tet: int,
    *,
    elements: Sequence[cp.ndarray] | None = None,
    potential: cp.ndarray | None = None,
    dadt_nodes: cp.ndarray | None = None,
) -> RecoveredField:
    """Recover a block of placements, allocating the outputs.

    The allocating form of :func:`apply_recovery_into`; see it for which inputs an operator
    reads. A potential-consuming operator recovers one placement per column of ``potential``, and
    a one-dimensional ``potential``, as :func:`~cunibs.fem.solve_grounded` returns, is one.
    """
    if op.on_potential:
        if potential is not None:
            potential = potential.reshape(potential.shape[0], -1)
        k = 0 if potential is None else int(potential.shape[1])
    else:
        k = len(elements or ())
    out = RecoveredField.allocate(op, n_tet, k)
    apply_recovery_into(op, out, elements=elements, potential=potential, dadt_nodes=dadt_nodes)
    return out
