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
whole mesh for ``"spr_global"`` and one tissue for ``"spr_tissue"``, which SimNIBS crops the mesh
to before it recovers.

The fit runs in the node-centred frame ``[1, b_e - x_n]``. That is an affine change of basis, so
the recovered value is unchanged in exact arithmetic, but it leaves the normal matrix far better
conditioned on head-mesh coordinates.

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

from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

import cupy as cp
import numpy as np

from cunibs._common import shared_on_host
from cunibs._memory import build_arena
from cunibs.fem.assembly import build_rows, incident_node_csr
from cunibs.solver import (
    hpr_grad,
    hpr_weights,
    patch_nodes,
    reconstruct,
    recover_elements,
    recover_nodes,
    spr_weights,
)

if TYPE_CHECKING:
    from collections.abc import Collection

    import numpy.typing as npt

    from cunibs.fem.context import SolverContext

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


def validate_recovery(recovery: str) -> Recovery:
    """Check a recovery mode."""
    if recovery not in RECOVERY_MODES:
        raise ValueError(
            f"Unknown recovery {recovery!r}; use one of {', '.join(map(repr, RECOVERY_MODES))}."
        )
    return recovery


def outer_boundary_nodes(ctx: SolverContext) -> cp.ndarray:
    """Mark the nodes on the outer boundary of the tetrahedral volume, ``(n_nodes,)`` bool.

    The faces opposite an interior node close into a sphere around it. Euler's formula gives such a
    surface of ``F`` triangles ``F / 2 + 2`` vertices, which are the node's neighbours. Around a
    boundary node the faces leave the sphere open, and every such surface has more.

    The scalp's triangles are no substitute: the volume's boundary also includes whatever the
    loader's volume-tag filtering exposed.
    """
    # A row of the stiffness pattern holds the node's neighbours and the node itself.
    neighbours = cp.diff(ctx.rhs_indptr) - 1
    return 2 * neighbours - cp.diff(ctx.node2corner_ptr) != 4


class TissueSlots(NamedTuple):
    """The (node, tissue) pairs of some tetrahedra, as a CSR of the corners at each."""

    ptr: cp.ndarray
    idx: cp.ndarray
    # (n_tet, 4): the pair at each corner.
    element_slots: cp.ndarray
    slot_node: cp.ndarray
    slot_tag: cp.ndarray


def tissue_slots(tet_nodes: cp.ndarray, tet_tags: cp.ndarray) -> TissueSlots:
    """Group corners by (node, tissue) instead of by node alone.

    The sort key is ``node * K + tag``, a refinement of the plain node order, so this is the
    CSR ``build_node2corner`` produces with each node's segment further split by tissue. The
    sort is stable for the same reason that one is: it fixes which corner contributes when, and
    so keeps the weights and every field built from them reproducible run to run.
    """
    stride = int(tet_tags.max()) + 1
    # A radix sort costs by the width of its keys, so they take the narrowest type that holds them.
    dtype = np.min_scalar_type((int(tet_nodes.max()) + 1) * stride)
    key = tet_nodes.reshape(-1).astype(dtype) * stride + cp.repeat(tet_tags.astype(dtype), 4)
    order = cp.argsort(key, kind="stable")
    key = key[order]
    first = cp.concatenate([cp.ones(1, dtype=bool), key[1:] != key[:-1]])
    starts = cp.flatnonzero(first)
    slot_of_corner = cp.empty(order.size, dtype=cp.int32)
    slot_of_corner[order] = cp.cumsum(first, dtype=cp.int32) - 1
    slot_key = key[starts]
    return TissueSlots(
        ptr=cp.append(starts, order.size).astype(cp.int32),
        idx=order.astype(cp.int32),
        element_slots=slot_of_corner.reshape(-1, 4),
        slot_node=(slot_key // stride).astype(cp.int32),
        slot_tag=(slot_key % stride).astype(cp.int32),
    )


def node_patches(slots: TissueSlots) -> tuple[cp.ndarray, cp.ndarray]:
    """The slots at whose nodes each slot's potential is fitted, in increasing order, as a CSR.

    They are the corners of the slot's own tetrahedra, grown by one ring where those are few. With
    its corners named by their slots, the mesh is cut along its tissue interfaces, so a ring stays
    in one tissue.
    """
    ring_ptr, ring_idx = incident_node_csr(slots.element_slots, slots.ptr, slots.idx)
    return build_rows(partial(patch_nodes, ring_ptr, ring_idx), int(ring_ptr.shape[0]) - 1)


@dataclass(frozen=True, eq=False)
class RecoveryOperator:
    """The patch weights of one recovery mode, over one mesh or some of its tissues.

    A slot is whatever a patch is fitted around: a node for ``"spr_global"``, a (node, tissue)
    pair for the other modes, at ``slot_node`` and ``slot_tag``. ``ptr``/``idx`` are the slots'
    patches as a CSR, and ``w`` weighs their entries. What an entry is differs by mode:

    * for the SPR modes a tetrahedron's corner, ``c = 4e + i``, whose weight is a scalar;
    * for ``"harmonic"`` a node, whose weight is a 3-vector, since the fit is differentiated.

    ``elements`` are the tetrahedra the field is recovered in, or ``None`` for the whole mesh, and
    ``element_slots`` the slots at their corners, whose mean is the field at the barycentre.

    ``status`` is how each slot was fitted. For the SPR modes 0 is the fit and 1 the
    volume-weighted average, which a slot on the boundary of its volume takes, and one whose patch
    cannot support a fit. For ``"harmonic"`` 0 is the harmonic cubic, 1 the harmonic quadratic, 2
    a linear fit and 3 none, which leaves ``-dA/dt`` there. A patch too small for the harmonic
    ones is typically all of a tissue fragment, and only one with every node in a plane determines
    nothing, so a 3 is worth investigating.
    """

    mode: Recovery
    tissues: frozenset[int] | None
    n_tet: int
    ptr: cp.ndarray
    idx: cp.ndarray
    w: cp.ndarray
    status: cp.ndarray
    slot_node: cp.ndarray
    slot_tag: cp.ndarray | None
    elements: cp.ndarray | None
    element_slots: cp.ndarray

    @property
    def n_slots(self) -> int:
        return int(self.slot_node.shape[0])

    @cached_property
    def host_slots(self) -> dict[str, npt.NDArray[np.int32]]:
        """What locates the slots, as the arrays that every result keeping a nodal field shares:
        each one's node and tissue, or the tetrahedra around it when it is a node."""
        maps = {"slot_node": self.slot_node}
        if self.slot_tag is None:
            maps["tet_nodes"] = self.element_slots
        else:
            maps["slot_tag"] = self.slot_tag
        return {name: shared_on_host(a) for name, a in maps.items()}


def _build_harmonic(ctx: SolverContext, tissues: frozenset[int] | None) -> RecoveryOperator:
    """Fit the potential over same-tissue node patches, in the harmonic-polynomial space."""
    with build_arena() as arena:
        tets, tags, elements = ctx.tet_nodes, ctx.tet_tags, None
        if tissues is not None:
            wanted = cp.asarray(sorted(tissues), dtype=tags.dtype)
            elements = cp.flatnonzero(cp.isin(tags, wanted)).astype(cp.int32)
            if elements.size == 0:
                raise ValueError(f"The mesh holds no element of the tissues {sorted(tissues)}.")
            tets, tags = tets[elements], tags[elements]
        slots = tissue_slots(tets, tags)
        ptr, patch_slots = node_patches(slots)
        with arena.resident():
            idx = slots.slot_node[patch_slots]
            w = cp.empty((int(idx.shape[0]), 3), dtype=cp.float32)
            status = cp.empty(slots.slot_node.shape, dtype=cp.int8)
        hpr_weights(
            ctx.nodes_mm, ptr, idx, slots.slot_node, w, status, cp.cuda.get_current_stream().ptr
        )
        return RecoveryOperator(
            mode="harmonic",
            tissues=tissues,
            n_tet=int(ctx.tet_nodes.shape[0]),
            ptr=arena.keep(ptr),
            idx=idx,
            w=w,
            status=status,
            slot_node=arena.keep(slots.slot_node),
            slot_tag=arena.keep(slots.slot_tag),
            elements=None if elements is None else arena.keep(elements),
            element_slots=arena.keep(slots.element_slots),
        )


def _build_spr(ctx: SolverContext, mode: Recovery) -> RecoveryOperator:
    """Fit the per-element field over each slot's incident tetrahedra, linearly."""
    with build_arena() as arena:
        if mode == "spr_tissue":
            ptr, idx, element_slots, slot_node, slot_tag = (
                arena.keep(a) for a in tissue_slots(ctx.tet_nodes, ctx.tet_tags)
            )
        else:
            # A slot is a node, so the corner CSR is the one the assembly carries already.
            ptr, idx, element_slots = ctx.node2corner_ptr, ctx.node2corner_idx, ctx.tet_nodes
            with arena.resident():
                slot_node = cp.arange(ctx.n_nodes, dtype=cp.int32)
            slot_tag = None
        # A slot is on the boundary of its volume where the mesh ends at its node, or where some of
        # the tetrahedra around that are not the slot's.
        around = cp.diff(ctx.node2corner_ptr)
        boundary = outer_boundary_nodes(ctx)[slot_node] | (cp.diff(ptr) != around[slot_node])
        with arena.resident():
            w = cp.empty(idx.shape, dtype=cp.float32)
            status = boundary.astype(cp.int8)
        spr_weights(
            ctx.tet_barycenters_mm,
            ctx.nodes_mm,
            ctx.vols,
            ptr,
            idx,
            slot_node,
            w,
            status,
            cp.cuda.get_current_stream().ptr,
        )
    return RecoveryOperator(
        mode=mode,
        tissues=None,
        n_tet=int(ctx.tet_nodes.shape[0]),
        ptr=ptr,
        idx=idx,
        w=w,
        status=status,
        slot_node=slot_node,
        slot_tag=slot_tag,
        elements=None,
        element_slots=element_slots,
    )


def ensure_recovery(
    ctx: SolverContext, mode: Recovery, tissues: Collection[int] | None = None
) -> RecoveryOperator:
    """``mode``'s operator for ``ctx``, built on first use and kept on it.

    ``tissues`` limits a harmonic operator to those tissues' tetrahedra, whose field is what the
    whole mesh's operator gives there. It takes memory and time in proportion, and each set of
    tissues has its own. An SPR operator always covers the mesh.

    Callers that hold a :class:`~cunibs.simulation.Subject` should go through it instead, so the
    build is serialised by its lock and lands outside any scratch allocator.
    """
    mode = validate_recovery(mode)
    if mode == "raw":
        raise ValueError("The raw mode has no recovery operator to build.")
    limit = None
    if mode == "harmonic" and tissues is not None:
        limit = frozenset(int(t) for t in tissues)
    operator = ctx.recovery.get((mode, limit))
    if operator is None:
        operator = _build_harmonic(ctx, limit) if mode == "harmonic" else _build_spr(ctx, mode)
        ctx.recovery[mode, limit] = operator
    return operator


def check_operator(ctx: SolverContext, recovery: RecoveryOperator | None) -> None:
    """Refuse what is not an operator, or not this mesh's: nothing on the device bounds the
    indices it holds.

    The finite-element layer takes a built operator rather than a mode name because building one
    costs a pass over the mesh and hundreds of megabytes of transient, so it must not happen inside
    a caller's scratch allocator or under a lock it does not hold.
    """
    if isinstance(recovery, str):
        raise TypeError(
            f"recovery takes a prebuilt RecoveryOperator here, not the mode name {recovery!r}. "
            f"Call cunibs.fem.ensure_recovery(ctx, {recovery!r}) and pass the result, or use "
            f"Subject.simulate(..., recovery={recovery!r}), which builds it for you."
        )
    n_tet = int(ctx.tet_nodes.shape[0])
    if recovery is not None and recovery.n_tet != n_tet:
        raise ValueError(
            f"recovery={recovery.mode!r} was built for a mesh with {recovery.n_tet} tetrahedra "
            f"but this context has {n_tet}. Build the operator from the same context you are "
            "solving on."
        )


class FieldBlock(NamedTuple):
    """The fields of a block of potentials, each a list with one fp32 array per column.

    ``E`` ``(n_tet, 3)`` and ``magnE`` ``(n_tet,)`` are per tetrahedron. ``E_slots``
    ``(n_slots, 3)`` is the field where the recovery fitted it, and empty for the raw field.
    """

    E_slots: list[cp.ndarray]
    E: list[cp.ndarray]
    magnE: list[cp.ndarray]


def evaluate_field(
    ctx: SolverContext,
    potential: cp.ndarray,
    dadt: cp.ndarray,
    recovery: RecoveryOperator | None = None,
    *,
    vectors: bool = True,
    magnE: list[cp.ndarray] | None = None,
) -> FieldBlock:
    """``E = -grad(v) - dA/dt`` of each column of ``potential``, as ``recovery`` reports it.

    ``potential`` is fp64 ``(n_nodes, k)``, ``k`` up to ``MAX_BLOCK``, and ``dadt`` the nodal dA/dt
    it was solved from: fp32 ``(n_nodes, k, 3)``, or ``(n_nodes, 1, 3)`` for one every column
    shares. ``recovery`` is an operator from :func:`ensure_recovery`, or ``None`` for the raw
    field. One limited to some tissues leaves the other tetrahedra of ``E`` and ``magnE``
    unwritten.

    ``vectors=False`` leaves out ``E``, the largest of the outputs. ``magnE`` gives the arrays the
    magnitudes are written to. The block shares every read of the mesh and the operator, and a
    column's field does not depend on the columns beside it.
    """
    check_operator(ctx, recovery)
    k = potential.shape[1]
    if potential.shape[0] != ctx.n_nodes:
        raise ValueError(
            f"potential must have one row for each of the mesh's {ctx.n_nodes} nodes, got "
            f"{potential.shape[0]}."
        )
    n_tet = int(ctx.tet_nodes.shape[0])
    stream = cp.cuda.get_current_stream().ptr

    def vectors_on(n: int) -> list[cp.ndarray]:
        return [cp.empty((n, 3), dtype=cp.float32) for _ in range(k)]

    if magnE is None:
        magnE = [cp.empty(n_tet, dtype=cp.float32) for _ in range(k)]
    E = vectors_on(n_tet) if vectors else []
    if recovery is None:
        reconstruct(potential, ctx.tet_nodes, ctx.g, dadt, E, magnE, stream)
        return FieldBlock([], E, magnE)

    op = recovery
    E_slots = vectors_on(op.n_slots)
    if op.mode == "harmonic":
        work = cp.empty(2 * potential.size, dtype=cp.float32)
        hpr_grad(potential, op.w, op.ptr, op.idx, op.slot_node, dadt, E_slots, work, stream)
    else:
        raw = vectors_on(n_tet)
        reconstruct(potential, ctx.tet_nodes, ctx.g, dadt, raw, [], stream)
        recover_nodes(raw, op.w, op.ptr, op.idx, E_slots, stream)
    recover_elements(E_slots, op.element_slots, op.elements, E, magnE, stream)
    return FieldBlock(E_slots, E, magnE)
