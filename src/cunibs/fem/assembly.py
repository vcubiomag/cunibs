"""Assemble the P1 FEM system on the GPU."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np

from cunibs.mesh import LEAST_FLATNESS
from cunibs.solver import assemble_rows, incident_nodes
from cunibs.solver import tet_geometry as native_tet_geometry

if TYPE_CHECKING:
    from collections.abc import Callable

TISSUE_CONDUCTIVITY: dict[int, float] = {
    1: 0.126,  # white matter
    2: 0.275,  # gray matter
    3: 1.654,  # CSF
    4: 0.010,  # average bone
    5: 0.465,  # scalp
    6: 0.5,  # eye balls
    7: 0.008,  # compact bone
    8: 0.025,  # spongy bone
    9: 0.6,  # blood
    10: 0.16,  # muscle
}


def conductivity_per_tet(tet_tags: cp.ndarray) -> cp.ndarray:
    """The isotropic conductivity (S/m) of each tetrahedron's tissue, in fp32.

    A tag outside :data:`TISSUE_CONDUCTIVITY` never gets here: no :class:`~cunibs.HeadMesh` holds
    one.
    """
    table = np.zeros(max(TISSUE_CONDUCTIVITY) + 1, dtype=np.float32)
    table[list(TISSUE_CONDUCTIVITY)] = list(TISSUE_CONDUCTIVITY.values())
    return cp.asarray(table)[tet_tags]


def tet_geometry(
    nodes_mm: cp.ndarray, tet_nodes: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Per tetrahedron, the P1 basis functions' gradients G (M,4,3) in 1/m, the volume (M,) in m³
    and the barycentre (M,3) in mm.

    The gradients and volumes come from fp64 geometry, rounded once to fp32, which is all that
    anything built from them carries.

    A tetrahedron flatter than :data:`~cunibs.mesh.LEAST_FLATNESS` is taken to be that flat. The
    stiffness of an element grows with the inverse of its thickness, so a meshing fault whose four
    nodes lie in one plane to within a nanometre outweighs its neighbours a millionfold and says
    nothing but that the potential is continuous there. It says the same at the least flatness,
    and the solver converges.
    """
    n_tet = int(tet_nodes.shape[0])
    g = cp.empty((n_tet, 4, 3), dtype=cp.float32)
    vols = cp.empty(n_tet, dtype=cp.float32)
    barycenters_mm = cp.empty((n_tet, 3), dtype=cp.float64)
    native_tet_geometry(
        cp.ascontiguousarray(nodes_mm, dtype=cp.float64),
        as_int32_tets(tet_nodes),
        g,
        vols,
        barycenters_mm,
        LEAST_FLATNESS,
        cp.cuda.get_current_stream().ptr,
    )
    return g, vols, barycenters_mm


def as_int32_tets(tet_nodes: cp.ndarray) -> cp.ndarray:
    """Contiguous int32 connectivity, the layout the solver kernels index with."""
    return cp.ascontiguousarray(tet_nodes, dtype=cp.int32)


def assemble_stiffness(
    g: cp.ndarray,
    vols: cp.ndarray,
    cond: cp.ndarray,
    n_nodes: int,
    tet_nodes: cp.ndarray,
    node2corner: tuple[cp.ndarray, cp.ndarray] | None = None,
) -> csp.csr_matrix:
    """Assemble the symmetric P1 conductivity stiffness matrix.

    K_e[i,j] = vol_e · σ_e · (∇λ_i · ∇λ_j).

    ``node2corner`` is ``build_node2corner``'s result; pass it when the caller already holds one,
    otherwise it is built here.
    """
    tets = as_int32_tets(tet_nodes)
    ptr, idx = node2corner if node2corner is not None else build_node2corner(tets, n_nodes)
    a = stiffness_pattern(tets, n_nodes, ptr, idx)
    fill_stiffness(a, g, vols * cond, tets, ptr, idx)
    return a


def build_rows(
    launch: Callable[[cp.ndarray, cp.ndarray | None, int], None], n_rows: int
) -> tuple[cp.ndarray, cp.ndarray]:
    """The CSR of a kernel that writes its rows' lengths, then the rows: ``(ptr, idx)``."""
    stream = cp.cuda.get_current_stream().ptr
    ptr = cp.zeros(n_rows + 1, dtype=cp.int32)
    launch(ptr, None, stream)
    ptr = cp.cumsum(ptr, dtype=cp.int32)
    idx = cp.empty(int(ptr[-1]), dtype=cp.int32)
    launch(ptr, idx, stream)
    return ptr, idx


def incident_node_csr(
    tet_nodes: cp.ndarray, ptr: cp.ndarray, idx: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """The distinct nodes, increasing, of the tetrahedra in each segment of a corner CSR.

    ``ptr``/``idx`` is the node2corner map for the stiffness pattern, whose rows these are, or the
    recovery slots' corner CSR.
    """
    return build_rows(partial(incident_nodes, tet_nodes, ptr, idx), int(ptr.shape[0]) - 1)


def stiffness_pattern(
    tet_nodes: cp.ndarray, n_nodes: int, ptr: cp.ndarray, idx: cp.ndarray
) -> csp.csr_matrix:
    """CSR sparsity pattern of the stiffness matrix, with uninitialised values.

    The pattern depends only on connectivity, so a caller assembling several matrices over one
    mesh builds it once and refills ``.data`` per conductivity with ``fill_stiffness``.
    ``ptr``/``idx`` is the mesh's node2corner CSR.
    """
    indptr, indices = incident_node_csr(tet_nodes, ptr, idx)
    return csp.csr_matrix(
        (cp.empty(int(indices.shape[0]), dtype=cp.float32), indices, indptr),
        shape=(n_nodes, n_nodes),
    )


def fill_stiffness(
    a: csp.csr_matrix,
    g: cp.ndarray,
    vc: cp.ndarray,
    tet_nodes: cp.ndarray,
    ptr: cp.ndarray,
    idx: cp.ndarray,
    rhs_op: cp.ndarray | None = None,
) -> None:
    """Overwrite the values of ``a``, on ``stiffness_pattern``'s pattern, with the stiffness for
    ``vc``, each tetrahedron's volume times conductivity.

    ``rhs_op`` ``(nnz, 4)``, when given, receives the forward right-hand side as an operator on the
    nodal dA/dt over the same pattern. ``ptr``/``idx`` are the mesh's node2corner CSR, whose order
    is what every entry is summed in.
    """
    assemble_rows(
        g,
        vc,
        tet_nodes,
        ptr,
        idx,
        a.indptr,
        a.indices,
        a.data,
        rhs_op,
        cp.cuda.get_current_stream().ptr,
    )


def build_node2corner(tet_nodes: cp.ndarray, n_nodes: int) -> tuple[cp.ndarray, cp.ndarray]:
    """Build the node-to-corner CSR used by RHS assembly.

    A stable sort fixes the reduction order for each node and makes the result reproducible.
    ``idx`` stores corner IDs ``c = k*e + i``, where ``k`` is the element's corner count: four for
    the tetrahedra this is usually called on, three for the skin triangles the smoothed normals
    reduce over.
    """
    n_corner = int(tet_nodes.shape[0]) * int(tet_nodes.shape[1])
    if n_corner == 0:
        # A tet subset is empty whenever a UQ per-tissue component covers a tag the mesh does not
        # use.
        return cp.zeros(n_nodes + 1, dtype=cp.int32), cp.empty(0, dtype=cp.int32)
    keys = tet_nodes.ravel()
    # Corner c sits at keys[c], so the sorting permutation is the corner list itself.
    order = cp.argsort(keys, kind="stable")
    ptr = csr_offsets(keys[order], n_nodes)
    return ptr, order.astype(cp.int32)


def csr_offsets(sorted_keys: cp.ndarray, n: int) -> cp.ndarray:
    """CSR row offsets ``(n + 1,)`` int32 of sorted keys; a key of ``n`` or more is in no row.

    ``cp.bincount`` is unsafe for this: CuPy runs it through CUB's histogram, which keeps
    ``blocks * n`` counters (2 GB at 860k nodes on an A100) and offsets into them in 32 bits, so
    it writes out of bounds once that product passes 2^31.
    """
    offsets = cp.searchsorted(sorted_keys, cp.arange(n + 1, dtype=sorted_keys.dtype))
    return offsets.astype(cp.int32)
