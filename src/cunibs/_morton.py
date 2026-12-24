"""Orderings along a Morton (Z-order) curve, which put rows that are near in space near in memory."""

from __future__ import annotations

import cupy as cp
import numpy as np

# Morton keys quantise to a 2^21 grid per axis, which is the most that fits three ways into a
# 64-bit key and is far finer than any mesh's node spacing. _spread3's masks are written for that
# width rather than derived from it, so changing this constant alone would be silently wrong.
_MORTON_BITS = 21


def _spread3(v: cp.ndarray) -> cp.ndarray:
    """Insert two zero bits between each of the low 21 bits of ``v``."""
    v = v & cp.uint64(0x1FFFFF)
    v = (v | (v << cp.uint64(32))) & cp.uint64(0x1F00000000FFFF)
    v = (v | (v << cp.uint64(16))) & cp.uint64(0x1F0000FF0000FF)
    v = (v | (v << cp.uint64(8))) & cp.uint64(0x100F00F00F00F00F)
    v = (v | (v << cp.uint64(4))) & cp.uint64(0x10C30C30C30C30C3)
    return (v | (v << cp.uint64(2))) & cp.uint64(0x1249249249249249)


def morton_key[A: (cp.ndarray, np.ndarray)](q: A) -> A:
    """The Morton keys (uint64) of lattice coordinates ``(n, 3)`` below 2^21, on the host or the
    device. Axis 0 takes the lowest bit of each triple."""
    q = q.astype(np.uint64)
    return (
        _spread3(q[:, 0])
        | (_spread3(q[:, 1]) << np.uint64(1))
        | (_spread3(q[:, 2]) << np.uint64(2))
    )


def bounding_box(points: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """The lowest and the highest corner of points ``(n, 3)``."""
    # CuPy reduces a whole contiguous array across the device, but gives each output of a
    # reduction over the rows a single thread block.
    axes = cp.ascontiguousarray(points.T)
    return cp.stack([a.min() for a in axes]), cp.stack([a.max() for a in axes])


def morton_order(points_mm: cp.ndarray) -> cp.ndarray:
    """Order rows along a 3-D Morton (Z-order) curve over the points' bounding box."""
    lo, hi = bounding_box(points_mm)
    span = cp.maximum(hi - lo, 1e-12)
    q = ((points_mm - lo) / span * float((1 << _MORTON_BITS) - 1)).astype(cp.uint64)
    return cp.argsort(morton_key(q), kind="stable").astype(cp.int32)


def invert_permutation(perm: cp.ndarray) -> cp.ndarray:
    """The index that undoes ``perm``."""
    inverse = cp.empty_like(perm)
    inverse[perm] = cp.arange(int(perm.shape[0]), dtype=perm.dtype)
    return inverse


def spatial_order(
    nodes_mm: cp.ndarray, tet_nodes: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Node and tetrahedron permutations that lay a mesh out along a Morton curve.

    Returns the node permutation, its inverse (old node id to new), and the tetrahedron
    permutation.

    Nodes are ordered by position and tetrahedra by their lowest renumbered node. Gmsh order
    bears no relation to position: on a head mesh the four node indices of a tetrahedron span
    ~380k, which is what every element-centric gather pays, and ~9k once ordered.

    A mesh already in this order sorts to the identity, so reordering is idempotent.
    """
    node_perm = morton_order(nodes_mm)
    inverse = invert_permutation(node_perm)
    tet_perm = cp.argsort(inverse[tet_nodes].min(axis=1), kind="stable").astype(cp.int32)
    return node_perm, inverse, tet_perm
