"""An octree over a head's nodes, and a coil's dipoles in clusters, for sums between the two.

The reciprocity field at a point is a sum over every node of the head. The nodes are sorted into an
octree once per subject, and a group of nearby points takes a far cell of it through a fixed number
of equivalent sources instead of the cell's own nodes. A coil's dipoles are cut into such groups
once, in the coil's frame, so a dipole's value depends on its placement alone.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from cunibs._common import weak_cache
from cunibs._morton import bounding_box, morton_key
from cunibs.solver import CLUSTER_SIZE, TREE_DEPTH, TREE_EQUIVALENTS

if TYPE_CHECKING:
    import numpy.typing as npt

    from cunibs.coil import Coil
    from cunibs.fem.context import SolverContext

# A cell with more nodes than this is split.
LEAF_SIZE = 48


@dataclass(frozen=True, eq=False)
class SourceTree:
    """An octree over a subject's nodes, in mm about ``center_mm``.

    A cell is summed through consecutive records of the tree's: the first ones are the nodes
    themselves in tree order, and after them come the equivalents of every internal cell with more
    nodes than :data:`TREE_EQUIVALENTS`.
    """

    center_mm: npt.NDArray[np.float64]
    order: cp.ndarray  # (n,) int32, the node each source is
    src: cp.ndarray  # (n, 3) float32
    box: cp.ndarray  # (C, 4) float32: centre and half-width
    link: cp.ndarray  # (C, 4) int32: first record, records, first child, children
    levels: list[cp.ndarray]  # the cells with equivalents, the deepest level's first
    n_records: int


def build_source_tree(nodes_mm: cp.ndarray) -> SourceTree:
    """The octree of ``nodes_mm``, its cells numbered level by level from the root."""
    nodes = cp.asarray(nodes_mm, dtype=cp.float64)
    n = int(nodes.shape[0])
    lo, hi = map(cp.asnumpy, bounding_box(nodes))
    center = 0.5 * (lo + hi)
    # Slightly wider than the nodes, so that none lies on the far faces.
    side = float((hi - lo).max()) * (1.0 + 1e-6) + 1e-6
    src = nodes - cp.asarray(center)
    # Each node's cell on the deepest level. The first level bits of it are its cell on any other.
    cell = ((src / side + 0.5) * (1 << TREE_DEPTH)).astype(cp.int64)
    key = morton_key(cell)
    order = cp.argsort(key, kind="stable")
    key, cell, src = key[order], cell[order], src[order]

    boxes, links, offsets = [], [], [0]
    starts, ends = cp.zeros(1, dtype=cp.int64), cp.full(1, n, dtype=cp.int64)
    for level in range(TREE_DEPTH + 1):
        size = side / (1 << level)
        box = cp.full((int(starts.size), 4), 0.5 * size)
        box[:, :3] = ((cell[starts] >> (TREE_DEPTH - level)) + 0.5) * size - 0.5 * side
        boxes.append(box)
        offsets.append(offsets[-1] + int(starts.size))
        split = (ends - starts > LEAF_SIZE) & (level < TREE_DEPTH)
        child_starts = child_ends = cp.zeros(0, dtype=cp.int64)
        if bool(split.any()):
            prefix = key >> cp.uint64(3 * (TREE_DEPTH - level - 1))
            cuts = cp.flatnonzero(prefix[1:] != prefix[:-1]) + 1
            first = cp.concatenate([cp.zeros(1, dtype=cp.int64), cuts])
            last = cp.concatenate([cuts, cp.full(1, n, dtype=cp.int64)])
            parent = cp.searchsorted(starts, first, side="right") - 1
            kept = (parent >= 0) & split[parent] & (first < ends[parent])
            child_starts, child_ends = first[kept], last[kept]
        lo_child, hi_child = (cp.searchsorted(child_starts, x) for x in (starts, ends))
        links.append(
            cp.stack([starts, ends - starts, offsets[-1] + lo_child, hi_child - lo_child], 1)
        )
        if child_starts.size == 0:
            break
        starts, ends = child_starts, child_ends

    link = cp.concatenate(links)
    big = cp.flatnonzero((link[:, 3] > 0) & (link[:, 1] > TREE_EQUIVALENTS)).astype(cp.int32)
    link[big, 0] = n + TREE_EQUIVALENTS * cp.arange(big.size)
    link[big, 1] = TREE_EQUIVALENTS
    cuts = cp.asnumpy(cp.searchsorted(big, cp.asarray(offsets)))
    levels = [big[a:b] for a, b in itertools.pairwise(cuts) if b > a]
    return SourceTree(
        center_mm=center,
        order=order.astype(cp.int32),
        src=cp.ascontiguousarray(src, dtype=cp.float32),
        box=cp.concatenate(boxes).astype(cp.float32),
        link=cp.ascontiguousarray(link, dtype=cp.int32),
        levels=levels[::-1],
        n_records=n + TREE_EQUIVALENTS * int(big.size),
    )


@weak_cache
def source_tree(ctx: SolverContext) -> SourceTree:
    """The subject's node octree, built once per context."""
    return build_source_tree(ctx.nodes_mm)


@dataclass(frozen=True, eq=False)
class DipoleClusters:
    """Dipoles in the coil's frame (mm and A m^2, fp32), cluster after cluster, cluster ``c``
    being ``[ptr[c], ptr[c + 1])`` inside ``spheres[c]`` (centre, radius)."""

    pos: cp.ndarray
    mom: cp.ndarray
    ptr: cp.ndarray
    spheres: cp.ndarray


@weak_cache
def dipole_clusters(coil: Coil) -> DipoleClusters:
    """A coil's dipoles in clusters of at most :data:`CLUSTER_SIZE`: a set is cut across the middle
    of its longest side until it fits, so that each is about as compact as the winding allows."""
    pos = np.asarray(coil.positions_m, dtype=np.float64) * 1e3

    def cut(members: np.ndarray) -> list[np.ndarray]:
        p = pos[members]
        lo, hi = p.min(0), p.max(0)
        axis = int(np.argmax(hi - lo))
        if len(members) <= CLUSTER_SIZE:
            return [members]
        low = p[:, axis] < 0.5 * (lo[axis] + hi[axis])
        # Dipoles that share one point have no middle to cut at.
        if not low.any():
            low = np.arange(len(members)) < CLUSTER_SIZE
        return cut(members[low]) + cut(members[~low])

    clusters = cut(np.arange(len(pos)))
    spheres = np.empty((len(clusters), 4))
    for sphere, members in zip(spheres, clusters, strict=True):
        p = pos[members]
        sphere[:3] = 0.5 * (p.min(0) + p.max(0))
        sphere[3] = np.linalg.norm(p - sphere[:3], axis=1).max()
    order = np.concatenate(clusters)
    return DipoleClusters(
        pos=cp.asarray(pos[order], dtype=cp.float32),
        mom=cp.asarray(np.asarray(coil.moments)[order], dtype=cp.float32),
        ptr=cp.asarray(np.cumsum([0, *map(len, clusters)]), dtype=cp.int32),
        spheres=cp.asarray(spheres, dtype=cp.float32),
    )
