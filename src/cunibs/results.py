"""What a run returns: what it solved, the field's metrics, and the arrays it was asked to keep."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from cunibs import _files, metrics
from cunibs._common import DEFAULT_REGION
from cunibs.placement.pose import CoilPose, Placement, pose_from_tree, pose_tree

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Self

    import numpy.typing as npt

    from cunibs.fem import Recovery

_FORMAT_VERSION = 2


class Kept:
    """An array of ``result.arrays`` read as an attribute, which a result has only if its run kept
    the array."""

    def __init__(self, condition: str) -> None:
        self._condition = condition

    def __set_name__(self, owner: type[Result], name: str) -> None:
        self._name = name

    def __get__(self, result: Result, owner: type[Result]) -> npt.NDArray[Any]:
        if self._name not in result.arrays:
            raise AttributeError(
                f"This result holds no {self._name}: a run keeps it with {self._condition}."
            )
        return result.arrays[self._name]


@dataclass(eq=False, kw_only=True)
class Result:
    """What every result carries.

    ``placement`` is what the run was asked to solve, and ``pose`` the coil pose it solved, with
    its clearance and tilt when it was placed at a site. ``didt`` is in A/s, and ``recovery``
    names the post-processing every field and metric here describes.

    ``summaries`` holds the metrics of each region summarised so far: gray matter from the start,
    on a mesh that has any.

    ``arrays`` holds the NumPy arrays the run kept, by name, each of which is an attribute too.
    Those that locate a field's elements are shared by the results of one subject and read-only.

    ``provenance`` records what produced the result, so that a saved file can be tied back to its
    inputs: cuNIBS and dependency versions, the GPU, and the identity of the mesh and coil.

    Two results compare equal only if they are the same object; compare their arrays instead.
    """

    _KIND: ClassVar[str]
    # The attribute holding the |E| map that the metrics describe.
    _MAP: ClassVar[str]

    placement: Placement | CoilPose
    pose: CoilPose
    coil_name: str
    didt: float
    recovery: Recovery
    summaries: dict[metrics.Region, metrics.FieldMetrics]
    arrays: dict[str, npt.NDArray[Any]]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def transform(self) -> npt.NDArray[np.float64]:
        """The pose's matrix, with translation in millimetres."""
        return self.pose.matrix

    def _metrics_over(self, region: metrics.Region) -> metrics.FieldMetrics:
        if region not in self.summaries:
            if region == DEFAULT_REGION:
                raise ValueError("The mesh of this result holds no gray matter.")
            self.summaries[region] = metrics.compute_metrics(
                getattr(self, self._MAP),
                self.arrays["vols"],
                self.arrays["barycenters_mm"],
                self.arrays["tet_tags"],
                region=region,
            )
        return self.summaries[region]

    def save(self, path: str | Path) -> None:
        """Write the result to a self-contained HDF5 file that :meth:`load` reads."""
        with _files.create(path, self._KIND, _FORMAT_VERSION) as h5f:
            _files.write_tree(h5f, self._encode())

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a result :meth:`save` wrote."""
        with _files.read(path, cls._KIND, _FORMAT_VERSION) as h5f:
            tree = cls._decode(_files.read_tree(h5f))
            return cls(**{f.name: tree[f.name] for f in fields(cls)})

    def _encode(self) -> dict[str, Any]:
        """The fields as the nested mappings, arrays and scalars a file holds."""
        site = None if isinstance(self.placement, CoilPose) else vars(self.placement)
        tree = {f.name: getattr(self, f.name) for f in fields(self)}
        return tree | {"placement": site, "pose": pose_tree(self.pose)}

    @classmethod
    def _decode(cls, tree: dict[str, Any]) -> dict[str, Any]:
        """The fields from the mapping :meth:`_encode` made."""
        pose = pose_from_tree(tree["pose"])
        site = tree.get("placement")
        return tree | {"placement": pose if site is None else Placement(**site), "pose": pose}


@dataclass(eq=False, kw_only=True)
class FieldResult(Result):
    """One placement's field: its metrics, and whichever arrays the run was asked to keep.

    ``magnE`` ``(n_tet,)`` and ``E`` ``(n_tet, 3)`` are in V/m and ``v`` ``(n_nodes,)`` in V.
    ``vols`` in m³, ``tet_tags`` and ``barycenters_mm`` accompany ``magnE``, since the metrics of
    another region need them.

    ``roi_means`` is the volume-weighted mean ``|E|`` over each ROI the run named in
    ``record_rois``.

    ``iterations`` and ``relative_residual`` are this placement's own linear solve, not those of
    the block it was solved in.

    ``E_slots`` ``(n_slots, 3)`` is the recovered field before it is read back onto the elements. A
    slot is whatever the recovery fitted a patch around: a node for ``"spr_global"``, a (node,
    tissue) pair for the other modes, whose field is two-valued at a tissue boundary.
    ``slot_node`` gives each slot's node and ``slot_tag`` its tissue. Prefer :meth:`nodal_field`,
    which resolves all of that.
    """

    _KIND = _files.FIELD_RESULT
    _MAP = "magnE"

    iterations: int
    relative_residual: float
    n_nodes: int
    roi_means: dict[str, float] = field(default_factory=dict)

    magnE = Kept("magnitude=True")
    E = Kept("vectors=True")
    v = Kept("potential=True")
    vols = Kept("magnitude=True")
    tet_tags = Kept("magnitude=True")
    barycenters_mm = Kept("magnitude=True")
    E_slots = Kept("nodal=True")
    slot_node = Kept("nodal=True")
    slot_tag = Kept("nodal=True and a recovery whose slots are per tissue")

    @property
    def summary(self) -> metrics.FieldMetrics:
        """The gray-matter metrics, which a mesh without gray matter has none of."""
        return self._metrics_over(DEFAULT_REGION)

    def summary_for(self, region: metrics.Region) -> metrics.FieldMetrics:
        """Metrics for a tissue region, computed once.

        Any region but gray matter needs ``magnE``, so the run has to have passed
        ``magnitude=True``. A region the mesh does not hold raises ``ValueError``.
        """
        return self._metrics_over(region)

    def peak_magnE(self, region: metrics.Region = DEFAULT_REGION) -> float:
        return self.summary_for(region)["peak_magnE"]

    def peak_location_mm(
        self, region: metrics.Region = DEFAULT_REGION
    ) -> npt.NDArray[np.float64]:
        return self.summary_for(region)["peak_location_mm"]

    def center_of_gravity_mm(
        self, region: metrics.Region = DEFAULT_REGION
    ) -> npt.NDArray[np.float64]:
        return self.summary_for(region)["center_of_gravity_mm"]

    def focality(self, frac: float = 0.5, region: metrics.Region = DEFAULT_REGION) -> float:
        """Volume with ``|E| >= frac *`` the 99.9th percentile of |E| in the region.

        The anchor is a high percentile rather than :meth:`peak_magnE` so that one outlier
        element cannot move the threshold; see :func:`cunibs.metrics.focality`.

        A summary carries the default fractions; any other one needs ``magnE``, so the run has to
        have passed ``magnitude=True``.
        """
        volumes = self.summary_for(region)["focality_m3"]
        key = f"{frac:g}"
        if key in volumes:
            return volumes[key]
        mask = metrics.region_mask(self.tet_tags, region)
        return metrics.focality(self.magnE, self.vols, mask, frac)

    def nodal_field(self, region: metrics.Region = DEFAULT_REGION) -> npt.NDArray[np.float32]:
        """The recovered field at the mesh nodes, on ``region``'s side of any boundary.

        Returns ``(n_nodes, 3)`` with NaN at every node ``region`` does not reach, which is the
        form an interpolation onto a cortical surface consumes. The run has to have passed
        ``nodal=True``.

        ``region="all"`` is only for ``recovery="spr_global"``: the other modes give a node on a
        tissue boundary one value per tissue.
        """
        e, node = self.E_slots, self.slot_node
        if "slot_tag" not in self.arrays:
            # The slots are the nodes themselves.
            reached = np.zeros(self.n_nodes, dtype=bool)
            of_region = metrics.region_mask(self.tet_tags, region)
            reached[self.arrays["tet_nodes"][of_region]] = True
            keep = reached[node]
        elif region == "all":
            raise ValueError(
                f"nodal_field(region='all') is ambiguous for recovery={self.recovery!r}: its "
                "field is two-valued at a tissue boundary, so a node there has one value per "
                "tissue. Name a tissue label instead."
            )
        else:
            keep = self.slot_tag == metrics.region_tag(region)
        out = np.full((self.n_nodes, 3), np.nan, dtype=np.float32)
        out[node[keep]] = e[keep]
        return out
