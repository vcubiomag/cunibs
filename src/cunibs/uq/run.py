"""The Monte Carlo over one placement's conductivities."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import cupy as cp
import numpy as np

from cunibs import metrics
from cunibs._common import NO_ROIS
from cunibs.adm.target import check_target
from cunibs.fem.placement import coil_dadt_at_nodes
from cunibs.fem.potential import MAX_BLOCK
from cunibs.fem.recovery import check_operator, evaluate_field
from cunibs.placement.pose import CoilPose
from cunibs.solver import SUMMARY_LAYOUT, accumulate_moments
from cunibs.uq.maps import SobolMapFit, map_expansion
from cunibs.uq.result import ConductivityUQResult, check_outputs, percentile_name
from cunibs.uq.solve import DrawSolver

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from cunibs.adm.target import ResolvedTarget
    from cunibs.coil import Coil
    from cunibs.fem.recovery import RecoveryOperator
    from cunibs.placement.pose import Placement
    from cunibs.uq.assembly import ConductivityUQPrecompute
    from cunibs.uq.config import ConductivityDraws

_CENTER_OF_GRAVITY, _QUANTILES = SUMMARY_LAYOUT[2], SUMMARY_LAYOUT[5]


class _Moments:
    """The running mean and squared deviations of the fields of a mesh's ``n_tet`` elements.

    ``elements`` are the ones a field is written in, ``None`` for all of them. The rest have
    moments of zero.
    """

    def __init__(self, n_tet: int, elements: cp.ndarray | None) -> None:
        self._n_tet = n_tet
        self._elements = elements
        self._count = 0
        n = n_tet if elements is None else int(elements.shape[0])
        self._mean = cp.zeros(n, dtype=cp.float32)
        self._squares = cp.zeros(n, dtype=cp.float32)

    def add(self, fields: list[cp.ndarray]) -> None:
        stream = cp.cuda.get_current_stream().ptr
        accumulate_moments(
            fields, self._elements, self._count, self._mean, self._squares, stream
        )
        self._count += len(fields)

    def mean(self) -> cp.ndarray:
        return self._on_mesh(self._mean)

    def std(self) -> cp.ndarray:
        return self._on_mesh(cp.sqrt(self._squares / max(self._count - 1, 1)))

    def _on_mesh(self, values: cp.ndarray) -> cp.ndarray:
        if self._elements is None:
            return values
        out = cp.zeros(self._n_tet, dtype=cp.float32)
        out[self._elements] = values
        return out


def run_conductivity_uq(
    pre: ConductivityUQPrecompute,
    coil: Coil,
    placement: Placement | CoilPose,
    draws: ConductivityDraws,
    *,
    pose: CoilPose | None = None,
    didt: float = 1e6,
    record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
    percentiles: Sequence[float] = metrics.DEFAULT_PERCENTILES,
    recovery: RecoveryOperator | None = None,
    width: int = MAX_BLOCK,
    moments: bool = False,
    sobol_maps: bool = False,
    provenance: Mapping[str, Any] = MappingProxyType({}),
) -> ConductivityUQResult:
    """Solve one placement at every conductivity vector of ``draws``; return |E| statistics.

    ``draws`` comes from :meth:`~cunibs.uq.ConductivityUQConfig.draw` or is built directly, and
    must vary the tissues ``pre`` was built for. ``placement`` is recorded in the result. The coil
    sits at ``pose``, or at ``placement`` when that is a :class:`~cunibs.CoilPose`; a
    :class:`~cunibs.Placement` needs its pose from :meth:`~cunibs.Subject.place`. ``didt`` is the
    coil current's rate of change in A/s; the field is linear in it.

    The coil's field and the per-tissue parts of the matrix and the right-hand side do not depend
    on the conductivities and are formed once. Every draw is solved to the tolerance of the
    precompute's solver, on a hierarchy of its own if the shared one falls short.

    Every draw records the gray-matter ``percentiles`` of ``|E|``, the volume at or above half the
    99.9th percentile, and the centre of gravity of that volume. ``record_rois``, a
    ``{name: ResolvedTarget}`` mapping, adds each draw's volume-weighted mean ``|E|`` per named
    ROI.

    ``recovery`` post-processes each draw's field before any statistic is taken, so the moment
    arrays and the per-draw scalars all describe the same field. It is a prebuilt operator from
    :func:`~cunibs.fem.ensure_recovery`, or ``None`` for the raw per-tetrahedron field. One
    limited to some tissues leaves the per-element arrays zero elsewhere.

    ``width`` is how many draws solve at once, a power of two up to ``MAX_BLOCK``. It sets the
    device memory a block takes and changes no result.

    ``moments`` keeps the per-element mean and standard deviation of ``|E|``. ``sobol_maps`` keeps
    each tissue's first-order and total Sobol index in every element (:class:`~cunibs.uq.SobolMaps`)
    from a polynomial chaos expansion fitted there. It needs draws from a configuration, whose
    prior the expansion is orthonormal to.
    """
    ctx = pre.ctx
    n_tet = int(ctx.tet_nodes.shape[0])
    check_operator(ctx, recovery)
    if draws.tags != tuple(pre.perturbed_tags):
        raise ValueError(
            f"the draws vary tissues {draws.tags} but the precompute was built for "
            f"{tuple(pre.perturbed_tags)}. Build it with "
            "build_conductivity_uq_precompute(ctx, draws.tags), or use "
            "Subject.simulate_conductivity_uq, which matches them for you."
        )
    check_outputs(percentiles, record_rois)
    for roi in record_rois.values():
        check_target(roi, n_tet)
    if recovery is not None and recovery.tissues is not None:
        missing = ctx.tissues_read(record_rois.values()) - recovery.tissues
        if missing:
            raise ValueError(
                f"recovery leaves out the tissues {sorted(missing)}, which the per-draw "
                "statistics are taken over: gray matter and those of every ROI in record_rois."
            )
    if pose is None:
        if not isinstance(placement, CoilPose):
            raise TypeError(
                "run_conductivity_uq needs the coil's pose: pass pose=subject.place(coil, "
                "placement), or a CoilPose as the placement."
            )
        pose = placement
    expansion = map_expansion(draws) if sobol_maps else None

    dadt = coil_dadt_at_nodes(coil.positions_m, coil.moments, pose.matrix, didt, ctx.nodes_mm)
    solver = DrawSolver(pre, dadt, draws, width)
    # What the draws accumulate is allocated after the warm start is built, which takes room too.
    running = _Moments(n_tet, None if recovery is None else recovery.elements)
    maps = None if expansion is None else SobolMapFit(expansion, n_tet)
    rois = metrics.pack_rois(record_rois)
    gm = ctx.gray_matter
    qs, anchor = metrics.probe_quantiles(percentiles)
    stats, roi_means = [], []
    for block in solver.blocks:
        x = solver.solve(block)
        fields = evaluate_field(
            ctx,
            x,
            dadt[:, None],
            recovery,
            vectors=False,
            magnE=None if maps is None else maps.stage(block),
        ).magnE
        running.add(fields)
        if not gm.empty:
            stats.append(
                gm.summary_table(fields, qs, anchor, [metrics.CENTER_OF_GRAVITY_FRACTION])
            )
        if record_rois:
            roi_means.append(metrics.roi_means(fields, rois))
    del x, fields

    mean = running.mean()
    maps_kept = {"mean_magnE": mean, "std_magnE": running.std()} if moments else {}
    if maps is not None:
        maps_kept["sobol_first"], maps_kept["sobol_total"] = maps.indices()

    def by_draw(blocks: list[cp.ndarray]) -> npt.NDArray[np.float64]:
        """The blocks' rows on the host, in the order of the draws."""
        rows = cp.asnumpy(cp.concatenate(blocks))
        out = np.empty(rows.shape)
        out[solver.order] = rows
        return out

    samples = {}
    if stats:
        table = by_draw(stats)
        for i, percentile in enumerate(percentiles, _QUANTILES):
            samples[percentile_name(percentile)] = table[:, i]
        samples["focality"] = table[:, -1]
        samples["center_of_gravity"] = table[:, _CENTER_OF_GRAVITY : _CENTER_OF_GRAVITY + 3]
    if roi_means:
        samples |= zip(rois.names, by_draw(roi_means).T, strict=True)
    kept = {name: cp.asnumpy(values) for name, values in maps_kept.items()}
    return ConductivityUQResult(
        placement=placement,
        pose=pose,
        coil_name=coil.name,
        didt=didt,
        recovery="raw" if recovery is None else recovery.mode,
        summaries={} if gm.empty else {gm.region: gm.summarize([mean])[0]},
        arrays={**ctx.host_elements, **kept} if kept else {},
        provenance=dict(provenance),
        draws=draws,
        samples=samples,
    )
