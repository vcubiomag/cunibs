"""Run TMS simulations and store their results."""

from __future__ import annotations

import threading
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast, overload

import cupy as cp
import h5py
import numpy as np
import numpy.typing as npt

from cunibs import metrics
from cunibs._common import (
    DEFAULT_REGION,
    NO_ROIS,
    as_point,
    check_didt,
    check_format_version,
    check_same_length,
    corrupt_as_value_error,
    opt_array,
    read_metrics,
    read_provenance,
    write_metrics,
    write_provenance,
)
from cunibs._memory import (
    library_memory_errors,
    release_scratch,
    scratch_pool,
    unpooled,
)
from cunibs.adm.target import check_elements
from cunibs.fem import (
    MAX_BLOCK,
    PlacementResult,
    Recovery,
    RecoveryOperator,
    SolverContext,
    build_context,
    ensure_recovery,
    ensure_sweep_basis,
    solve_placements_block,
    validate_recovery,
)
from cunibs.fem.solve import spatial_order
from cunibs.mesh import EEG_POSITIONS_GROUP, HeadMesh, load_mesh
from cunibs.placement.pose import (
    DEFAULT_CLEARANCE_MM,
    DEFAULT_MAX_TILT_DEG,
    CoilPose,
    Placement,
    read_request,
    write_request,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
    from typing import Self

    from cunibs._transfer import AsyncCopier
    from cunibs.adm.target import ResolvedTarget, Target
    from cunibs.coil import Coil
    from cunibs.placement.targeted import TargetedPlacement
    from cunibs.uq import (
        ConductivityDraws,
        ConductivityUQConfig,
        ConductivityUQPrecompute,
        ConductivityUQResult,
    )

_FORMAT_VERSION = 1

# The widest chunk a sweep starts at. Only _block_width changes it.
_widest_block = MAX_BLOCK


@contextmanager
def _block_width(k: int) -> Iterator[None]:
    """Cap the chunk width of sweeps started inside the block, for checks that it moves nothing.

    Process-wide and not thread-safe; it exists for tests and benchmarks, not for callers.
    """
    global _widest_block
    if not 1 <= k <= MAX_BLOCK:
        raise ValueError(f"block width must be in [1, {MAX_BLOCK}], got {k}")
    previous, _widest_block = _widest_block, k
    try:
        yield
    finally:
        _widest_block = previous


# Per-tetrahedron metric inputs on the host, shared by reference across every FieldResult.
type _HostMetricInputs = tuple[
    npt.NDArray[np.float32], npt.NDArray[np.int32], npt.NDArray[np.float64]
]


def _read_only[T: np.ndarray](array: T) -> T:
    """``array``, made safe to share by reference: an in-place edit would reach every holder."""
    array.setflags(write=False)
    return array


def _published[T](value: T) -> T:
    """``value``, once the stream that built it has finished.

    The subject caches device state built on whichever stream first asked for it, and a later
    call may read it from another; waiting here orders every stream after the build.
    """
    cp.cuda.get_current_stream().synchronize()
    return value


@cache
def _environment() -> dict[str, str]:
    """The code, its dependencies and the hardware, probed once per process.

    Keys follow the openPMD base standard's root attributes, the convention for a simulation code
    stamping HDF5 output. ``machine`` carries the GPU and its compute capability because that is
    what a result depends on: the same inputs reproduce bitwise on the same hardware and software,
    and may differ across GPU architectures or CUDA versions.

    Provenance must never be the reason a save fails, so anything that cannot be probed is left
    out rather than fabricated.
    """
    info: dict[str, str] = {"software": "cuNIBS"}
    with suppress(Exception):
        info["softwareVersion"] = version("cunibs")

    deps: list[str] = []
    for module in ("numpy", "h5py"):
        with suppress(Exception):
            deps.append(f"{module}-{version(module)}")
    with suppress(Exception):
        deps.append(f"cupy-{cp.__version__}")
    with suppress(Exception):
        runtime = cp.cuda.runtime
        deps.append(f"cuda-runtime-{runtime.runtimeGetVersion()}")
        deps.append(f"cuda-driver-{runtime.driverGetVersion()}")
    with suppress(Exception):
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        name = props["name"]
        info["machine"] = (
            f"{name.decode() if isinstance(name, bytes) else name}; "
            f"sm_{props['major']}{props['minor']}"
        )
    if deps:
        info["softwareDependencies"] = "; ".join(deps)
    return info


def _roi_means(
    fields: Sequence[cp.ndarray], record_rois: Mapping[str, ResolvedTarget]
) -> list[dict[str, float] | None]:
    """Each field's volume-weighted mean ``|E|`` per ROI, reduced on the device and copied back
    together."""
    if not record_rois:
        return [None] * len(fields)
    means = cp.asnumpy(
        cp.stack(
            [
                metrics.roi_mean(magn, roi.elem_idx, roi.weights)
                for magn in fields
                for roi in record_rois.values()
            ]
        )
    ).reshape(len(fields), len(record_rois))
    return [dict(zip(record_rois, row.tolist(), strict=True)) for row in means]


def _sites(
    placements: Sequence[Placement | CoilPose], method: str
) -> list[Placement | CoilPose]:
    if isinstance(placements, Placement | CoilPose):
        raise TypeError(
            f"{method}() takes a sequence of placements; wrap a single one in a list, or "
            "use the matching simulate() method."
        )
    sites = list(placements)
    for site in sites:
        if not isinstance(site, Placement | CoilPose):
            raise TypeError(
                f"{method}() takes Placement and CoilPose items, got {type(site).__name__}."
            )
    return sites


@dataclass(frozen=True)
class _Retain:
    """Which full-volume arrays a result keeps. Metrics are always computed regardless."""

    magnitude: bool
    vectors: bool
    potential: bool
    nodal: bool = False


def _landmarks(
    points: Mapping[str, npt.ArrayLike] | None, what: str
) -> Mapping[str, npt.NDArray[np.float64]]:
    out = {}
    for label, xyz in (points or {}).items():
        p = as_point(xyz)
        if not np.isfinite(p).all():
            raise ValueError(f"{what} position {label!r} must be finite.")
        p.setflags(write=False)
        out[str(label)] = p
    return MappingProxyType(out)


def _find_landmarks(
    path: Path, cap: str | None
) -> tuple[dict[str, npt.NDArray[np.float64]], dict[str, npt.NDArray[np.float64]]]:
    """The electrodes and fiducials of ``cap`` beside or inside a mesh file, empty when the
    default cap is not there."""
    from cunibs.head.eeg import DEFAULT_CAP, EEG_POSITIONS_DIR, read_cap, read_fiducials

    name = DEFAULT_CAP if cap is None else cap
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            present = name in f.get(EEG_POSITIONS_GROUP, {})
        source = path
    else:
        source = path.parent / EEG_POSITIONS_DIR / f"{name.removesuffix('.csv')}.csv"
        present = source.is_file()
    if not present:
        if cap is not None:
            raise FileNotFoundError(f"{path} has no EEG cap {cap!r} beside or inside it.")
        return {}, {}
    return read_cap(source, name), read_fiducials(source, name)


class Subject:
    """Hold a head mesh, its EEG landmarks, and its reusable GPU solver state.

    ``electrodes`` maps EEG labels such as ``"C3"`` to scalp positions in mm, and ``fiducials``
    maps ``"Nz"``, ``"Iz"``, ``"LPA"`` and ``"RPA"`` to theirs, both in the mesh's coordinates. A
    :class:`Placement` centred on a label needs the electrodes, and one with ``handle_deg``
    needs the fiducials. :meth:`from_mesh` finds both beside a CHARM mesh.
    """

    def __init__(
        self,
        mesh: HeadMesh,
        *,
        electrodes: Mapping[str, npt.ArrayLike] | None = None,
        fiducials: Mapping[str, npt.ArrayLike] | None = None,
    ) -> None:
        self._mesh = mesh
        self._electrodes = _landmarks(electrodes, "electrodes")
        self._fiducials = _landmarks(fiducials, "fiducials")
        self._ctx: SolverContext | None = None
        self._host_metrics: _HostMetricInputs | None = None
        self._file_order: tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]] | None = None
        self._host_slots: dict[
            Recovery, tuple[npt.NDArray[np.int32], npt.NDArray[np.int32] | None]
        ] = {}
        self._default_slice: metrics.RegionSlice | None = None
        self._conductivity_uq_pre: dict[tuple[int, ...], ConductivityUQPrecompute] = {}
        self._copier: AsyncCopier | None = None
        # Guards every lazy field above: under the free-threaded build two threads sharing a
        # subject would otherwise each build a solver context, and free() could clear one out
        # from under a reader mid-sweep. Reentrant because _region_slice and
        # _host_metric_inputs both go through `context`.
        self._lock = threading.RLock()

    @classmethod
    def from_mesh(cls, mesh_file: str | Path, *, cap: str | None = None) -> Subject:
        """Load a mesh, with the EEG electrodes and fiducials of one of its caps.

        For a ``.msh`` the cap is ``eeg_positions/<cap>.csv`` beside it, where CHARM writes it in
        ``m2m_<id>``; an ``.h5`` saved with ``eeg_positions`` carries its caps. ``cap`` defaults
        to :data:`cunibs.head.DEFAULT_CAP`, and the subject has no landmarks when that cap is
        absent. A ``cap`` named here must exist.
        """
        electrodes, fiducials = _find_landmarks(Path(mesh_file), cap)
        return cls(load_mesh(mesh_file), electrodes=electrodes, fiducials=fiducials)

    @property
    def electrodes(self) -> Mapping[str, npt.NDArray[np.float64]]:
        """EEG label to scalp position in mm; empty when the subject has none."""
        return self._electrodes

    @property
    def fiducials(self) -> Mapping[str, npt.NDArray[np.float64]]:
        """Fiducial label (``Nz``, ``Iz``, ``LPA``, ``RPA``) to position in mm; empty when the
        subject has none."""
        return self._fiducials

    @overload
    def place(self, coil: Coil, site: Placement) -> CoilPose: ...
    @overload
    def place(self, coil: Coil, site: Sequence[Placement]) -> list[CoilPose]: ...
    def place(
        self, coil: Coil, site: Placement | Sequence[Placement]
    ) -> CoilPose | list[CoilPose]:
        """The pose ``coil`` comes to rest in at a site, or at each of several.

        See :class:`Placement` for how the coil is seated. The pose carries its exact
        casing-to-scalp ``clearance_mm``, at least the placement's less a micrometre, and its
        ``tilt_deg`` from the site's scalp normal. :meth:`simulate` places a :class:`Placement`
        the same way.
        """
        single = isinstance(site, Placement)
        sites = [site] if single else list(site)
        for s in sites:
            if not isinstance(s, Placement):
                raise TypeError(f"place() takes Placement sites, got {type(s).__name__}.")
        poses = self._place(coil, sites) if sites else []
        return poses[0] if single else poses

    def _place(self, coil: Coil, sites: Sequence[Placement]) -> list[CoilPose]:
        from cunibs.placement.rest import place_sites

        poses, _ = place_sites(self.context, coil, sites, self._electrodes, self._fiducials)
        return poses

    @overload
    def seat(self, coil: Coil, pose: CoilPose, clearance_mm: float = ...) -> CoilPose: ...
    @overload
    def seat(
        self, coil: Coil, pose: Sequence[CoilPose], clearance_mm: float = ...
    ) -> list[CoilPose]: ...
    def seat(
        self,
        coil: Coil,
        pose: CoilPose | Sequence[CoilPose],
        clearance_mm: float = DEFAULT_CLEARANCE_MM,
    ) -> CoilPose | list[CoilPose]:
        """A pose moved along its own z axis, in or out, until the casing rests
        ``clearance_mm`` from the scalp, keeping its orientation; or each of several.

        Use it to bring a pose from elsewhere, such as a neuronavigation recording, into
        contact. The result carries its exact clearance.
        """
        from cunibs.placement.clearance import seat_poses

        single = isinstance(pose, CoilPose)
        poses = [pose] if single else list(pose)
        out = seat_poses(self.context, coil, poses, clearance_mm) if poses else []
        return out[0] if single else out

    @overload
    def clearance(self, coil: Coil, pose: CoilPose) -> float: ...
    @overload
    def clearance(self, coil: Coil, pose: Sequence[CoilPose]) -> npt.NDArray[np.float64]: ...
    def clearance(
        self, coil: Coil, pose: CoilPose | Sequence[CoilPose]
    ) -> float | npt.NDArray[np.float64]:
        """The least distance in mm from the coil's casing to the scalp at a pose, or at each.

        It is exact over the casing's triangles, and ``inf`` past 50 mm. A negative value means
        the casing enters the head, by that far along the coil's own axis. A coil without a
        casing is measured at its dipoles.
        """
        from cunibs.placement.clearance import pose_clearances

        single = isinstance(pose, CoilPose)
        poses = [pose] if single else list(pose)
        if not poses:
            return np.zeros(0)
        out = pose_clearances(self.context, coil, np.stack([p.matrix for p in poses]))
        return float(out[0]) if single else out

    def target(
        self,
        coil: Coil,
        target: Target | ResolvedTarget | npt.ArrayLike,
        *,
        clearance_mm: float = DEFAULT_CLEARANCE_MM,
        radius_mm: float = 25.0,
        max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
        didt: float = 1e6,
        **search_options: Any,
    ) -> TargetedPlacement:
        """The pose resting on the scalp that induces the strongest field at ``target``.

        ``target`` is a :class:`~cunibs.Target`, a resolved one, or a point in mm (the magnitude
        of the field at the nearest gray-matter element). The search ranges over coil positions
        whose hotspot lies within ``radius_mm`` of the scalp point nearest the target, every
        handle angle, and tilts within ``max_tilt_deg`` of the scalp normal, with the coil
        resting ``clearance_mm`` from the scalp. It grows the window when the best pose sits on
        its rim. Every pose it can return rests on the head, so none intersects it, and has
        scalp under the coil's centre; ``ValueError`` is raised when the window holds none.

        The objective is linear in the field, so one adjoint solve scores every pose by
        reciprocity, and the best is scored exactly. The search is several CMA-ES runs from
        different handle headings; the result's ``search.n_agree`` counts the runs that reached
        the returned pose's score. ``search_options`` go to
        :func:`cunibs.placement.search.search_contact` (``max_radius_mm``, ``n_headings``,
        ``population``). Pass the result's ``pose`` to :meth:`simulate` for the full field.
        """
        from cunibs.placement.targeted import target_coil

        return target_coil(
            self,
            coil,
            target,
            clearance_mm=clearance_mm,
            radius_mm=radius_mm,
            max_tilt_deg=max_tilt_deg,
            didt=didt,
            **search_options,
        )

    def _poses(self, coil: Coil, sites: Sequence[Placement | CoilPose]) -> list[CoilPose]:
        """Each request's pose: sites placed at rest, and poses as given, after one check of
        every pose not placed for this coil, which warns when any puts the casing on or in the
        scalp.

        Callers run it on their own allocator, not the scratch pool: placement caches a coil's
        contact points and the scalp's bins on the device, which the scratch pool must not hold
        past a call."""
        from cunibs.placement.clearance import warn_if_intersecting

        out: list[CoilPose | None] = [s if isinstance(s, CoilPose) else None for s in sites]
        at = [i for i, s in enumerate(sites) if isinstance(s, Placement)]
        if at:
            placed = self._place(coil, [cast("Placement", sites[i]) for i in at])
            for i, pose in zip(at, placed, strict=True):
                out[i] = pose
        poses = cast("list[CoilPose]", out)
        warn_if_intersecting(self.context, coil, poses)
        return poses

    def free(self) -> None:
        """Release cached GPU state: solver context, AMG hierarchies, UQ precompute and scratch.

        This returns the subject's device memory to the device, so a loop over many subjects can
        reclaim memory as it goes. Arrays a caller still holds from the cached state, such as
        ``subject.context``'s, stay valid and are released when dropped. The subject stays usable
        afterwards; cached state is rebuilt lazily on the next call. Also available via the context
        manager: ``with Subject.from_mesh(path) as subject: ...``.
        """
        with self._lock:
            self._conductivity_uq_pre.clear()
            # The recovery operators hang off the context, so dropping it releases them too.
            self._ctx = None
            self._host_metrics = None
            self._file_order = None
            self._host_slots.clear()
            self._default_slice = None
            if self._copier is not None:
                self._copier.drain()
                self._copier = None
            release_scratch()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.free()

    def _async_copier(self) -> AsyncCopier:
        """The pinned ring a multi-chunk call copies retained arrays through, kept until free()."""
        # Imported here because it brings in cuda.core, which a single-chunk call never needs.
        from cunibs._transfer import AsyncCopier

        with self._lock:
            if self._copier is None:
                self._copier = AsyncCopier()
            return self._copier

    def _release_free_blocks(self) -> None:
        """Return every free block a pool holds to the device, after an allocation failed.

        Each pool only reclaims its own blocks when it runs out, so memory cached by one is out of
        reach of the others until handed back. The default pool is the caller's, but its free
        blocks are unused memory, and a failed allocation is the moment they are needed.
        """
        release_scratch()
        cp.get_default_memory_pool().free_all_blocks()

    def _build[T](self, build: Callable[[], T]) -> T:
        """Run a build of cached state, giving each array it keeps its own allocation.

        Its temporaries come from the build's own arena (see :mod:`cunibs._memory`). A build that
        runs out of memory is retried once after :meth:`_release_free_blocks`. Callers hold the
        subject's lock.
        """
        with cp.cuda.using_allocator(unpooled):
            try:
                return _published(build())
            except MemoryError:
                pass
            # Outside the handler, whose traceback keeps the failed attempt's arrays alive.
            self._release_free_blocks()
            return _published(build())

    @property
    def mesh(self) -> HeadMesh:
        """The mesh in the order every result array is indexed by.

        :func:`~cunibs.fem.build_context` lays the loaded mesh out along a Morton curve, so this
        is a reordering of the file's nodes and tetrahedra rather than the arrays
        :func:`~cunibs.mesh.load_mesh` returned. Reading it builds the solver context.
        """
        return self.context.mesh

    def _orders(self) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
        # Recomputed rather than kept from the build: the sorts are stable, so the same inputs give
        # the same permutations, and a run that never asks holds neither.
        with self._lock:
            if self._file_order is None:
                with cp.cuda.using_allocator(scratch_pool().malloc):
                    node_perm, _, tet_perm = spatial_order(
                        cp.asarray(self._mesh.nodes_mm), cp.asarray(self._mesh.tet_nodes)
                    )
                    self._file_order = (
                        _read_only(cp.asnumpy(node_perm)),
                        _read_only(cp.asnumpy(tet_perm)),
                    )
            return self._file_order

    @property
    def element_order(self) -> npt.NDArray[np.integer]:
        """For each element of :attr:`mesh`, its index in the mesh this subject was loaded from.

        ``file_data[subject.element_order]`` puts per-element data from the file in result order.
        ``out[subject.element_order] = result.magnE`` puts a result in file order.
        """
        return self._orders()[1]

    @property
    def node_order(self) -> npt.NDArray[np.integer]:
        """For each node of :attr:`mesh`, its index in the mesh this subject was loaded from.

        Used as :attr:`element_order` is, for per-node arrays such as ``result.v``.
        """
        return self._orders()[0]

    @property
    def context(self) -> SolverContext:
        with self._lock:
            if self._ctx is None:
                self._ctx = self._build(lambda: build_context(self._mesh))
            return self._ctx

    def roi(
        self,
        position_mm: npt.ArrayLike,
        radius_mm: float = 0.0,
        region: metrics.Region = "gray_matter",
    ) -> ResolvedTarget:
        """Volume-weighted ROI of ``region`` elements around ``position_mm`` (nearest if radius 0).

        Returns a :class:`~cunibs.adm.target.ResolvedTarget` usable as a ``record_rois`` probe or as
        the target of :func:`cunibs.adm.build_reciprocity` and :func:`cunibs.adm.optimize`.
        """
        from cunibs.adm.target import Target, resolve_target

        return resolve_target(
            self.context, Target(position_mm, region=region, radius_mm=radius_mm)
        )

    def depth_probes(
        self,
        cortical_point_mm: npt.ArrayLike,
        inward_dir: npt.ArrayLike,
        depths_mm: Sequence[float],
        radius_mm: float = 0.0,
        region: metrics.Region = "all",
    ) -> list[ResolvedTarget]:
        """ROIs at increasing depth along ``inward_dir`` from a cortical point."""
        p = as_point(cortical_point_mm)
        d = as_point(inward_dir)
        norm = float(np.linalg.norm(d))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("inward_dir must be a non-zero, finite 3-vector.")
        d = d / norm
        return [
            self.roi(p + depth * d, radius_mm=radius_mm, region=region) for depth in depths_mm
        ]

    def _conductivity_draws(
        self, conductivity: ConductivityUQConfig | ConductivityDraws
    ) -> ConductivityDraws:
        """The draws a UQ run solves on this mesh, from a config or as supplied."""
        from cunibs.uq import ConductivityUQConfig

        with self._lock:
            ctx = self.context
            with cp.cuda.using_allocator(scratch_pool().malloc):
                mesh_tags = cp.asnumpy(cp.unique(ctx.tet_tags)).tolist()
        if isinstance(conductivity, ConductivityUQConfig):
            return conductivity.draw(mesh_tags)
        return conductivity.on_mesh(mesh_tags)

    def _conductivity_uq_precompute(self, tags: tuple[int, ...]) -> ConductivityUQPrecompute:
        """Build (and cache) the per-tissue stiffness components for the tissues ``tags``.

        Cached by the set of varying tissues, so repeated UQ runs on the same subject reuse them.
        """
        from cunibs.uq import build_conductivity_uq_precompute

        with self._lock:
            ctx = self.context
            if tags not in self._conductivity_uq_pre:
                self._conductivity_uq_pre[tags] = self._build(
                    lambda: build_conductivity_uq_precompute(ctx, tags)
                )
            return self._conductivity_uq_pre[tags]

    def _provenance(self, coil: Coil, *, seeded: bool = True) -> dict[str, Any]:
        """What produced this run: the environment, and the mesh, coil and tolerance it used.

        Hashes ``self._mesh``, the mesh as loaded. ``self.mesh`` is the Morton reordering
        ``build_context`` produced, which would force a context build and would digest arrays the
        input file does not contain; the identity worth recording is the file's.

        A sweep basis is recorded for the runs it seeds (``seeded``), since their solves land at a
        different point within the tolerance.
        """
        basis = self.context.sweep_basis if seeded else None
        return {
            **_environment(),
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S %Z"),
            "mesh_content_hash": self._mesh.content_hash,
            "mesh_n_nodes": self._mesh.n_nodes,
            "mesh_n_tets": self._mesh.n_tets,
            "coil_n_dipoles": coil.n_dipoles,
            "solver_tolerance": float(self.context.solver.tolerance),
            "sweep_basis_coil": None if basis is None else basis.coil_name,
            "sweep_basis_size": None if basis is None else basis.requested_size,
        }

    @property
    def _region_slice(self) -> metrics.RegionSlice:
        """The field-independent half of a summary over the default region, gathered once."""
        with self._lock:
            if self._default_slice is None:
                ctx = self.context
                self._default_slice = self._build(
                    lambda: metrics.region_slice(
                        ctx.vols, ctx.tet_barycenters_mm, ctx.tet_tags, DEFAULT_REGION
                    )
                )
            return self._default_slice

    @property
    def _host_metric_inputs(self) -> _HostMetricInputs:
        """Host ``(vols, tet_tags, barycenters_mm)``, built once and shared by every result."""
        with self._lock:
            if self._host_metrics is None:
                ctx = self.context
                self._host_metrics = (
                    _read_only(cp.asnumpy(ctx.vols)),
                    _read_only(cp.asnumpy(ctx.tet_tags)),
                    _read_only(cp.asnumpy(ctx.tet_barycenters_mm)),
                )
            return self._host_metrics

    def _recovery_operator(
        self, recovery: Recovery, tissues: Collection[int] | None = None
    ) -> RecoveryOperator | None:
        """Build (and cache on the context) the patch weights for ``recovery``.

        Held here rather than reached from inside a solve so the build is serialised against
        other threads sharing this subject, and so it is built as cached state, since the
        operator outlives the chunk that first asked for it. ``tissues`` is what the call reads;
        see :meth:`_needed_tissues`.
        """
        # A call reading no tissue has no field to recover.
        if recovery == "raw" or (tissues is not None and not tissues):
            return None
        with self._lock:
            ctx = self.context
            return self._build(lambda: ensure_recovery(ctx, recovery, tissues))

    def _needed_tissues(
        self, full_volume: bool, record_rois: Mapping[str, ResolvedTarget]
    ) -> frozenset[int] | None:
        """The tissues a call reads the recovered field on, or ``None`` for all of them.

        A call that keeps no full-volume array reads only its summary region and its ROIs, so the
        recovery can skip the rest of the head.
        """
        tet_tags = self.context.tet_tags
        for target in record_rois.values():
            check_elements(target, int(tet_tags.shape[0]))
        if full_volume:
            return None
        tags = set()
        if not self._region_slice.empty:
            tags.add(metrics.region_tag(DEFAULT_REGION))
        for target in record_rois.values():
            tags.update(int(t) for t in cp.asnumpy(cp.unique(tet_tags[target.elem_idx])))
        return frozenset(tags)

    def _reduce_chunk(
        self,
        chunk: Sequence[Placement | CoilPose],
        poses: Sequence[CoilPose],
        outs: Sequence[PlacementResult],
        coil: Coil,
        didt: float,
        retain: _Retain,
        region: metrics.RegionSlice,
        recovery: Recovery,
        op: RecoveryOperator | None,
        record_rois: Mapping[str, ResolvedTarget],
        provenance: dict[str, Any] | None,
        copier: AsyncCopier | None,
        held: list[object],
    ) -> list[FieldResult]:
        """Turn one solved chunk into results, summarising on the device.

        Runs inside the scratch pool, so nothing it returns may be device-backed.
        ``RegionSlice.summarize`` satisfies that: it returns Python floats and host arrays even
        when every input is on the device.

        With a ``copier`` the retained arrays are queued behind the chunk's GPU work rather than
        copied now, and are complete only once ``copier.fence()`` passes. ``held`` must keep what
        they touch alive until then.
        """
        if copier is None:
            to_host = cp.asnumpy
        else:
            produced = cp.cuda.Event(disable_timing=True)
            produced.record()

            def to_host(a: cp.ndarray) -> npt.NDArray[Any]:
                return copier.copy(a, produced, held)

        # nodal_field resolves its region against tet_tags, so a nodal result needs the host
        # metric inputs even without magnitude.
        host = self._host_metric_inputs if (retain.magnitude or retain.nodal) else None
        slot_node, slot_tag = self._host_slot_maps(op) if retain.nodal else (None, None)
        # Only per-node slots need the connectivity to say which nodes a region touches; a
        # (node, tissue) slot carries its own tag.
        tet_nodes = (
            _read_only(self.context.mesh.tet_nodes)
            if retain.nodal and slot_tag is None
            else None
        )
        n_nodes = int(self.context.n_nodes) if retain.nodal else None
        fields = [out["magnE"] for out in outs]
        summaries = [None] * len(chunk) if region.empty else region.summarize_block(fields)
        roi_means = _roi_means(fields, record_rois)
        return [
            FieldResult(
                summary=summary,
                roi_means=rois,
                magnE=to_host(out["magnE"]) if retain.magnitude else None,
                E=to_host(out["E"]) if retain.vectors else None,
                v=to_host(out["v"]) if retain.potential else None,
                transform=np.asarray(out["transform"]),
                placement=site,
                pose=pose,
                coil_name=coil.name,
                didt=didt,
                vols=host[0] if host else None,
                tet_tags=host[1] if host else None,
                barycenters_mm=host[2] if host else None,
                recovery=recovery,
                iterations=int(out["iterations"]),
                relative_residual=float(out["relative_residual"]),
                provenance=provenance,
                n_nodes=n_nodes,
                E_slots=to_host(out["E_slots"]) if retain.nodal else None,
                slot_node=slot_node,
                slot_tag=slot_tag,
                tet_nodes=tet_nodes,
            )
            for site, pose, out, summary, rois in zip(
                chunk, poses, outs, summaries, roi_means, strict=True
            )
        ]

    def _host_slot_maps(
        self, op: RecoveryOperator | None
    ) -> tuple[npt.NDArray[np.int32] | None, npt.NDArray[np.int32] | None]:
        """Host ``(slot_node, slot_tag)`` for ``op``, shared by every result it produces.

        Cached because a sweep would otherwise copy an n_slots-length array off the device once
        per placement.
        """
        if op is None:
            return None, None
        with self._lock:
            cached = self._host_slots.get(op.mode)
            if cached is None:
                cached = (
                    _read_only(cp.asnumpy(op.slot_node)),
                    None if op.slot_tag is None else _read_only(cp.asnumpy(op.slot_tag)),
                )
                self._host_slots[op.mode] = cached
            return cached

    def _iter_reduced(
        self,
        coil: Coil,
        sites: Sequence[Placement | CoilPose],
        didt: float,
        retain: _Retain,
        recovery: Recovery,
        record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
    ) -> Iterator[FieldResult]:
        """Solve ``sites`` in chunks, reducing inside a scratch pool and yielding outside it.

        The reduction runs under the scratch allocator, whose blocks every chunk and
        every later call reuse, but the yield happens after the allocator is popped: control
        passes to caller code between chunks, and its allocations must not land in our pool.
        """
        if not sites:
            return
        ctx = self.context
        region = self._region_slice
        # Every site placed and every pose checked before any result is yielded, so a bad site
        # raises and an intersecting pose warns at the call.
        poses = self._poses(coil, sites)
        transforms = np.stack([p.matrix for p in poses])
        temp_pool = scratch_pool()
        with cp.cuda.using_allocator(temp_pool.malloc):
            dip_pos_m = cp.asarray(coil.positions_m)
            dip_moment = cp.asarray(coil.moments)
            tissues = self._needed_tissues(
                retain.magnitude or retain.vectors or retain.nodal, record_rois
            )
        op = self._recovery_operator(recovery, tissues)
        provenance = self._provenance(coil)
        # Placements share the stiffness matrix, so a chunk solves as one lockstep block CG that
        # reads the matrix and hierarchy once for all of it. A chunk starts as wide as the block
        # kernels go and halves when the device runs out of memory for it, which never moves a
        # result: every placement's arithmetic is the same at any width.
        width = _widest_block
        # With arrays to keep and more than one chunk, a chunk's copies to the host run while the
        # next chunk computes, so its results are yielded one chunk late. The pending chunk's
        # device outputs are held until its copies land.
        keeps = retain.magnitude or retain.vectors or retain.potential or retain.nodal
        copier = self._async_copier() if keeps and len(sites) > width else None
        pending: tuple[list[FieldResult], list[cp.cuda.Event], list[object]] | None = None
        start = 0
        try:
            while start < len(sites):
                chunk = sites[start : start + width]
                chunk_poses = poses[start : start + width]
                # The transforms are given, so the solver reads the sites for their count only.
                site_args = [
                    (p.center_mm, p.center_mm + p.rotation[:, 1], 0.0) for p in chunk_poses
                ]
                held: list[object] = []
                batch = None
                try:
                    with library_memory_errors(), cp.cuda.using_allocator(temp_pool.malloc):
                        outs = solve_placements_block(
                            ctx,
                            dip_pos_m,
                            dip_moment,
                            site_args,
                            didt,
                            recovery=op,
                            nodal=retain.nodal,
                            tissues=tissues,
                            transforms=transforms[start : start + len(chunk)],
                            vectors=retain.vectors,
                            potential=retain.potential,
                        )
                        batch = self._reduce_chunk(
                            chunk,
                            chunk_poses,
                            outs,
                            coil,
                            didt,
                            retain,
                            region,
                            recovery,
                            op,
                            record_rois,
                            provenance,
                            copier,
                            held,
                        )
                        del outs
                except MemoryError:
                    if width == 1:
                        raise
                if batch is None:
                    # Outside the handler, whose traceback keeps the failed chunk's arrays alive.
                    outs = None
                    width //= 2
                    if copier is not None:
                        copier.drain()
                    held.clear()
                    self._release_free_blocks()
                    continue
                start += len(chunk)
                if copier is None:
                    yield from batch
                    continue
                if pending is not None:
                    results = pending[0]
                    copier.settle(pending[1])
                    # Before the results go to the caller, who may hold up the next chunk.
                    pending = None
                    yield from results
                    del results
                pending = (batch, copier.fence(), held)
            if pending is not None and copier is not None:
                results = pending[0]
                copier.settle(pending[1])
                pending = None
                yield from results
        finally:
            # An abandoned sweep still has copies writing into its arrays.
            if copier is not None:
                copier.drain()

    def prepare_sweep(self, coil: Coil, size: int = 128) -> None:
        """Seed every later solve on this subject from a basis of ``size`` scalp placements.

        Each solve then starts from the Galerkin solution over those placements' solutions
        rather than from zero, which on a head mesh cuts the CG iterations of a dense sweep about
        one target by about a third. Building the basis costs ``size`` solves (about 0.9 s) and
        ``size`` fp32 vectors of device memory (about 360 MB at the default on a 700k-node mesh),
        so it pays from several hundred placements and is never built implicitly.

        A placement's result does not depend on the other placements in its sweep, with or
        without a basis. It does change, within the solver tolerance, once a basis is present,
        so prepare before the first solve of a sweep whose results will be compared. Results record
        the basis in their provenance. A second call for the same coil and size keeps the basis;
        any other raises until :meth:`free` discards it.
        """
        with self._lock:
            ctx = self.context
            self._build(lambda: ensure_sweep_basis(ctx, coil, size))

    def iter_simulate(
        self,
        coil: Coil,
        placements: Sequence[Placement | CoilPose],
        didt: float = 1e6,
        *,
        magnitude: bool = False,
        vectors: bool = False,
        potential: bool = False,
        nodal: bool = False,
        recovery: Recovery = "harmonic",
        record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
    ) -> Iterator[FieldResult]:
        """Stream one :class:`FieldResult` per placement, in the order given.

        Each placement is a :class:`Placement`, which :meth:`place` seats at rest on the scalp,
        or a :class:`CoilPose`, solved as given. Poses are checked first, all at once, and a
        :class:`~cunibs.CoilIntersectsHeadWarning` names any whose casing touches or enters the
        scalp, unless it came from :meth:`place`, :meth:`seat` or :meth:`target` for the same
        coil, which certify their poses.

        ``didt`` is the coil current's rate of change in A/s; the field is linear in it.

        Every result carries its gray-matter metrics; the flags say which of the full-volume
        arrays to keep as well. All three default to off because they are what makes a result
        large: tens of megabytes on a head mesh, against about a kilobyte without them.

        Retaining ``magnitude`` also unlocks the metrics a precomputed summary cannot
        answer: :meth:`FieldResult.summary_for` for a non-default region, and
        :meth:`FieldResult.focality` at an arbitrary fraction.

        ``recovery`` selects how the reported field is derived from the solve, defaulting to
        ``"harmonic"``, the only mode that converges at a tissue interface. ``E``, ``magnE`` and
        ``summary`` all describe whichever field it selected; the raw field is not additionally
        retained. See :data:`~cunibs.Recovery` for the modes and :mod:`cunibs.fem.recovery` for
        the derivations.

        ``nodal`` keeps the recovered field on its slots as well, which is what interpolating
        to a surface needs; read it back per tissue with :meth:`FieldResult.nodal_field`. It
        requires a recovery mode.

        ``record_rois``, a ``{name: ResolvedTarget}`` mapping of ROIs from :meth:`roi` /
        :meth:`depth_probes` / ``resolve_target``, adds each ROI's volume-weighted mean ``|E|``
        to ``result.roi_means``. The reduction runs on the device against the field the solve
        already holds, so a scalar per ROI needs no retained array. Same definition as the UQ
        path's ``record_rois``.

        Placements are solved in blocks that share a single stiffness and hierarchy read, as
        many at once as the device has memory for. No result depends on how they were grouped.

        See :meth:`iter_simulate_conductivity_uq` to stream a conductivity Monte Carlo
        instead.
        """
        # The loop lives in a separate generator so this stays a plain function: a `yield`
        # here would defer the checks below to the caller's first next(), surfacing the
        # error at the consumption site instead of where the bad argument was passed.
        sites = _sites(placements, "iter_simulate")
        recovery = validate_recovery(recovery)
        check_didt(didt)
        if nodal and recovery == "raw":
            raise ValueError(
                "nodal=True needs a recovery mode: the raw per-tetrahedron field has no nodal "
                "form. Drop recovery='raw' to take the default, or name another mode from "
                "cunibs.RECOVERY_MODES."
            )
        retain = _Retain(magnitude, vectors, potential, nodal)
        return self._iter_reduced(coil, sites, didt, retain, recovery, record_rois)

    def simulate(
        self,
        coil: Coil,
        placement: Placement | CoilPose,
        didt: float = 1e6,
        *,
        magnitude: bool = False,
        vectors: bool = False,
        potential: bool = False,
        nodal: bool = False,
        recovery: Recovery = "harmonic",
        record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
    ) -> FieldResult:
        """Solve a single placement, taking the same flags as :meth:`iter_simulate`.

        Sequences go through :meth:`iter_simulate`, which bounds peak memory by the block
        rather than by the number of placements.
        """
        if not isinstance(placement, Placement | CoilPose):
            raise TypeError(
                "simulate() takes a single Placement or CoilPose. Use "
                "Subject.iter_simulate(...) to stream a sequence, wrapping it in list() if you "
                "want them all at once."
            )
        (result,) = self.iter_simulate(
            coil,
            [placement],
            didt,
            magnitude=magnitude,
            vectors=vectors,
            potential=potential,
            nodal=nodal,
            recovery=recovery,
            record_rois=record_rois,
        )
        return result

    def _iter_uq_reduced(
        self,
        coil: Coil,
        sites: Sequence[Placement | CoilPose],
        conductivity: ConductivityUQConfig | ConductivityDraws,
        didt: float,
        moments: bool,
        sobol_maps: bool,
        record_rois: Mapping[str, ResolvedTarget],
        percentiles: tuple[float, ...],
        recovery: Recovery,
    ) -> Iterator[ConductivityUQResult]:
        """One Monte Carlo per placement, reduced inside a scratch pool and yielded outside.

        The chunk is a single placement, whose draws are the block solve's columns; the pool
        scoping is otherwise identical.
        """
        from cunibs.uq import run_conductivity_uq

        if not sites:
            return
        ctx = self.context
        draws = self._conductivity_draws(conductivity)
        pre = self._conductivity_uq_precompute(draws.tags)
        temp_pool = scratch_pool()
        with cp.cuda.using_allocator(temp_pool.malloc):
            tissues = self._needed_tissues(moments or sobol_maps, record_rois)
        op = self._recovery_operator(recovery, tissues)
        gray_matter = self._region_slice
        provenance = self._provenance(coil, seeded=False)
        host = self._host_metric_inputs if moments or sobol_maps else None

        def reduce(
            site: Placement | CoilPose, pose: CoilPose, width: int
        ) -> ConductivityUQResult:
            with library_memory_errors(), cp.cuda.using_allocator(temp_pool.malloc):
                result = run_conductivity_uq(
                    ctx,
                    pre,
                    coil,
                    site,
                    draws,
                    pose=pose,
                    didt=didt,
                    record_rois=record_rois,
                    percentiles=percentiles,
                    recovery=op,
                    tissues=tissues,
                    region=gray_matter,
                    width=width,
                    sobol_maps=sobol_maps,
                )
                maps = result.sobol_maps
                if maps is not None:
                    maps = replace(
                        maps, first=cp.asnumpy(maps.first), total=cp.asnumpy(maps.total)
                    )
                return replace(
                    result,
                    sobol_maps=maps,
                    mean_magnE=cp.asnumpy(result.mean_magnE) if moments else None,
                    std_magnE=cp.asnumpy(result.std_magnE) if moments else None,
                    cov_magnE=cp.asnumpy(result.cov_magnE) if moments else None,
                    vols=host[0] if host else None,
                    tet_tags=host[1] if host else None,
                    barycenters_mm=host[2] if host else None,
                    provenance=provenance,
                )

        # Draws solve as wide as the block kernels go, and the width halves when the device runs
        # out of memory for it. A draw's arithmetic is the same at any width and does not depend on
        # anything a failed attempt left behind, so the rerun gives the same result.
        width = _widest_block
        poses = self._poses(coil, sites)
        for site, pose in zip(sites, poses, strict=True):
            reduced = None
            while reduced is None:
                try:
                    reduced = reduce(site, pose, width)
                except MemoryError:
                    if width == 1:
                        raise
                if reduced is None:
                    # Outside the handler, whose traceback keeps the failed attempt's arrays alive.
                    width //= 2
                    self._release_free_blocks()
            yield reduced

    def iter_simulate_conductivity_uq(
        self,
        coil: Coil,
        placements: Sequence[Placement | CoilPose],
        conductivity: ConductivityUQConfig | ConductivityDraws | None = None,
        didt: float = 1e6,
        *,
        moments: bool = False,
        sobol_maps: bool = False,
        record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
        percentiles: Sequence[float] = (99.9,),
        recovery: Recovery = "harmonic",
    ) -> Iterator[ConductivityUQResult]:
        """Stream a conductivity Monte Carlo per placement, in the order given.

        ``conductivity`` is a :class:`~cunibs.uq.ConductivityUQConfig`, draws supplied as a
        :class:`~cunibs.uq.ConductivityDraws`, or ``None`` for ``ConductivityUQConfig()``, which
        draws from :data:`~cunibs.uq.SATURNINO_2019`. Every placement solves the same draws.
        :class:`~cunibs.uq.ConductivityUQResult` reports statistics of ``|E|`` over the draws
        instead of the field :meth:`iter_simulate` returns.

        ``moments=True`` also keeps the per-tetrahedron ``mean``/``std``/``cov`` arrays.
        The three come as a set, since any two determine the third.

        ``sobol_maps=True`` also returns each tissue's first-order and total Sobol index of
        ``|E|`` in every tetrahedron (``result.sobol_maps``): which conductivity the field's
        uncertainty comes from, and where. It needs draws from a configuration and at least
        three per term of its expansion, 102 for six tissues.

        Every result carries, per draw, the gray-matter ``percentiles`` of ``|E|``, the focality
        volume and its centre of gravity. ``record_rois``, a ``{name: ResolvedTarget}`` mapping of
        ROIs from :meth:`roi` / ``resolve_target``, adds each draw's volume-weighted mean ``|E|``
        per ROI (``result.roi_samples[name]``).

        ``recovery`` takes the same values as :meth:`iter_simulate` and is applied to every
        draw before any statistic is taken, so the moment arrays and the per-draw scalars all
        describe the same field. There is no ``nodal`` flag: a result holds moments over draws
        rather than a field. Use :meth:`simulate` for a nodal field.
        """
        # The loop lives in a separate generator so this stays a plain function: a `yield`
        # here would defer the check below to the caller's first next(), surfacing the error
        # at the consumption site instead of where the bad argument was passed.
        from cunibs.uq import ConductivityDraws, ConductivityUQConfig
        from cunibs.uq.result import check_output_names
        from cunibs.uq.run import check_percentiles

        sites = _sites(placements, "iter_simulate_conductivity_uq")
        if conductivity is None:
            conductivity = ConductivityUQConfig()
        if not isinstance(conductivity, ConductivityUQConfig | ConductivityDraws):
            raise TypeError(
                "conductivity must be a uq.ConductivityUQConfig, a uq.ConductivityDraws or None, "
                f"got {type(conductivity).__name__}."
            )
        recovery = validate_recovery(recovery)
        check_didt(didt)
        check_output_names(record_rois)
        percentiles = check_percentiles(percentiles)
        return self._iter_uq_reduced(
            coil,
            sites,
            conductivity,
            didt,
            moments,
            sobol_maps,
            record_rois,
            percentiles,
            recovery,
        )

    def simulate_conductivity_uq(
        self,
        coil: Coil,
        placement: Placement | CoilPose,
        conductivity: ConductivityUQConfig | ConductivityDraws | None = None,
        didt: float = 1e6,
        *,
        moments: bool = False,
        sobol_maps: bool = False,
        record_rois: Mapping[str, ResolvedTarget] = NO_ROIS,
        percentiles: Sequence[float] = (99.9,),
        recovery: Recovery = "harmonic",
    ) -> ConductivityUQResult:
        """Run a conductivity Monte Carlo for a single placement.

        Takes the same options as :meth:`iter_simulate_conductivity_uq`; sequences go
        through that method, which holds only one placement's moments at a time.
        """
        if not isinstance(placement, Placement | CoilPose):
            raise TypeError(
                "simulate_conductivity_uq() takes a single Placement or CoilPose. Use "
                "Subject.iter_simulate_conductivity_uq(...) to stream a sequence, "
                "wrapping it in list() if you want them all at once."
            )
        (result,) = self.iter_simulate_conductivity_uq(
            coil,
            [placement],
            conductivity,
            didt,
            moments=moments,
            sobol_maps=sobol_maps,
            record_rois=record_rois,
            percentiles=percentiles,
            recovery=recovery,
        )
        return result


@dataclass(eq=False)
class FieldResult:
    """Metrics for one placement, plus whichever full-volume arrays were retained.

    ``summary`` holds the gray-matter metrics, and is ``None`` on a mesh with no gray matter.
    ``magnE``, ``E`` and ``v`` are ``None`` unless the run asked for them with ``magnitude=``,
    ``vectors=`` or ``potential=``. All arrays are NumPy: ``magnE`` and ``E`` in V/m, ``v`` in V
    and ``vols`` in m³.

    ``vols``, ``tet_tags`` and ``barycenters_mm`` accompany ``magnE``, since they are what the
    on-demand metrics need. Results from one subject share them, so they are read-only.

    ``recovery`` records which post-processing produced ``E``/``magnE``/``summary``. It is
    provenance, not a switch: a result carries one field, not several.

    ``iterations`` and ``relative_residual`` are this placement's own linear solve, not its
    block's: in a k-RHS solve every column freezes at its own residual.

    ``placement`` is what the run was asked to solve, and ``pose`` the coil pose it solved, with
    its clearance and tilt when it was placed at a site; ``transform`` is that pose's matrix.

    ``provenance`` records what produced the result, so a saved file can be tied back to its
    inputs: cuNIBS and dependency versions, the GPU, and the identity of the mesh and coil. It is
    ``None`` on a result loaded from a file that carries none.

    Two results compare equal only if they are the same object; compare their fields instead.

    ``roi_means`` is the volume-weighted mean ``|E|`` over each ROI the run named in
    ``record_rois``, and is ``None`` when it named none. It describes the same recovered field as
    ``summary``.

    ``E_slots`` and the arrays that map it back to the mesh are present only when the run
    passed ``nodal=True``. A *slot* is whatever the recovery fitted a patch around: a plain
    node for ``"spr_global"``, a (node, tissue) pair for the tissue-restricted modes, where the
    field is genuinely two-valued at a boundary. ``slot_node`` gives each slot's node and
    ``slot_tag`` its tissue, or ``None`` when slots are nodes. Prefer :meth:`nodal_field`,
    which resolves all of that.
    """

    summary: metrics.FieldMetrics | None
    magnE: npt.NDArray[np.float32] | None
    E: npt.NDArray[np.float32] | None
    v: npt.NDArray[np.float64] | None
    transform: npt.NDArray[np.float64]
    placement: Placement | CoilPose
    coil_name: str
    didt: float
    vols: npt.NDArray[np.float32] | None
    tet_tags: npt.NDArray[np.int32] | None
    barycenters_mm: npt.NDArray[np.float64] | None
    recovery: Recovery = "raw"
    roi_means: dict[str, float] | None = None
    iterations: int | None = None
    relative_residual: float | None = None
    provenance: dict[str, Any] | None = None
    n_nodes: int | None = None
    E_slots: npt.NDArray[np.float32] | None = None
    slot_node: npt.NDArray[np.int32] | None = None
    slot_tag: npt.NDArray[np.int32] | None = None
    tet_nodes: npt.NDArray[np.int32] | None = None
    pose: CoilPose | None = None
    _summaries: dict[str, metrics.FieldMetrics] = field(
        default_factory=dict, init=False, repr=False
    )

    def nodal_field(self, region: metrics.Region = DEFAULT_REGION) -> npt.NDArray[np.float32]:
        """The recovered field at the mesh nodes, on ``region``'s side of any boundary.

        Returns ``(n_nodes, 3)`` with NaN at every node ``region`` does not reach, which is the
        form an interpolation onto a cortical surface consumes.

        For the tissue-restricted modes the recovered field lives on (node, tissue) slots
        because ``E`` really is two-valued at a conductivity jump, and this picks ``region``'s
        value. ``region="all"`` is rejected for those: a boundary node has no single value to
        report, and silently choosing one of the two would be a quiet wrong answer.
        """
        if self.E_slots is None or self.slot_node is None or self.n_nodes is None:
            raise ValueError(
                "nodal_field needs the recovered nodal field, which this result did not "
                "retain. Re-run with nodal=True."
            )
        if self.slot_tag is not None and region == "all":
            raise ValueError(
                f"nodal_field(region='all') is ambiguous for recovery={self.recovery!r}: its "
                "field is two-valued at a tissue boundary, so a node there has one value per "
                "tissue. Name a tissue label instead."
            )
        keep: npt.NDArray[np.bool_] | slice
        if self.slot_tag is not None:
            keep = self.slot_tag == metrics.region_tag(region)
        elif region == "all":
            keep = slice(None)
        else:
            if self.tet_nodes is None or self.tet_tags is None:
                raise ValueError(
                    "nodal_field for a specific region needs the mesh connectivity, which this "
                    "result did not retain. Re-run with nodal=True."
                )
            touched = np.zeros(self.n_nodes, dtype=bool)
            touched[self.tet_nodes[metrics.region_mask(self.tet_tags, region)]] = True
            keep = touched[self.slot_node]
        out = np.full((self.n_nodes, 3), np.nan, dtype=np.float32)
        out[self.slot_node[keep]] = self.E_slots[keep]
        return out

    def _require_magnitude(self, what: str) -> npt.NDArray[np.float32]:
        if self.magnE is None:
            raise ValueError(
                f"{what} needs the per-element |E|, which this result did not retain. "
                "Re-run with magnitude=True."
            )
        return self.magnE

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

        ``summary`` already carries the default fractions; any other one needs ``magnE``,
        so the run has to have passed ``magnitude=True``.
        """
        key = f"{frac:g}"
        summary = self.summary_for(region)
        if key in summary["focality_m3"]:
            return summary["focality_m3"][key]
        magnE = self._require_magnitude(f"focality at frac={key}")
        assert self.vols is not None and self.tet_tags is not None
        mask = metrics.region_mask(self.tet_tags, region)
        return metrics.focality(magnE, self.vols, mask, frac)

    def summary_for(self, region: metrics.Region) -> metrics.FieldMetrics:
        """Metrics for a tissue region, cached.

        ``summary``'s own region is free; any other needs ``magnE``, so the run has to have
        passed ``magnitude=True``. A region the mesh does not hold raises ``ValueError``.
        """
        if self.summary is not None and region == self.summary["region"]:
            return self.summary
        if region not in self._summaries:
            magnE = self._require_magnitude(f"metrics for region {region!r}")
            assert self.vols is not None and self.barycenters_mm is not None
            assert self.tet_tags is not None
            self._summaries[region] = metrics.compute_metrics(
                magnE, self.vols, self.barycenters_mm, self.tet_tags, region=region
            )
        return self._summaries[region]

    def save(self, path: str | Path) -> None:
        """Write the result to a self-contained HDF5 file.

        Arrays the run did not retain are absent from the file and load back as ``None``.
        """
        with h5py.File(Path(path), "w") as h5f:
            for name in (
                "magnE",
                "E",
                "v",
                "vols",
                "tet_tags",
                "barycenters_mm",
                "E_slots",
                "slot_node",
                "slot_tag",
                "tet_nodes",
            ):
                arr = getattr(self, name)
                if arr is None:
                    continue
                h5f.create_dataset(name, data=arr, compression="gzip")
            h5f.create_dataset("transform", data=self.transform)
            if self.summary is not None:
                write_metrics(h5f.create_group("summary"), self.summary)
            h5f.attrs["format_version"] = _FORMAT_VERSION
            h5f.attrs["recovery"] = self.recovery
            if self.n_nodes is not None:
                h5f.attrs["n_nodes"] = self.n_nodes
            h5f.attrs["coil_name"] = self.coil_name
            h5f.attrs["didt"] = self.didt
            write_request(h5f, self.placement)
            if self.pose is not None and self.pose.clearance_mm is not None:
                h5f.attrs["pose_clearance_mm"] = self.pose.clearance_mm
                if self.pose.tilt_deg is not None:
                    h5f.attrs["pose_tilt_deg"] = self.pose.tilt_deg
            if self.iterations is not None:
                h5f.attrs["iterations"] = self.iterations
            if self.relative_residual is not None:
                h5f.attrs["relative_residual"] = self.relative_residual
            if self.provenance is not None:
                write_provenance(h5f, self.provenance)
            if self.roi_means is not None:
                grp = h5f.create_group("roi_means")
                for name, value in self.roi_means.items():
                    grp.attrs[name] = float(value)

    @classmethod
    def load(cls, path: str | Path) -> FieldResult:
        """Read a saved result into NumPy arrays."""
        with corrupt_as_value_error(path), h5py.File(Path(path), "r") as h5f:
            check_format_version(h5f, path, _FORMAT_VERSION)
            check_same_length(h5f, path, ("magnE", "E", "vols", "tet_tags", "barycenters_mm"))
            request = read_request(h5f)
            transform = np.asarray(h5f["transform"])
            pose = (
                CoilPose._placed(
                    transform,
                    float(h5f.attrs["pose_clearance_mm"]),
                    float(h5f.attrs["pose_tilt_deg"]) if "pose_tilt_deg" in h5f.attrs else None,
                    request if isinstance(request, Placement) else None,
                )
                if "pose_clearance_mm" in h5f.attrs
                else CoilPose(transform)
            )
            return cls(
                summary=read_metrics(h5f["summary"]) if "summary" in h5f else None,
                magnE=opt_array(h5f, "magnE"),
                E=opt_array(h5f, "E"),
                v=opt_array(h5f, "v"),
                transform=transform,
                placement=request,
                pose=pose,
                coil_name=str(h5f.attrs["coil_name"]),
                didt=float(h5f.attrs["didt"]),
                vols=opt_array(h5f, "vols"),
                tet_tags=opt_array(h5f, "tet_tags"),
                barycenters_mm=opt_array(h5f, "barycenters_mm"),
                recovery=cast("Recovery", str(h5f.attrs.get("recovery", "raw"))),
                iterations=int(h5f.attrs["iterations"]) if "iterations" in h5f.attrs else None,
                relative_residual=(
                    float(h5f.attrs["relative_residual"])
                    if "relative_residual" in h5f.attrs
                    else None
                ),
                provenance=read_provenance(h5f),
                roi_means=(
                    {k: float(v) for k, v in h5f["roi_means"].attrs.items()}
                    if "roi_means" in h5f
                    else None
                ),
                n_nodes=int(h5f.attrs["n_nodes"]) if "n_nodes" in h5f.attrs else None,
                E_slots=opt_array(h5f, "E_slots"),
                slot_node=opt_array(h5f, "slot_node"),
                slot_tag=opt_array(h5f, "slot_tag"),
                tet_nodes=opt_array(h5f, "tet_nodes"),
            )
