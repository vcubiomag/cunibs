"""Run TMS simulations on one subject."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from functools import cache, partial
from importlib.metadata import version
from operator import methodcaller
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, overload

import cupy as cp
import h5py
import numpy as np
import numpy.typing as npt

from cunibs import metrics
from cunibs._common import NO_ROIS, as_point, check_didt, shared_on_host
from cunibs._memory import (
    WidestFit,
    release_free_blocks,
    release_scratch,
    scratch_pool,
    unpooled,
)
from cunibs._morton import spatial_order
from cunibs.adm.target import ResolvedTarget, RoiSet, Target, resolve_target
from cunibs.fem import (
    MAX_BLOCK,
    Recovery,
    RecoveryOperator,
    SolverContext,
    build_context,
    ensure_recovery,
    ensure_sweep_basis,
    solve_placements_block,
    validate_recovery,
)
from cunibs.head.eeg import DEFAULT_CAP, EEG_POSITIONS_DIR, read_cap, read_fiducials
from cunibs.mesh import HeadMesh, stored_caps
from cunibs.placement.clearance import pose_clearances, seat_poses, warn_if_intersecting
from cunibs.placement.pose import (
    DEFAULT_CLEARANCE_MM,
    DEFAULT_MAX_TILT_DEG,
    CoilPose,
    Placement,
)
from cunibs.placement.rest import place_sites
from cunibs.placement.search import search_contact
from cunibs.results import FieldResult
from cunibs.uq import (
    ConductivityDraws,
    ConductivityUQConfig,
    build_conductivity_uq_precompute,
    run_conductivity_uq,
)
from cunibs.uq.result import check_outputs

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
    from typing import Self

    from cunibs._transfer import AsyncCopier
    from cunibs.coil import Coil
    from cunibs.placement.search import TargetedPlacement
    from cunibs.uq import ConductivityUQPrecompute, ConductivityUQResult

# The arrays a run can keep of each field, by the name a solve and a result give them.
type _FieldArray = Literal["magnE", "E", "v", "E_slots"]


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
    """
    runtime = cp.cuda.runtime
    props = runtime.getDeviceProperties(runtime.getDevice())
    return {
        "software": "cuNIBS",
        "softwareVersion": version("cunibs"),
        "softwareDependencies": "; ".join(
            [
                f"numpy-{version('numpy')}",
                f"h5py-{version('h5py')}",
                f"cupy-{cp.__version__}",
                f"cuda-runtime-{runtime.runtimeGetVersion()}",
                f"cuda-driver-{runtime.driverGetVersion()}",
            ]
        ),
        "machine": f"{props['name'].decode()}; sm_{props['major']}{props['minor']}",
    }


def _checked[T](items: Iterable[T], method: str, *kinds: type[T]) -> list[T]:
    """``items`` as a list, each of one of ``kinds``."""
    checked = list(items) if isinstance(items, Iterable) else [items]
    for item in checked:
        if not isinstance(item, kinds):
            names = ", a ".join(kind.__name__ for kind in kinds)
            raise TypeError(
                f"{method}() takes a {names} or a sequence of them, got {type(item).__name__}."
            )
    return checked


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
    name = (DEFAULT_CAP if cap is None else cap).removesuffix(".csv")
    if h5py.is_hdf5(path):
        source, present = path, name in stored_caps(path)
    else:
        source = path.parent / EEG_POSITIONS_DIR / f"{name}.csv"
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
        self._file_order: tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]] | None = None
        self._conductivity_uq_pre: dict[tuple[int, ...], ConductivityUQPrecompute] = {}
        self._copier: AsyncCopier | None = None
        # Guards every lazy field above: under the free-threaded build two threads sharing a
        # subject would otherwise each build a solver context, and free() could clear one out
        # from under a reader mid-sweep. Reentrant because the builds go through `context`.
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
        return cls(HeadMesh.load(mesh_file), electrodes=electrodes, fiducials=fiducials)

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
        sites = _checked([site] if single else site, "place", Placement)
        poses = self._place(coil, sites)
        return poses[0] if single else poses

    def _place(self, coil: Coil, sites: Sequence[Placement]) -> list[CoilPose]:
        if not sites:
            return []
        return place_sites(self.context, coil, sites, self._electrodes, self._fiducials)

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
        single = isinstance(pose, CoilPose)
        poses = _checked([pose] if single else pose, "seat", CoilPose)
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
        scalp lies above the casing along the coil's own axis, by that far: the casing enters
        the head, or the pose's z axis points out of the head instead of into it. A coil without
        a casing is measured at its dipoles.
        """
        single = isinstance(pose, CoilPose)
        poses = _checked([pose] if single else pose, "clearance", CoilPose)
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
        radius_mm: float = 80.0,
        max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
        didt: float = 1e6,
        n_headings: int = 12,
        population: int = 128,
        seed: int = 0,
    ) -> TargetedPlacement:
        """The pose resting on the scalp that induces the strongest field at ``target``.

        ``target`` is a :class:`~cunibs.Target`, a resolved one, or a point in mm (the magnitude
        of the field at the nearest gray-matter element). The search ranges over coil positions
        whose hotspot lies within ``radius_mm`` of the scalp point nearest the target, every
        handle angle, and tilts within ``max_tilt_deg`` of the scalp normal, with the coil
        resting ``clearance_mm`` from the scalp. Every pose it can return rests on the head, so
        none intersects it, and has scalp under the coil's centre; ``ValueError`` is raised when
        the window holds none.

        The objective is linear in the field, so one adjoint solve scores every pose by
        reciprocity, and the best is scored exactly. The search is ``n_headings`` CMA-ES runs of
        ``population`` poses a generation, started from evenly spaced handle headings; the
        result's ``n_agree`` counts those that reached the returned pose's score. ``seed`` picks
        their random draws, so another seed tests a result. Pass the result's ``pose`` to
        :meth:`simulate` for the full field.
        """
        if not isinstance(target, Target | ResolvedTarget):
            target = Target(target)
        return search_contact(
            self.context,
            coil,
            target,
            clearance_mm=clearance_mm,
            radius_mm=radius_mm,
            max_tilt_deg=max_tilt_deg,
            didt=didt,
            n_headings=n_headings,
            population=population,
            seed=seed,
        )

    def _poses(self, coil: Coil, sites: Sequence[Placement | CoilPose]) -> list[CoilPose]:
        """Each request's pose: sites placed at rest, and poses as given, after one check of
        every pose not placed for this coil, which warns when any puts the casing on or in the
        scalp.

        Callers run it on their own allocator, not the scratch pool: placement caches a coil's
        contact points and the scalp's bins on the device, which the scratch pool must not hold
        past a call."""
        placed = iter(self._place(coil, [s for s in sites if isinstance(s, Placement)]))
        poses = [s if isinstance(s, CoilPose) else next(placed) for s in sites]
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
            self._file_order = None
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

    def _build[T](self, build: Callable[[], T]) -> T:
        """Run a build of cached state, giving each array it keeps its own allocation.

        Its temporaries come from the build's own arena (see :mod:`cunibs._memory`). A build that
        runs out of memory is retried once after :func:`release_free_blocks`. Callers hold the
        subject's lock.
        """
        with cp.cuda.using_allocator(unpooled):
            try:
                return _published(build())
            except MemoryError:
                pass
            # Outside the handler, whose traceback keeps the failed attempt's arrays alive.
            release_free_blocks()
            return _published(build())

    @property
    def mesh(self) -> HeadMesh:
        """The mesh in the order every result array is indexed by.

        :func:`~cunibs.fem.build_context` lays the loaded mesh out along a Morton curve, so this
        is a reordering of the file's nodes and tetrahedra rather than the arrays
        :meth:`HeadMesh.load <cunibs.HeadMesh.load>` returned. Reading it builds the solver
        context and copies its mesh to the host.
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
                    self._file_order = shared_on_host(node_perm), shared_on_host(tet_perm)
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
        with cp.cuda.using_allocator(scratch_pool().malloc):
            mesh_tags = cp.asnumpy(cp.unique(self.context.tet_tags)).tolist()
        if isinstance(conductivity, ConductivityUQConfig):
            return conductivity.draw(mesh_tags)
        return conductivity.on_mesh(mesh_tags)

    def _conductivity_uq_precompute(self, tags: tuple[int, ...]) -> ConductivityUQPrecompute:
        """Build (and cache) the per-tissue stiffness components for the tissues ``tags``.

        Cached by the set of varying tissues, so repeated UQ runs on the same subject reuse them.
        """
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
        provenance = {
            **_environment(),
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S %Z"),
            "mesh_content_hash": self._mesh.content_hash,
            "mesh_n_nodes": self._mesh.n_nodes,
            "mesh_n_tets": self._mesh.n_tets,
            "coil_n_dipoles": coil.n_dipoles,
            "solver_tolerance": float(self.context.solver.tolerance),
        }
        basis = self.context.sweep_basis
        if seeded and basis is not None:
            provenance["sweep_basis_coil"] = basis.coil_name
            provenance["sweep_basis_size"] = basis.requested_size
        return provenance

    def _recovery_operator(
        self, recovery: Recovery, record_rois: Mapping[str, ResolvedTarget], *, whole: bool
    ) -> RecoveryOperator | None:
        """``recovery``'s operator for a call that reads its field in the ``whole`` mesh, or only
        in its summary region and ``record_rois``, which spares it the rest of the head.

        Built here rather than inside a solve so that the build is serialised against other
        threads sharing this subject, and so that it is built as cached state, since the operator
        outlives the call that first asked for it.
        """
        if recovery == "raw":
            return None
        ctx = self.context
        tissues = None
        if not whole:
            with cp.cuda.using_allocator(scratch_pool().malloc):
                tissues = ctx.tissues_read(record_rois.values())
            if not tissues:
                # A call that reads no element has no field to recover.
                return None
        with self._lock:
            return self._build(lambda: ensure_recovery(ctx, recovery, tissues))

    def _iter_reduced(
        self,
        coil: Coil,
        sites: Sequence[Placement | CoilPose],
        didt: float,
        keep: Collection[_FieldArray],
        recovery: Recovery,
        record_rois: Mapping[str, ResolvedTarget],
    ) -> Iterator[FieldResult]:
        """Solve ``sites`` in blocks, each of which reads the matrix and the hierarchy once.

        A block runs on the scratch pool, whose memory every later one reuses, and its results are
        yielded off it: control passes to caller code between blocks, whose allocations must not
        land in our pool.
        """
        if not sites:
            return
        ctx = self.context
        # Every site placed and every pose checked before any result is yielded, so a bad site
        # raises and an intersecting pose warns before the first solve.
        poses = self._poses(coil, sites)
        transforms = np.stack([p.matrix for p in poses])
        with cp.cuda.using_allocator(scratch_pool().malloc):
            rois = RoiSet(record_rois, int(ctx.tet_nodes.shape[0]))
            dipoles = cp.asarray(coil.positions_m), cp.asarray(coil.moments)
        op = self._recovery_operator(recovery, record_rois, whole=any(k != "v" for k in keep))
        provenance = self._provenance(coil)
        gray_matter = ctx.gray_matter
        # The arrays every result shares. A region's nodes are found through its elements.
        shared: dict[str, npt.NDArray[Any]] = {}
        if "magnE" in keep or "E_slots" in keep:
            shared |= ctx.host_elements
        if "E_slots" in keep and op is not None:
            shared |= op.host_slots

        def solve(start: int, width: int) -> list[FieldResult]:
            """The block from ``start``, with the arrays to keep still on the device."""
            at = slice(start, start + width)
            outs = solve_placements_block(
                ctx,
                *dipoles,
                transforms[at],
                didt,
                recovery=op,
                vectors="E" in keep,
                potential="v" in keep,
            )
            fields = [out["magnE"] for out in outs]
            summaries = [{} for _ in fields]
            if not gray_matter.empty:
                summaries = [{gray_matter.region: m} for m in gray_matter.summarize(fields)]
            means = cp.asnumpy(rois.means(fields)).tolist()
            return [
                FieldResult(
                    placement=site,
                    pose=pose,
                    coil_name=coil.name,
                    didt=didt,
                    recovery=recovery,
                    summaries=summary,
                    arrays={**shared, **{name: out[name] for name in keep}},
                    provenance=dict(provenance),
                    iterations=out["iterations"],
                    relative_residual=out["relative_residual"],
                    n_nodes=ctx.n_nodes,
                    roi_means=dict(zip(rois.names, row, strict=True)),
                )
                for site, pose, out, summary, row in zip(
                    sites[at], poses[at], outs, summaries, means, strict=True
                )
            ]

        def replace(block: list[FieldResult], move: Callable[[Any], Any]) -> None:
            for result in block:
                for name in keep:
                    result.arrays[name] = move(result.arrays[name])

        blocks = WidestFit(MAX_BLOCK)
        # With arrays to keep and more than one block, a block's copies to the host run while the
        # next one computes, so its results are yielded one block late.
        copier = self._async_copier() if keep and len(sites) > MAX_BLOCK else None
        land = methodcaller("wait")
        late: list[FieldResult] = []
        start = 0
        try:
            while start < len(sites):
                block = blocks.run(partial(solve, start))
                start += len(block)
                if copier is None:
                    replace(block, cp.asnumpy)
                else:
                    replace(block, copier.copy)
                    block, late = late, block
                    replace(block, land)
                yield from block
                # Neither the caller nor the next block needs them here.
                del block
            replace(late, land)
            yield from late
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
        arrays to keep as well. They default to off because they are what makes a result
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
        sites = _checked(placements, "iter_simulate", Placement, CoilPose)
        recovery = validate_recovery(recovery)
        check_didt(didt)
        if nodal and recovery == "raw":
            raise ValueError(
                "nodal=True needs a recovery mode: the raw per-tetrahedron field has no nodal "
                "form. Drop recovery='raw' to take the default, or name another mode from "
                "cunibs.RECOVERY_MODES."
            )
        wanted: dict[_FieldArray, bool] = {
            "magnE": magnitude,
            "E": vectors,
            "v": potential,
            "E_slots": nodal,
        }
        keep = [name for name, keeping in wanted.items() if keeping]
        return self._iter_reduced(coil, sites, didt, keep, recovery, record_rois)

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
        percentiles: Sequence[float],
        recovery: Recovery,
    ) -> Iterator[ConductivityUQResult]:
        """One Monte Carlo per placement, whose draws solve in blocks as wide as the device has
        memory for."""
        if not sites:
            return
        draws = self._conductivity_draws(conductivity)
        pre = self._conductivity_uq_precompute(draws.tags)
        op = self._recovery_operator(recovery, record_rois, whole=moments or sobol_maps)
        provenance = self._provenance(coil, seeded=False)

        def solve(
            site: Placement | CoilPose, pose: CoilPose, width: int
        ) -> ConductivityUQResult:
            return run_conductivity_uq(
                pre,
                coil,
                site,
                draws,
                pose=pose,
                didt=didt,
                record_rois=record_rois,
                percentiles=percentiles,
                recovery=op,
                width=width,
                moments=moments,
                sobol_maps=sobol_maps,
                provenance=provenance,
            )

        blocks = WidestFit(MAX_BLOCK)
        for site, pose in zip(sites, self._poses(coil, sites), strict=True):
            yield blocks.run(partial(solve, site, pose))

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
        percentiles: Sequence[float] = metrics.DEFAULT_PERCENTILES,
        recovery: Recovery = "harmonic",
    ) -> Iterator[ConductivityUQResult]:
        """Stream a conductivity Monte Carlo per placement, in the order given.

        ``conductivity`` is a :class:`~cunibs.uq.ConductivityUQConfig`, draws supplied as a
        :class:`~cunibs.uq.ConductivityDraws`, or ``None`` for ``ConductivityUQConfig()``, which
        draws from :data:`~cunibs.uq.SATURNINO_2019`. Every placement solves the same draws.
        :class:`~cunibs.uq.ConductivityUQResult` reports statistics of ``|E|`` over the draws
        instead of the field :meth:`iter_simulate` returns.

        ``moments=True`` also keeps the mean and standard deviation of ``|E|`` in every
        tetrahedron.

        ``sobol_maps=True`` also keeps each tissue's first-order and total Sobol index of
        ``|E|`` in every tetrahedron (``result.sobol_maps``): which conductivity the field's
        uncertainty comes from, and where. It needs draws from a configuration and at least
        three per term of its expansion, 102 for six tissues.

        Every result carries, per draw, the gray-matter ``percentiles`` of ``|E|``, the focality
        volume and its centre of gravity. ``record_rois``, a ``{name: ResolvedTarget}`` mapping of
        ROIs from :meth:`roi` / ``resolve_target``, adds each draw's volume-weighted mean ``|E|``
        per ROI. ``result.samples`` holds all of them by name.

        ``recovery`` takes the same values as :meth:`iter_simulate` and is applied to every
        draw before any statistic is taken, so the moment arrays and the per-draw scalars all
        describe the same field. There is no ``nodal`` flag: a result holds moments over draws
        rather than a field. Use :meth:`simulate` for a nodal field.
        """
        # The loop lives in a separate generator so this stays a plain function: a `yield`
        # here would defer the check below to the caller's first next(), surfacing the error
        # at the consumption site instead of where the bad argument was passed.
        sites = _checked(placements, "iter_simulate_conductivity_uq", Placement, CoilPose)
        if conductivity is None:
            conductivity = ConductivityUQConfig()
        if not isinstance(conductivity, ConductivityUQConfig | ConductivityDraws):
            raise TypeError(
                "conductivity must be a uq.ConductivityUQConfig, a uq.ConductivityDraws or None, "
                f"got {type(conductivity).__name__}."
            )
        recovery = validate_recovery(recovery)
        check_didt(didt)
        check_outputs(percentiles, record_rois)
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
        percentiles: Sequence[float] = metrics.DEFAULT_PERCENTILES,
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
