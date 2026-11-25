"""Solver design choices that need a different build, each priced against the shipped build.

Backs the precision, deflation, CG-precision and ordering rows of the ablation table in the cuNIBS
paper. Each variant is this commit's source with patches from ``benchmarks/patches`` applied:

- ``level_fp32``: the AMG level operators stored in fp32 instead of fp16, which makes the whole
  hierarchy single precision, since its transfers, scalings and coarse inverse already are.
- ``level_fp16_unscaled``: fp16 level operators without the per-row scaling.
- ``no_deflation``: the constant mode left undeflated, which is plain PCG from a zero start.
- ``cg_fp64``: the CG vectors r, p and Ap in fp64 and the operator applied as the plain fp64
  product, with r rounded to fp32 for the V-cycle as the shipped build does. Without the fp32
  recurrence's floor there are no stages: the true residual is checked once, at the tolerance.
- ``file_order``: the mesh solved in its file order rather than along a Morton curve. The 16-bit
  offsets still apply; a column out of their reach takes two slots.

Every arm, the shipped one included, is built from this commit into an environment of its own,
holding the same packages as the environment running this benchmark, and kept under
``<out>/.variants`` keyed by the source, its patches and that package set, so no arm depends on how
the running environment was installed. Every arm is measured by the same child process on the
reference head-target pair: iterations, the device memory the retained context holds, a placement
alone, a placement in a block of eight, and the field. Fields are returned in the file's element
order, so a reordered build compares element for element, as the RDM in gray matter from the
shipped field.

Iterations do not depend on the card, so iterations and the ROI mean field are also recorded at
every subject and target of the dataset (the reference subject alone with ``--quick``), which
prices each variant across a cohort on any GPU.

Builds compile with nvcc from the environment, so set the host compiler and ``TMPDIR`` there as a
normal build needs them. ``CMAKE_CUDA_ARCHITECTURES`` defaults to the local card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from benchmarks import _data, _fields, _measure, _run

PATCHES = Path(__file__).with_name("patches")
VARIANTS = {
    "shipped": (),
    "level_fp32": ("level_fp32",),
    "level_fp16_unscaled": ("level_fp16_unscaled",),
    "no_deflation": ("no_deflation",),
    "cg_fp64": ("cg_fp64",),
    "file_order": ("file_order",),
}
WIDTH = 8


def _git(*args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(_run.REPO), *args], check=True, **kw)


def _requirements() -> str:
    """The running environment's packages, pinned, without cunibs itself."""
    uv = shutil.which("uv") or "uv"
    frozen = subprocess.run(
        [uv, "pip", "freeze", "--python", sys.executable, "--exclude-editable"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return "".join(
        line + "\n" for line in frozen.splitlines() if line and not line.startswith("cunibs")
    )


def _build(patches: tuple[str, ...], root: Path) -> str:
    """The Python of an environment holding cunibs built from HEAD with ``patches`` applied."""
    tree = _git("rev-parse", "HEAD^{tree}", capture_output=True, text=True).stdout.strip()
    requirements = _requirements()
    key = hashlib.sha256(tree.encode())
    for name in patches:
        key.update((PATCHES / f"{name}.patch").read_bytes())
    key.update(requirements.encode())
    key.update(sys.version.encode())
    home = (root / f"{'+'.join(patches) or 'shipped'}-{key.hexdigest()[:12]}").resolve()
    python = home / "venv" / "bin" / "python"
    if (home / "built").exists():
        return str(python)

    shutil.rmtree(home, ignore_errors=True)
    src = home / "src"
    src.mkdir(parents=True)
    with tempfile.TemporaryFile() as archive:
        _git("archive", "HEAD", stdout=archive)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(src, filter="data")
    # The tree sits inside the results directory, which may be inside this repository. Found from
    # there, git apply would skip every path outside the tree and still succeed, so discovery
    # stops at the tree and a reverse check confirms each patch is in.
    no_repo = os.environ | {"GIT_CEILING_DIRECTORIES": str(home)}
    for name in patches:
        patch = str(PATCHES / f"{name}.patch")
        subprocess.run(["git", "apply", patch], cwd=src, env=no_repo, check=True)
        subprocess.run(
            ["git", "apply", "--check", "--reverse", patch], cwd=src, env=no_repo, check=True
        )
    uv = shutil.which("uv") or "uv"
    # The running environment's exact set, not a fresh resolve, so every arm runs on the shipped
    # build's CuPy and NVRTC.
    (home / "requirements.txt").write_text(requirements)
    subprocess.run([uv, "venv", "--python", sys.executable, str(home / "venv")], check=True)
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), "-r", str(home / "requirements.txt")],
        check=True,
    )
    # uv keys a local build by its path and pyproject, both of which repeat between variants.
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), "--no-deps", "--no-cache", str(src)],
        check=True,
    )
    (home / "built").touch()
    return str(python)


def _child(python: str, ctx: _run.Context, out: Path) -> dict:
    args = [
        python,
        "-m",
        "benchmarks.solver_variants",
        "--data",
        str(ctx.data.root),
        "--device",
        str(ctx.device),
        "--out",
        str(out),
    ]
    subprocess.run(args + (["--quick"] if ctx.quick else []), cwd=_run.REPO, check=True)
    return json.loads(out.with_suffix(".json").read_text())


def run(ctx: _run.Context) -> dict:
    from cunibs.mesh import load_mesh

    root = ctx.out / ".variants"
    variants = {}
    fields = {}
    for name, patches in VARIANTS.items():
        python = _build(patches, root)
        out = ctx.artifact(f"solver_variants_{name}.npz")
        variants[name] = _child(python, ctx, out)
        with np.load(out) as f:
            fields[name] = f["E"]
        print(f"{name}: {variants[name]['iterations']} iterations", flush=True)

    pairs = sorted(variants["shipped"]["cohort"])

    mesh = load_mesh(ctx.data.mesh(ctx.data.reference_subject))
    gm = np.asarray(mesh.tet_tags) == _data.GRAY_MATTER
    w = _fields.tet_volumes(np.asarray(mesh.nodes_mm), np.asarray(mesh.tet_nodes))[gm]
    shipped = variants["shipped"]
    for name, v in variants.items():
        v["rdm"] = _fields.compare(fields[name][gm], fields["shipped"][gm], w)["rdm"]
        v["relative"] = {
            "iterations": v["iterations"] / shipped["iterations"] - 1,
            "ms": v["ms"]["median"] / shipped["ms"]["median"] - 1,
            "block_ms_per_placement": v["block_ms_per_placement"]
            / shipped["block_ms_per_placement"]
            - 1,
            "context_mib": v["context_mib"] / shipped["context_mib"] - 1,
        }
        ours = np.array([v["cohort"][k]["iterations"] for k in pairs])
        ref = np.array([shipped["cohort"][k]["iterations"] for k in pairs])
        roi = np.array([v["cohort"][k]["roi_mean"] for k in pairs])
        roi_ref = np.array([shipped["cohort"][k]["roi_mean"] for k in pairs])
        ratio = ours / ref
        v["cohort_summary"] = {
            "n_pairs": len(pairs),
            "iterations": [int(ours.min()), int(ours.max())],
            "iteration_ratio": {
                "median": float(np.median(ratio)),
                "min": float(ratio.min()),
                "max": float(ratio.max()),
            },
            "n_pairs_changed": int((ours != ref).sum()),
            "roi_mean_max_rel_diff": float(np.max(np.abs(roi / roi_ref - 1))),
        }
    return {
        "subject": ctx.data.reference_subject,
        "target": "C3",
        "tolerance": shipped["tolerance"],
        "patches": {name: list(p) for name, p in VARIANTS.items()},
        "variants": variants,
    }


def measure(data: _data.Dataset, quick: bool, out: Path) -> None:
    """The child: one build measured on the reference head, written to ``out`` and beside it."""
    from cunibs import Coil, Subject
    from cunibs.fem import ensure_recovery, solve_placements_block

    sid = data.reference_subject
    path = data.mesh(sid)
    coil = Coil.load(_data.COIL)
    # A first context in a fresh environment compiles and caches CuPy's kernels; the timed one
    # is the per-subject cost of a warm process.
    with Subject.from_mesh(path) as warm:
        _ = warm.context
    del _
    _measure.free_pools()
    before = _measure.used_mib()
    subject = Subject.from_mesh(path)
    setup_ms, _ = _measure.once(lambda: subject.context)
    _measure.free_pools()
    context_mib = _measure.used_mib() - before

    angles = _data.HANDLE_ANGLE_DEG + 360.0 * np.arange(WIDTH) / WIDTH
    placements = _data.placements(subject, path, labels=("C3",), angles_deg=angles)
    placement = placements[0]
    n = 5 if quick else 30

    def call():
        return subject.simulate(coil, placement, _data.DIDT, magnitude=True, vectors=True)

    samples = _measure.timed(call, n)
    result = call()

    operator = ensure_recovery(subject.context, "harmonic")
    sites = _data.sites(placements)

    def block():
        return solve_placements_block(
            subject.context,
            coil.positions_m,
            coil.moments,
            sites,
            _data.DIDT,
            recovery=operator,
        )

    block_samples = _measure.timed(block, n)

    field = np.empty_like(result.E)
    field[subject.element_order] = result.E
    np.savez(out, E=field)
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "tolerance": subject.context.solver.tolerance,
                "iterations": result.iterations,
                "cohort": _cohort(data, quick, coil),
                "setup_ms": setup_ms,
                "context_mib": context_mib,
                "ms": _measure.stats(samples),
                "block_ms_per_placement": float(np.median(block_samples)) / WIDTH,
            }
        )
    )
    subject.free()


def _cohort(data: _data.Dataset, quick: bool, coil) -> dict:
    """Iterations and the ROI mean field at every subject and target the dataset holds."""
    import cupy as cp

    from cunibs import Subject

    out = {}
    for sid in [data.reference_subject] if quick else data.subjects:
        path = data.mesh(sid)
        with Subject.from_mesh(path) as subject:
            placements = _data.placements(subject, path)
            for label, p, roi in zip(
                _data.TARGETS, placements, _data.rois(subject, placements), strict=True
            ):
                r = subject.simulate(coil, p, _data.DIDT, vectors=True)
                mean = roi.weights @ cp.asarray(r.E)[roi.elem_idx].astype(cp.float64)
                out[f"{sid}/{label}"] = {
                    "iterations": r.iterations,
                    "roi_mean": float(cp.linalg.norm(mean)),
                }
        _measure.free_pools()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    import cupy as cp

    cp.cuda.Device(a.device).use()
    measure(_data.Dataset(a.data), a.quick, a.out)
