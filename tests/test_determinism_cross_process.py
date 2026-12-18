"""A run must come out identical in a fresh interpreter, not just a fresh call.

Every other determinism test in this suite runs inside one pytest process with warm caches, which
cannot see what a process carries: cuSPARSE chooses how to split a row from runtime state, so two
calls in one process can agree bit for bit while two processes do not. Without this, the README's
"repeating a run reproduces it bitwise" is a per-process claim.
"""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPEAT_CHILD = Path(__file__).parent / "_repeat_child.py"


def _fresh_digests(mesh_path: Path, env_overrides: dict[str, str]) -> dict[str, str]:
    """The child's digests of a fixed run, from a new interpreter."""
    proc = subprocess.run(  # noqa: S603  # this interpreter, a file in this directory
        [sys.executable, str(REPEAT_CHILD), str(mesh_path)],
        capture_output=True,
        text=True,
        env=os.environ | env_overrides,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.realmesh
def test_a_fresh_interpreter_with_the_gil_reproduces_a_run(patch_mesh_path):
    """A cold process against this warm one, and on a free-threaded build, GIL on against off."""
    fresh = _fresh_digests(patch_mesh_path, {"PYTHON_GIL": "1"})
    assert fresh == runpy.run_path(str(REPEAT_CHILD))["digests"](patch_mesh_path)


@pytest.mark.reference
@pytest.mark.slow
def test_a_run_is_reproducible_across_processes(reference_mesh_path, tmp_path):
    """Three fresh interpreters, one with a cold kernel cache, must agree exactly.

    The cold-cache run is the interesting one: CuPy compiles kernels at runtime, so a cold
    ``CUPY_CACHE_DIR`` is what a new machine has, and it is the state a user re-running the
    analysis tomorrow is most likely to be in.

    On a whole head, because at the patch's 9280 rows every stage is already bit-identical across
    processes: cuSPARSE only repartitions once rows get long.
    """
    reference, *others = (
        _fresh_digests(reference_mesh_path, env)
        for env in ({}, {}, {"CUPY_CACHE_DIR": str(tmp_path / "cold")})
    )
    for i, other in enumerate(others, start=2):
        assert other.keys() == reference.keys(), f"run {i} produced different stages"
        moved = [name for name, digest in other.items() if digest != reference[name]]
        assert not moved, f"run {i} differs from run 1 at: {', '.join(sorted(moved))}"
