"""Child for test_gil.py: how long a Python thread stalls while the main thread solves."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import cupy as cp
import numpy as np

from cunibs import Subject
from cunibs.mesh import HeadMesh


def main() -> None:
    subject = Subject(HeadMesh.load(Path(sys.argv[1])))
    solver = subject.context.solver
    shape = (solver.pcg.n, 8)
    b = cp.asarray(np.random.default_rng(0).standard_normal(shape), dtype=cp.float32)
    x = cp.empty(shape, dtype=cp.float64)
    stream = cp.cuda.get_current_stream().ptr

    def solve() -> float:
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        solver.pcg.solve(solver.precond, b, x, 1e-30, 400, stream)
        return time.perf_counter() - t

    solve()
    stamps: list[float] = []
    running = threading.Event()
    done = threading.Event()

    def tick() -> None:
        running.set()
        while not done.is_set():
            stamps.append(time.perf_counter())

    worker = threading.Thread(target=tick)
    worker.start()
    running.wait()
    start = time.perf_counter()
    elapsed = solve()
    end = time.perf_counter()
    done.set()
    worker.join()
    inside = [t for t in stamps if start <= t <= end]
    gap = max(np.diff([start, *inside, end]))
    # Python 3.12 has no free-threaded build, so its GIL is always enabled.
    gil = sys._is_gil_enabled() if sys.version_info >= (3, 13) else True
    json.dump({"gil": gil, "solve_s": elapsed, "max_gap_s": float(gap)}, sys.stdout)


if __name__ == "__main__":
    main()
