"""Device-to-host copies that run behind the GPU work queued after them."""

from __future__ import annotations

import threading

import cupy as cp
import numpy as np
from cuda.core import HOST_COPY_FN, Stream, host_launch, pack_host_copy_args

# Two slots, so one drains into its host array while the other fills.
_SLOT_BYTES = 64 << 20
_SLOTS = 2


class HostCopy:
    """A device array on its way to the host.

    Whoever queued it holds it until it has landed, since it keeps both ends of the copy alive.
    Were the copier to hold them, one thread could release another's device arrays, and on a
    free-threaded build those stay allocated until their creating thread next wakes.
    """

    def __init__(self, src: cp.ndarray, dst: np.ndarray, landed: list[cp.cuda.Event]) -> None:
        self._src = src
        self._dst = dst
        self._landed = landed

    def wait(self) -> np.ndarray:
        """The host array, complete."""
        for event in self._landed:
            event.synchronize()
        return self._dst


def _mark(stream: cp.cuda.Stream) -> cp.cuda.Event:
    """An event passed once ``stream`` has run what it was given so far."""
    return stream.record(cp.cuda.Event(disable_timing=True))


class AsyncCopier:
    """Copies device arrays into new host arrays through a pinned ring, off the calling thread.

    A copy waits for the GPU work that produced its source, then moves it a slot at a time: the
    transfer runs on the copy engine and the slot drains into the host array on the CUDA driver's
    callback thread. Each slot has its own stream, so its next transfer waits in stream order for
    its last drain.
    """

    def __init__(self) -> None:
        # Each slot is an allocation of its own, released with the copier. CuPy's pinned pool
        # would keep the page-locked memory for the life of the process.
        self._slots = [
            cp.cuda.PinnedMemoryPointer(cp.cuda.PinnedMemory(_SLOT_BYTES), 0)
            for _ in range(_SLOTS)
        ]
        self._streams = [cp.cuda.Stream(non_blocking=True) for _ in range(_SLOTS)]
        # Views of the same streams for cuda.core, which the copier keeps alive by holding them.
        self._drains = [Stream.from_handle(s.ptr) for s in self._streams]
        self._turn = 0
        self._lock = threading.Lock()

    def copy(self, src: cp.ndarray) -> HostCopy:
        """Queue a copy of ``src`` behind the work the current stream was given so far."""
        if not src.flags.c_contiguous:
            raise ValueError("AsyncCopier.copy needs a C-contiguous source")
        dst = np.empty(src.shape, dtype=src.dtype)
        produced = _mark(cp.cuda.get_current_stream())
        with self._lock:
            for stream in self._streams:
                stream.wait_event(produced)
            for offset in range(0, src.nbytes, _SLOT_BYTES):
                i = self._turn
                self._turn = (i + 1) % _SLOTS
                n = min(_SLOT_BYTES, src.nbytes - offset)
                stream, slot = self._streams[i], self._slots[i].ptr
                cp.cuda.runtime.memcpyAsync(
                    slot,
                    src.data.ptr + offset,
                    n,
                    cp.cuda.runtime.memcpyDeviceToHost,
                    stream.ptr,
                )
                host_launch(
                    self._drains[i],
                    HOST_COPY_FN,
                    user_data=pack_host_copy_args(dst.ctypes.data + offset, slot, n),
                )
            return HostCopy(src, dst, [_mark(stream) for stream in self._streams])

    def drain(self) -> None:
        """Wait for every queued copy."""
        for stream in self._streams:
            stream.synchronize()
