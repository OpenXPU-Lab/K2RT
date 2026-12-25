# SPDX-License-Identifier: Apache-2.0
"""Hide synchronous peer wait behind independent host preparation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns

from .latency10 import Completion, execute


@dataclass(frozen=True)
class Overlap:
    receipts: tuple[Completion, ...]
    prepared: bytes
    transfer_ns: tuple[int, int]
    preparation_ns: tuple[int, int]

    @property
    def overlap_ns(self):
        return max(0, min(self.transfer_ns[1], self.preparation_ns[1]) -
                   max(self.transfer_ns[0], self.preparation_ns[0]))


def _prepare(prepare, payload):
    start = monotonic_ns()
    value = prepare(payload)
    stop = monotonic_ns()
    if type(value) is not bytes:
        raise TypeError("independent preparation must return immutable bytes")
    return value, (start, stop)


class _StartOnIssue:
    def __init__(self, owner, start):
        self.owner = owner
        self.start = start
        self.begin = None

    def __getattr__(self, key):
        return getattr(self.owner, key)

    def submit(self, lease, step):
        if self.begin is None:
            self.begin = monotonic_ns()
            self.start()
        return self.owner.submit(lease, step)


class HostOverlap:
    """One resident host worker per owning caller, with no waiting-job queue.

    The caller continues to operate on its thread-affine peer owner. Prepare
    may use only independent host data and scratch space, with immutable
    input/output. It must finish in bounded time. Native host work can run
    concurrently with a blocking native SDK call that releases the interpreter.
    Prepared bytes are published together with the verified peer receipts.
    """

    def __init__(self):
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="k2rt-peer-preparation")
        self._lock = Lock()
        self._future = None
        self._closed = False

    def run(self, owner, copies, access, prepare, payload, calibration=None, *, workload="idle"):
        if not callable(prepare) or type(payload) is not bytes:
            raise TypeError("independent host callback and immutable payload required")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("peer preparation already active")
        try:
            if self._closed or self._future is not None and not self._future.done():
                raise RuntimeError("peer preparation unavailable")
            self._future = None

            def start():
                # Transport remains authoritative even if host preparation fails.
                self._future = self._worker.submit(_prepare, prepare, payload)

            issuing = _StartOnIssue(owner, start)
            receipts = execute(issuing, copies, access, calibration, workload=workload)
            stop = monotonic_ns()
            if self._future is None:
                raise ValueError("overlap requires a nonempty peer batch")
            result, preparation_ns = self._future.result()
            return Overlap(receipts, result, (issuing.begin, stop), preparation_ns)
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            self._closed = True
        self._worker.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
