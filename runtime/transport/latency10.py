"""Execute a peer plan through the runtime owner that issued its allocation leases."""

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .fabric9 import Access, Calibration, Copy, Identity, Route, Step, plan


@dataclass(frozen=True)
class Completion:
    route: Route
    copies: tuple[Copy, ...]
    sse_acknowledged: tuple[Copy, ...] = ()


class PeerOwner(Protocol):
    """Methods operate on an opaque transport lease, never on caller-supplied addresses."""

    def persistent_calibration_identity(self) -> Identity | None:
        """Return an independently matched identity for this persistent-worker deployment, if available."""

    def retain(self, access: Access, steps: tuple[Step, ...]) -> object:
        """Atomically verify live allocation generations, permissions, and lock ownership, then pin them."""

    def wait_users(self, lease: object, step: Step) -> None:
        """Wait for source writers and previous readers or writers of destinations."""

    def submit(self, lease: object, step: Step) -> object:
        """Recheck route state, issue the step on owner workers, and join its starts if duplex."""

    def complete(self, lease: object, ticket: object) -> Completion:
        """Wait for all queued copies, verify the route, and attribute any required SSE acknowledgements."""

    def release(self, lease: object) -> None:
        """Release the transport references after all issued work is confirmed complete."""

    def hold(self, lease: object, reason: BaseException) -> None:
        """Retain unresolved leases and isolate the owning session until independent recovery."""


def execute(owner: PeerOwner, copies, access: Access, calibration: Calibration | None = None,
            *, workload: str = "idle") -> tuple[Completion, ...]:
    """Return completed destinations only after every step has passed its route and completion checks."""
    if calibration is None and access.direct_state == "disabled":
        identity = owner.persistent_calibration_identity()
        if identity is not None:
            calibration = Calibration.from_transport10(verified_identity=identity)
    steps = plan(copies, access, calibration, workload=workload)
    if not steps:
        return ()
    lease = owner.retain(access, steps)
    receipts = []
    try:
        for step in steps:
            owner.wait_users(lease, step)
            ticket = owner.submit(lease, step)
            receipt = owner.complete(lease, ticket)
            expected = Counter(step.copies) if step.route == "direct" else Counter()
            if (receipt.route != step.route or Counter(receipt.copies) != Counter(step.copies) or
                    Counter(receipt.sse_acknowledged) != expected):
                raise RuntimeError("peer route or completion evidence did not match the plan")
            receipts.append(receipt)
        owner.release(lease)
    except BaseException as error:
        owner.hold(lease, error)
        raise
    return tuple(receipts)
