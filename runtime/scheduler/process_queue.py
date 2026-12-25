"""Schedule cold process requests over separately admitted physical domains."""
from collections import deque
import time


def dispatch_processes(jobs, domains, start, completed, drained):
    """start returns a child and its receipt. Reuse a lane only after exit and receipt validation."""
    lanes = tuple(domains)
    if not lanes or len(set(lanes)) != len(lanes) or any(type(pd) is not int or pd < 0 for pd in lanes):
        raise ValueError("invalid or duplicate physical domains")
    pending = deque(jobs)
    available = deque(lanes)
    running = {}
    try:
        while pending or running:
            while pending and available:
                pd = available.popleft()
                running[pd] = start(pending.popleft(), pd)
            for pd, (child, receipt) in list(running.items()):
                status = child.poll()
                if status is None:
                    continue
                del running[pd]
                completed(child, receipt, status)
                if status:
                    raise RuntimeError(f"request failed on domain {pd} with status {status}")
                available.append(pd)
            if running and not (available and pending):
                time.sleep(.002)
    finally:
        errors = []
        for child, receipt in running.values():
            try:
                drained(child, receipt, child.wait())
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError("failed to drain accepted requests") from errors[0]
