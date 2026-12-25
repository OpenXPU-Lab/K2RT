# SPDX-License-Identifier: Apache-2.0
"""Fail-closed execution evidence for a selected plan."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import logging
import re
from time import monotonic_ns


LOGGER = logging.getLogger(__name__)


class Placement(Enum):
    HOST = "host"
    K200 = "k200"
    CPU_EXPLICIT = "cpu_explicit"
    CPU_FALLBACK = "cpu_fallback"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OperatorIntent:
    operator_id: str
    allowed: tuple[Placement, ...]
    owner: str | None = None


@dataclass(frozen=True)
class ExecutionEvent:
    operator_id: str
    placement: Placement
    evidence_id: str
    successful: bool = True
    owner: str | None = None
    observed_ns: int = field(default_factory=monotonic_ns)


@dataclass(frozen=True)
class AuditResult:
    events: tuple[ExecutionEvent, ...]
    issues: tuple[str, ...]

    @property
    def passed(self):
        return not self.issues


class AuditRejected(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__("; ".join(result.issues))


def _label(value):
    return isinstance(value, str) and bool(value.strip())


class Audit22:
    """One intent per execution instance, including each explicit CPU stage."""

    def __init__(self, intents):
        self._intents = {}
        for intent in intents:
            if (not isinstance(intent, OperatorIntent) or not _label(intent.operator_id)
                    or intent.operator_id in self._intents or type(intent.allowed) is not tuple
                    or intent.allowed not in ((Placement.HOST,), (Placement.K200,), (Placement.CPU_EXPLICIT,))
                    or (intent.owner is not None and not _label(intent.owner))):
                raise ValueError("invalid or duplicate operator intent")
            self._intents[intent.operator_id] = intent
        if not self._intents:
            raise ValueError("an execution audit requires a nonempty operator inventory")
        self._events = []
        self._seen = set()
        self._issues = []
        self._result = None

    def _open(self):
        if self._result is not None:
            raise RuntimeError("execution audit is closed")

    def reject(self, reason):
        """Record a failed evidence-source check with immediate error logging."""
        self._open()
        self._issues.append(reason)
        LOGGER.error("%s", reason)

    def observe(self, event):
        self._open()
        if not isinstance(event, ExecutionEvent) or not _label(event.operator_id):
            self.reject("invalid execution event")
            return
        self._events.append(event)
        intent = self._intents.get(event.operator_id)
        context = (f"operator={event.operator_id!r} evidence={event.evidence_id!r} "
                   f"owner={event.owner!r} observed_ns={event.observed_ns!r}")
        duplicate = event.operator_id in self._seen
        self._seen.add(event.operator_id)
        cpu = (event.placement is Placement.CPU_FALLBACK
               or (event.placement is Placement.CPU_EXPLICIT
                   and (intent is None or Placement.CPU_EXPLICIT not in intent.allowed)))
        if cpu:
            self.reject(f"unexpected CPU tensor operator fallback {context}")
        elif intent is None:
            self.reject(f"undeclared operator {context}")
        elif event.placement not in intent.allowed:
            self.reject(f"unknown or unexpected execution placement {context}")
        elif (not _label(event.evidence_id) or type(event.observed_ns) is not int
              or event.observed_ns < 0 or event.successful is not True
              or (event.owner is not None and not _label(event.owner))
              or (intent.owner is not None and event.owner != intent.owner)):
            self.reject(f"missing or failed execution evidence {context}")
        elif duplicate:
            self.reject(f"duplicate operator observation {context}")

    def finish(self):
        if self._result is None:
            for operator_id in self._intents:
                if operator_id not in self._seen:
                    self.reject(f"missing execution observation operator={operator_id!r}")
            self._result = AuditResult(tuple(self._events), tuple(self._issues))
        if not self._result.passed:
            raise AuditRejected(self._result)
        return self._result


_FALLBACK = re.compile(r"\bCPU fallback\b|\b(?:w8a16|xdnn|q8) apply fallback\b", re.ASCII)
_PROVIDER_FAILURE = re.compile(r"\bw8a16 weight prep failed\b|\bqcache identity unavailable\b|"
                               r"\bK2RT_W8 close_error=|\[k200_mlpfusion\] fallback:", re.ASCII)
_WORKER = re.compile(r"^\(\w+ pid=(\d+)\) ", re.ASCII)


def observe_adapter_log(audit, text, *, evidence_id, observed_ns=None):
    """Collect negative evidence from the original plugin/provider log."""
    timestamp = monotonic_ns() if observed_ns is None else observed_ns
    if (not isinstance(text, str) or not text.strip() or not _label(evidence_id)
            or type(timestamp) is not int or timestamp < 0):
        audit.reject("missing adapter log evidence")
        return
    for number, line in enumerate(text.splitlines(), 1):
        marker = _FALLBACK.search(line)
        if marker:
            worker = _WORKER.match(line)
            audit.observe(ExecutionEvent(
                f"adapter-fallback:{evidence_id}:{number}", Placement.CPU_FALLBACK,
                f"{evidence_id}:{number}:{marker.group()}", successful=False, observed_ns=timestamp,
                owner=f"pid={worker[1]}" if worker else None,
            ))
        elif _PROVIDER_FAILURE.search(line):
            audit.reject(f"adapter provider failure evidence={evidence_id!r}:{number} observed_ns={timestamp}")


_SHA256 = re.compile(r"[0-9a-f]{64}")


def observe_w15_startup_failure(audit, ledger):
    """Replay the public negative ledger; the marker records a reported fallback."""
    if (not isinstance(ledger, Mapping)
            or ledger.get("profile") != "vllm-cpu-0.25.1-w8a16-startup-failure-arena-2304"
            or not isinstance(ledger.get("receipt_sha256"), str)
            or not _SHA256.fullmatch(ledger["receipt_sha256"])
            or ledger.get("plugin_reported_cpu_fallback") is not True
            or ledger.get("upload_status") != -8 or ledger.get("subsequent_fc_status") != -5
            or ledger.get("returned_sse") != 0):
        audit.reject("invalid W15 startup failure ledger")
        return
    audit.observe(ExecutionEvent("w15-startup-weight-prep", Placement.CPU_FALLBACK,
                                 ledger["receipt_sha256"], successful=False))


@dataclass(frozen=True)
class NativeStats:
    """Counters from k2rt_w8_stats_get_v1, taken on the owning session."""

    pd: int
    linear: int
    gated: int
    waits: int
    download_calls: int
    pool_owner: int
    generation: int
    stream: int


def observe_native_call(audit, operator_id, before, after, *, gated, status, owner, evidence_id,
                        observed_ns=None):
    """Attribute one synchronous XDNN operator using adjacent owner stats."""
    delta = None
    if (isinstance(before, NativeStats) and isinstance(after, NativeStats)
            and before.pd == after.pd and type(before.pd) is type(after.pd) is int
            and before.pd in (0, 1)):
        names = ("linear", "gated", "waits", "download_calls")
        left = tuple(getattr(before, name) for name in names)
        right = tuple(getattr(after, name) for name in names)
        old_owner = (before.pool_owner, before.generation, before.stream)
        new_owner = (after.pool_owner, after.generation, after.stream)
        if (old_owner == new_owner
                and all(type(value) is int and value > 0 for value in (*old_owner, *new_owner))
                and all(type(count) is int and count >= 0 for count in (*left, *right))):
            delta = tuple(stop - start for start, stop in zip(left, right))
    matched = (type(gated) is bool and type(status) is int and status == 0 and _label(owner)
               and delta == (int(not gated), int(gated), 1, 1))
    audit.observe(ExecutionEvent(
        operator_id, Placement.K200 if matched else Placement.UNKNOWN, evidence_id,
        successful=matched, owner=owner, observed_ns=monotonic_ns() if observed_ns is None else observed_ns,
    ))
