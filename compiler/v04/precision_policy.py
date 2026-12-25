"""Select a precision route using measured evidence within an explicit contract.

The caller approves artifact identities and supplies independently verified observations.
This module only returns a decision. It does not load artifacts or change runtime defaults.
"""

from dataclasses import dataclass
from enum import Enum
import math
import re


class Mode(str, Enum):
    STRICT = "strict"
    APPROXIMATE = "approximate"


class Precision(str, Enum):
    ORIGINAL = "original"
    APPROXIMATE = "approximate"


class Feed(str, Enum):
    NATURAL = "natural_greedy"
    TEACHER = "teacher_forced"
    REPLAY = "replay"


class Role(str, Enum):
    CALIBRATION = "calibration"
    HOLDOUT = "holdout"
    COMPARISON = "comparison"


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _budget(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class Contract:
    device: str
    sdk_sha256: str
    graph_sha256: str
    weights_sha256: str
    input_class: str
    dtypes: tuple[str, ...]
    phase_shapes: tuple[tuple[int, ...], ...]
    timing_scope: str

    def __post_init__(self):
        if (not all(isinstance(v, str) and v for v in (self.device, self.input_class, self.timing_scope))
                or not all(_sha(v) for v in (self.sdk_sha256, self.graph_sha256, self.weights_sha256))
                or type(self.dtypes) is not tuple or not self.dtypes
                or not all(isinstance(v, str) and v for v in self.dtypes)
                or type(self.phase_shapes) is not tuple or not self.phase_shapes
                or not all(type(shape) is tuple and shape and all(type(n) is int and n > 0 for n in shape)
                           for shape in self.phase_shapes)):
            raise ValueError("incomplete precision contract")


@dataclass(frozen=True)
class Request:
    mode: Mode
    contract: Contract
    approved_artifacts: frozenset[str]
    generated_tokens: int
    max_hbm_by_pd: tuple[int, ...]
    max_hbm_total: int
    max_relative_l2: float
    max_request_ns: int

    def __post_init__(self):
        if (not isinstance(self.mode, Mode) or not isinstance(self.contract, Contract)
                or type(self.approved_artifacts) is not frozenset or not all(map(_sha, self.approved_artifacts))
                or type(self.generated_tokens) is not int or self.generated_tokens <= 0
                or type(self.max_hbm_by_pd) is not tuple or not self.max_hbm_by_pd
                or not all(type(n) is int and n >= 0 for n in self.max_hbm_by_pd)
                or type(self.max_hbm_total) is not int or self.max_hbm_total < 0
                or not _budget(self.max_relative_l2)
                or type(self.max_request_ns) is not int or self.max_request_ns <= 0):
            raise ValueError("invalid precision request")


@dataclass(frozen=True)
class Observation:
    artifact_sha256: str
    contract: Contract
    receipt_sha256: str
    input_sha256: str
    oracle_sha256: str
    role: Role
    feed: Feed
    real_device: bool
    independently_verified: bool
    lifecycle_clean: bool
    complete: bool
    generated_tokens: int
    hbm_by_pd: tuple[int, ...]
    hbm_total: int
    request_ns: int
    relative_l2: float | None
    oracle_top1_equal: bool
    original_fp32_equal: bool = False


@dataclass(frozen=True)
class Candidate:
    name: str
    precision: Precision
    artifact_sha256: str
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class Assessment:
    candidate: str
    artifact_sha256: str
    rejected: tuple[str, ...]
    receipts: tuple[str, ...]
    worst_request_ns: int | None = None
    worst_hbm_total: int | None = None
    worst_relative_l2: float | None = None


@dataclass(frozen=True)
class Decision:
    selected: str | None
    artifact_sha256: str | None
    assessments: tuple[Assessment, ...]


def _independent(calibration, holdout):
    # Disjoint collections prevent relabeling a prompt as holdout by adding another run.
    return all({getattr(row, field) for row in calibration}.isdisjoint(
        getattr(row, field) for row in holdout) for field in ("input_sha256", "receipt_sha256", "oracle_sha256"))


def _assess(request, candidate):
    if candidate.artifact_sha256 not in request.approved_artifacts:
        return Assessment(candidate.name, candidate.artifact_sha256, ("artifact_not_approved",), ())
    if request.mode is Mode.STRICT and candidate.precision is not Precision.ORIGINAL:
        return Assessment(candidate.name, candidate.artifact_sha256, ("strict_requires_original",), ())

    same_contract = [row for row in candidate.observations
                     if row.contract == request.contract and row.artifact_sha256 == candidate.artifact_sha256]
    eligible = [row for row in same_contract if row.feed is Feed.NATURAL and row.real_device is True
                and type(row.generated_tokens) is int and row.generated_tokens >= request.generated_tokens]
    if not eligible:
        reason = "no_natural_device_evidence_for_horizon" if same_contract else "no_matching_contract_evidence"
        return Assessment(candidate.name, candidate.artifact_sha256, (reason,), ())

    refused = set()
    for row in eligible:
        if (row.independently_verified is not True or row.lifecycle_clean is not True or row.complete is not True
                or not all(_sha(v) for v in (row.receipt_sha256, row.input_sha256, row.oracle_sha256))):
            refused.add("incomplete_or_unverified_evidence")
        if (type(row.hbm_by_pd) is not tuple or len(row.hbm_by_pd) != len(request.max_hbm_by_pd)
                or not all(type(n) is int and n >= 0 for n in row.hbm_by_pd)
                or type(row.hbm_total) is not int or row.hbm_total <= 0
                or not max(row.hbm_by_pd, default=0) <= row.hbm_total <= sum(row.hbm_by_pd)
                or type(row.request_ns) is not int or row.request_ns <= 0 or not _budget(row.relative_l2)):
            refused.add("missing_or_invalid_measurement")
            continue
        if row.hbm_total > request.max_hbm_total or any(n > lim for n, lim in zip(row.hbm_by_pd, request.max_hbm_by_pd)):
            refused.add("hbm_budget")
        if row.request_ns > request.max_request_ns:
            refused.add("latency_budget")
        if row.relative_l2 > request.max_relative_l2 or row.oracle_top1_equal is not True:
            refused.add("numerical_budget")
        if candidate.precision is Precision.ORIGINAL and row.original_fp32_equal is not True:
            refused.add("original_fp32_equivalence_missing")

    if candidate.precision is Precision.APPROXIMATE:
        calibration = [row for row in eligible if row.role is Role.CALIBRATION]
        holdout = [row for row in eligible if row.role is Role.HOLDOUT]
        if not calibration or not holdout or not _independent(calibration, holdout):
            refused.add("independent_calibration_and_holdout_required")
    receipts = tuple(sorted({row.receipt_sha256 for row in eligible if _sha(row.receipt_sha256)}))
    if refused:
        return Assessment(candidate.name, candidate.artifact_sha256, tuple(sorted(refused)), receipts)
    return Assessment(candidate.name, candidate.artifact_sha256, (), receipts,
                      max(row.request_ns for row in eligible), max(row.hbm_total for row in eligible),
                      max(row.relative_l2 for row in eligible))


def choose(request, candidates):
    """Return the feasible route with the lowest worst observed request wall time.

    Each independent role must cover the requested natural generation horizon. A
    longer natural run contributes its full timing and worst error conservatively.
    Memory and error break timing ties. A refusal leaves both selection fields empty.
    """
    candidates = tuple(candidates)
    names = {c.name for c in candidates}
    artifacts = {c.artifact_sha256 for c in candidates}
    if (len(names) != len(candidates) or len(artifacts) != len(candidates)
            or any(not c.name or not _sha(c.artifact_sha256)
            or not isinstance(c.precision, Precision) for c in candidates)):
        raise ValueError("invalid or duplicate precision candidate")
    assessments = tuple(_assess(request, candidate) for candidate in sorted(candidates, key=lambda c: c.name))
    selected = min((item for item in assessments if not item.rejected), default=None,
                   key=lambda item: (item.worst_request_ns, item.worst_hbm_total,
                                     item.worst_relative_l2, item.artifact_sha256, item.candidate))
    return Decision(selected.candidate if selected else None,
                    selected.artifact_sha256 if selected else None, assessments)
