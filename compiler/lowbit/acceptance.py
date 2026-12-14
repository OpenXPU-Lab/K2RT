# SPDX-License-Identifier: Apache-2.0
"""Adjudicate archived low-bit outputs against a caller's numerical contract."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from struct import Struct
from sys import float_info

from ..portfolio import check, names, pin
from .provider import Precision


_WORDS = {name: Struct(code) for name, code in (("f16", "<e"), ("bf16", "<H"), ("f32", "<f"), ("f64", "<d"))}
_U32 = Struct("<I")


@dataclass(frozen=True)
class OutputRange:
    """A half-open interval of scalar outputs within a named logical result."""

    name: str
    start: int
    stop: int
    extent: int

    def __post_init__(self):
        check(names(self.name) and all(type(v) is int for v in (self.start, self.stop, self.extent))
              and 0 <= self.start < self.stop <= self.extent, "invalid output range")


@dataclass(frozen=True)
class Case:
    """Fixed GGUF or standalone GGML blocks, input bytes, consumed token IDs and output coordinates."""

    gguf_sha256: str | None
    input_sha256: str
    prefix: tuple[int, ...]
    output: OutputRange
    graph_sha256: str | None = None
    raw_blocks_sha256: str | None = None

    def __post_init__(self):
        if self.gguf_sha256 is None:
            check(pin(self.raw_blocks_sha256) and self.graph_sha256 is None,
                  "standalone weight blocks cannot identify a GGUF graph")
        else:
            check(pin(self.gguf_sha256) and self.raw_blocks_sha256 is None, "expected one weight source")
        check(pin(self.input_sha256)
              and type(self.prefix) is tuple and all(type(t) is int and t >= 0 for t in self.prefix)
              and type(self.output) is OutputRange and (self.graph_sha256 is None or pin(self.graph_sha256)),
              "invalid comparison case identity")


@dataclass(frozen=True)
class Arithmetic:
    """Provider precision and digest of the agreed operation order."""

    precision: Precision
    order_sha256: str

    def __post_init__(self):
        check(type(self.precision) is Precision and pin(self.order_sha256), "invalid arithmetic contract")


@dataclass(frozen=True)
class Device:
    """Pinned physical device or placement, runtime and executing images."""

    backend: str
    physical_sha256: str
    runtime_sha256: str
    images_sha256: str

    def __post_init__(self):
        check(names(self.backend) and all(map(pin, (self.physical_sha256, self.runtime_sha256, self.images_sha256))),
              "invalid device identity")


@dataclass(frozen=True)
class NumericOutput:
    """Raw little-endian output words. f64 is available for mathematical references."""

    case: Case
    arithmetic: Arithmetic
    dtype: str
    words: bytes

    def __post_init__(self):
        check(type(self.case) is Case and type(self.arithmetic) is Arithmetic and type(self.dtype) is str
              and self.dtype in _WORDS and type(self.words) is bytes, "invalid numeric output")
        output = self.case.output
        check(len(self.words) == (output.stop - output.start) * _WORDS[self.dtype].size, "partial or oversized readback")


@dataclass(frozen=True)
class DeviceReadback:
    output: NumericOutput
    device: Device
    receipt_sha256: str
    readback_sha256: str
    complete: bool

    def __post_init__(self):
        check(type(self.output) is NumericOutput and type(self.device) is Device
              and pin(self.receipt_sha256) and pin(self.readback_sha256) and type(self.complete) is bool,
              "invalid device readback identity")
        check(self.output.dtype == self.output.arithmetic.precision.output
              and sha256(self.output.words).hexdigest() == self.readback_sha256, "device readback dtype or SHA mismatch")


@dataclass(frozen=True)
class Rule:
    """Supply an explicit max absolute error, or None to require exact output words."""

    case: Case
    candidate: Arithmetic
    reference: Arithmetic
    device: Device
    reference_dtype: str
    reference_sha256: str
    max_abs_error: float | None

    def __post_init__(self):
        check(type(self.case) is Case and type(self.candidate) is Arithmetic and type(self.reference) is Arithmetic
              and type(self.device) is Device and type(self.reference_dtype) is str and self.reference_dtype in _WORDS
              and pin(self.reference_sha256), "invalid numerical acceptance rule")
        limit = self.max_abs_error
        if limit is None:
            check(self.candidate == self.reference and self.reference_dtype == self.candidate.precision.output,
                  "exact comparison requires the same arithmetic and output dtype")
        else:
            check(type(limit) in (int, float) and 0 <= limit <= float_info.max, "invalid maximum absolute error")


@dataclass(frozen=True)
class Comparison:
    status: str
    different_words: int | None = None
    max_abs_error: float | None = None
    # Zero-based position, reference token, candidate token. None means that prefix ended.
    fork: tuple[int, int | None, int | None] | None = None

    @property
    def accepted(self):
        return self.status == "accepted-output"


def _prefix_fork(reference, observed):
    for index, (a, b) in enumerate(zip(reference, observed)):
        if a != b:
            return index, a, b
    index = min(len(reference), len(observed))
    return index, reference[index] if index < len(reference) else None, observed[index] if index < len(observed) else None


def _values(output):
    words = _WORDS[output.dtype].iter_unpack(output.words)
    if output.dtype == "bf16":
        return (_WORDS["f32"].unpack(_U32.pack(value << 16))[0] for (value,) in words)
    return (value for (value,) in words)


def compare(rule: Rule, reference: NumericOutput, observed: DeviceReadback, *, receipt_sha256: str) -> Comparison:
    """Compare one output against pinned evidence within the declared contract.

    The caller independently verifies the evidence behind the supplied device
    receipt digest. This function checks its binding and the original words.
    """
    check(type(rule) is Rule and type(reference) is NumericOutput and type(observed) is DeviceReadback
          and pin(receipt_sha256), "independent comparison inputs and receipt pin required")
    candidate = observed.output
    expected = rule.case
    if (reference.case != expected or reference.arithmetic != rule.reference or reference.dtype != rule.reference_dtype
            or sha256(reference.words).hexdigest() != rule.reference_sha256):
        return Comparison("reference-mismatch")
    if (observed.device != rule.device or observed.receipt_sha256 != receipt_sha256
            or candidate.arithmetic != rule.candidate):
        return Comparison("device-or-contract-mismatch")
    if not observed.complete:
        return Comparison("incomplete")
    other = candidate.case
    if ((other.gguf_sha256, other.raw_blocks_sha256, other.output, other.graph_sha256)
            != (expected.gguf_sha256, expected.raw_blocks_sha256, expected.output, expected.graph_sha256)):
        return Comparison("case-mismatch")
    if other.prefix != expected.prefix:
        return Comparison("different-prefix", fork=_prefix_fork(expected.prefix, other.prefix))
    if other.input_sha256 != expected.input_sha256:
        return Comparison("case-mismatch")

    max_abs = 0.0
    for a, b in zip(_values(reference), _values(candidate), strict=True):
        if not (isfinite(a) and isfinite(b)):
            return Comparison("nonfinite-output")
        max_abs = max(max_abs, abs(a - b))
    different = None
    if reference.dtype == candidate.dtype:
        width = _WORDS[reference.dtype].size
        different = sum(reference.words[i:i + width] != candidate.words[i:i + width]
                        for i in range(0, len(reference.words), width))
    passed = different == 0 if rule.max_abs_error is None else max_abs <= rule.max_abs_error
    return Comparison("accepted-output" if passed else "outside-numerical-rule", different, max_abs)


@dataclass(frozen=True)
class GraphPlan:
    """Independently fixed graph and complete requested output inventory."""

    graph_sha256: str
    rules: tuple[Rule, ...]

    def __post_init__(self):
        check(pin(self.graph_sha256) and type(self.rules) is tuple and self.rules
              and all(type(r) is Rule and r.case.graph_sha256 == self.graph_sha256 for r in self.rules),
              "expected graph output rules")
        first = self.rules[0]
        check(all(r.device == first.device and r.case.gguf_sha256 == first.case.gguf_sha256 for r in self.rules),
              "graph rules require one device placement and GGUF")
        groups = {}
        for rule in self.rules:
            case = rule.case
            groups.setdefault((case.prefix, case.output.name), []).append(rule)
        for group in groups.values():
            base = group[0]
            extent, cursor = base.case.output.extent, 0
            for rule in sorted(group, key=lambda r: r.case.output.start):
                span = rule.case.output
                check(span.extent == extent and span.start == cursor, "graph output has gaps or overlap")
                check((rule.case.input_sha256, rule.candidate, rule.reference, rule.reference_dtype, rule.max_abs_error)
                      == (base.case.input_sha256, base.candidate, base.reference, base.reference_dtype, base.max_abs_error),
                      "graph output has conflicting input or numerical contracts")
                cursor = span.stop
            check(cursor == extent, "graph output is partial")


@dataclass(frozen=True)
class GraphReadback:
    graph_sha256: str
    receipt_sha256: str
    complete: bool
    outputs: tuple[DeviceReadback, ...]

    def __post_init__(self):
        check(pin(self.graph_sha256) and pin(self.receipt_sha256) and type(self.complete) is bool
              and type(self.outputs) is tuple and all(type(o) is DeviceReadback for o in self.outputs),
              "invalid graph readback")


@dataclass(frozen=True)
class GraphComparison:
    status: str
    outputs: tuple[Comparison, ...] = ()

    @property
    def accepted(self):
        return self.status == "accepted-graph"


def compare_graph(plan: GraphPlan, references: tuple[NumericOutput, ...], observed: GraphReadback, *,
                  receipt_sha256: str) -> GraphComparison:
    """Adjudicate the fixed output inventory from one independently witnessed graph run."""
    check(type(plan) is GraphPlan and type(observed) is GraphReadback and type(references) is tuple
          and pin(receipt_sha256), "independent graph inputs and receipt pin required")
    if observed.graph_sha256 != plan.graph_sha256 or observed.receipt_sha256 != receipt_sha256:
        return GraphComparison("graph-identity-mismatch")
    if not observed.complete or len(observed.outputs) != len(references) or len(references) != len(plan.rules):
        return GraphComparison("incomplete-graph")
    results = tuple(compare(rule, ref, capture, receipt_sha256=receipt_sha256)
                    for rule, ref, capture in zip(plan.rules, references, observed.outputs, strict=True))
    status = "accepted-graph" if all(result.accepted for result in results) else "graph-output-rejected"
    return GraphComparison(status, results)
