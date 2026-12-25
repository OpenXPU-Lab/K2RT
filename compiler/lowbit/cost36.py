# SPDX-License-Identifier: Apache-2.0
"""Exact measurement keys and wall-clock prices for low-bit MLP routes."""
from dataclasses import dataclass
from statistics import median_high

from compiler.platform.mixed22 import Cost, Interval
from compiler.portfolio import View, check, digest, names, pin, vector

from .capacity import PanelLayout
from .formats import FORMATS
from .provider import Precision


ROWS = (1, 4, 8, 16, 32)
REQUEST_TERMS = frozenset((
    "weight_read", "scale_read", "encode", "ds", "sdnn", "ew", "rs",
    "partial_write", "partial_read", "cl_sum", "launch", "wait", "cross_domain",
    "gather", "input_transfer", "output_transfer",
))
SETUP_TERMS = frozenset(("preprocess", "upload"))


@dataclass(frozen=True)
class CostKey:
    """Describe one implementation, including its actual execution boundary."""

    shape: tuple[int, int, int]  # M, N, K; N is the gated inner width
    weight_format: str
    group_size: int
    panel: PanelLayout
    weights: tuple[str, ...]  # ordered Gate, Up, Down descriptors
    precision: Precision
    activation_grouping: str
    activation_peak_range: tuple[int, int, bool]  # nonzero FP32 magnitude words, accepts zero
    contract: str
    engines: tuple[str, ...]
    domains: tuple[int, ...]
    placement: tuple[View, View]
    hardware: str
    implementation: str
    budget: tuple[int, ...]  # ordered HBM/L3 pairs
    reserved: tuple[int, ...]
    resident_state: str

    def __post_init__(self):
        check(vector(self.shape, 1) and len(self.shape) == 3 and self.shape[0] in ROWS
              and type(self.weight_format) is str and self.weight_format in FORMATS
              and type(self.group_size) is int
              and self.group_size == FORMATS[self.weight_format].scale_group_values
              and type(self.panel) is PanelLayout and self.panel.format == self.weight_format
              and type(self.weights) is tuple and len(self.weights) == 3 and all(map(pin, self.weights))
              and type(self.precision) is Precision and names(self.contract, self.hardware)
              and type(self.activation_grouping) is str
              and self.activation_grouping in ("per-row-full-k", "whole-batch-full-k")
              and type(self.activation_peak_range) is tuple and len(self.activation_peak_range) == 3
              and vector(self.activation_peak_range[:2], 1) and type(self.activation_peak_range[2]) is bool
              and self.activation_peak_range[0] <= self.activation_peak_range[1] <= 0x7f7fffff
              and self.panel.required_scale_subnormals in (None, self.precision.scale_subnormals)
              and type(self.engines) is tuple and self.engines and names(*self.engines)
              and len(set(self.engines)) == len(self.engines)
              and vector(self.budget) and vector(self.reserved)
              and len(self.budget) == len(self.reserved) and len(self.budget) % 2 == 0
              and all(used <= capacity for used, capacity in zip(self.reserved, self.budget, strict=True))
              and vector(self.domains) and len(set(self.domains)) == len(self.domains)
              and max(self.domains) < len(self.budget) // 2
              and type(self.placement) is tuple and len(self.placement) == 2
              and all(type(view) is View for view in self.placement)
              and pin(self.implementation) and pin(self.resident_state),
              "incomplete low-bit price key")

    @property
    def sha256(self):
        return digest(self)


@dataclass(frozen=True)
class Component:
    """A measured span relative to its trial's wall-clock start.

    Several terms can share a fused observation. Spans may overlap when the
    route overlaps work, or when one measured region encloses another.
    """

    terms: frozenset[str]
    start_ns: int
    end_ns: int
    receipt: str
    transferred_bytes: int | None = None

    def __post_init__(self):
        check(type(self.terms) is frozenset and self.terms
              and (self.terms <= REQUEST_TERMS or self.terms <= SETUP_TERMS)
              and vector((self.start_ns, self.end_ns)) and self.start_ns < self.end_ns
              and pin(self.receipt)
              and (self.transferred_bytes is None or vector((self.transferred_bytes,))),
              "invalid measured low-bit component")

    @property
    def elapsed(self):
        return self.end_ns - self.start_ns


@dataclass(frozen=True)
class Trial:
    """One observed complete request or one-time setup, with optional attribution."""

    trial_id: str
    wall_ns: int
    receipt: str
    components: tuple[Component, ...] = ()

    def __post_init__(self):
        check(names(self.trial_id) and vector((self.wall_ns,), 1) and pin(self.receipt)
              and type(self.components) is tuple
              and all(type(c) is Component and c.end_ns <= self.wall_ns for c in self.components)
              and len(set(self.components)) == len(self.components), "invalid low-bit wall-clock trial")


@dataclass(frozen=True)
class Price:
    """A controller-reviewed wall-clock price with traceable component measurements.

    Empty setup trials describe a price for an already prepared owner. Fused,
    concurrent and unobserved components do not contribute inferred charges.
    """

    key: CostKey
    scope: str
    receipt: str
    requests: tuple[Trial, ...]
    setup: tuple[Trial, ...]
    additional_peak: tuple[int, ...]

    def __post_init__(self):
        check(type(self.key) is CostKey and pin(self.scope) and pin(self.receipt)
              and vector(self.additional_peak) and len(self.additional_peak) == len(self.key.budget)
              and type(self.requests) is tuple and self.requests and type(self.setup) is tuple,
              "invalid low-bit measurement price")
        for trials, terms in ((self.requests, REQUEST_TERMS), (self.setup, SETUP_TERMS)):
            check(all(type(trial) is Trial and all(c.terms <= terms for c in trial.components)
                      for trial in trials), "low-bit component measured in the wrong phase")
        ids = [(trial.receipt, trial.trial_id) for trial in self.requests + self.setup]
        check(len(set(ids)) == len(ids), "duplicate low-bit trial")

    def to_cost(self, expected_key, expected_scope, *, require_setup=None):
        """Use the outer measured intervals once, including any concurrent work."""
        check(type(expected_key) is CostKey and self.key == expected_key
              and pin(expected_scope) and self.scope == expected_scope
              and (require_setup is None or type(require_setup) is bool and bool(self.setup) == require_setup),
              "unmatched low-bit measurement key, graph scope or setup")
        setup_ns = median_high(t.wall_ns for t in self.setup) if self.setup else 0
        return MeasuredCost(self.scope, self.receipt, tuple(Interval(t.wall_ns) for t in self.requests),
                            self.additional_peak, setup_ns, price=self)


@dataclass(frozen=True, kw_only=True)
class MeasuredCost(Cost):
    """Retain the original measurements in the selected step and the offer proof."""

    price: Price
