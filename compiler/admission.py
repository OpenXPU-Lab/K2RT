# SPDX-License-Identifier: Apache-2.0
"""Bind trusted implementations to measured, representation-preserving regions.

Trust roots come from reviewed source. A measurement file cannot name a module
to import, authorize a new arithmetic contract or promote itself to graph scope.
The binary loader and the final graph allocator remain independent gates.
"""
from dataclasses import dataclass
from .portfolio import Offer, Op, View, check, digest, names, pin, vector


@dataclass(frozen=True)
class RegionProvider:
    recipe: str
    kind: str
    dtype: str
    layout: str
    contract: str
    width: int
    artifacts: tuple
    validate: object
    lower: object

    def __post_init__(self):
        check(names(self.recipe, self.kind, self.dtype, self.layout, self.contract)
              and type(self.width) is int and self.width > 0
              and type(self.artifacts) is tuple and self.artifacts
              and all(names(name) and pin(value) for name, value in self.artifacts)
              and len(dict(self.artifacts)) == len(self.artifacts)
              and callable(self.validate) and callable(self.lower), "provider binding")


class RegionCatalog:
    """One reviewed calibration, one contract and one set of image identities."""

    def __init__(self, calibration, expected_digest, contract, providers, decode, hardware):
        check(pin(expected_digest) and digest(calibration) == expected_digest, "calibration identity")
        check(names(hardware), "hardware identity")
        self.identity = expected_digest
        self.hardware = hardware
        self._providers = {}
        for spec in providers:
            check(isinstance(spec, RegionProvider) and spec.contract == contract
                  and spec.recipe not in self._providers, "ambiguous or incompatible provider")
            check(all(calibration["images"].get(k) == v for k, v in spec.artifacts),
                  "calibrated image and provider differ")
            self._providers[spec.recipe] = spec
        check(self._providers, "no reviewed provider")

        self._history = {}
        for entry in calibration["entries"]:
            op, view, window = decode(entry)
            key = (op, view)
            check(isinstance(op, Op) and isinstance(view, View) and key not in self._history,
                  "ambiguous observation")
            self._history[key] = (entry["report_sha256"], window,
                                  tuple((a, tuple(t)) for a, t in entry["samples"].items()))

    def bind(self, registry, op, view, hardware, peak):
        """Normalize aggregate samples only for equal complete repetitions.

        A measured region includes its own launches, packing and waits. The
        outer planner accounts for shared live allocations and transfers.
        """
        check(hardware == self.hardware, "unmeasured hardware")
        key = (op, view)
        check(key in self._history, "no measured projection or region for this contract and placement")
        proof, window, samples = self._history[key]
        check(type(window) is int and window > 0 and pin(proof) and samples, "calibration window")
        pending = []
        for recipe, times in samples:
            spec = self._providers.get(recipe)
            check(spec is not None and spec.kind == op.kind and spec.dtype == op.dtype
                  and spec.layout == view.layout and window % spec.width == 0
                  and vector(times, 1), "unsupported measured region")
            spec.validate(op.shape, spec.width)
            repeats = window // spec.width
            costs = tuple((t + repeats - 1) // repeats for t in times)
            offer = Offer(recipe, (op,) * spec.width, view, view, hardware, frozenset(),
                          spec.contract, peak, costs, proof)
            pending.append((offer, spec.lower))
        check(len({o.recipe for o, _ in pending}) == len(pending), "duplicate measurement")
        registry.register_many(pending)
