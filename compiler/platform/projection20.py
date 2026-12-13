# SPDX-License-Identifier: Apache-2.0
"""Bind typed framework projections to the resident Q8_0 KL1 graph compiler."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median_high

from compiler.v04.graph20 import Graph20, PD_CAPACITY
from compiler.v04 import encode20, group20, paired_graph15, q8_lanes, q8_simd_v2, shared17, stream16
from compiler.v04.commands import Launch
from compiler.v04.packed_graph import GUARD
from compiler.v04.policy20 import Policy, load_prices
from compiler.v04.row_policy17 import RowPolicy
from tensor.kl1_hpc_dense import scaleadd
from tensor.kl1_hpc_m1_grouped.contract import HEAD_PREFIX, HEAD_SHAPE

from .projection_budget20 import Candidate, select


@dataclass(frozen=True)
class ProjectionFormat:
    weights: str
    weight_scales: str
    activation: str
    accumulation: str


Q8_0_STREAM16 = ProjectionFormat("ggml.q8_0", "k32.fp16", "f32", "stream16.three")
PACK_LEDGER = "834b91bf9b9c6a72f266d4d5b8b49dfe671a38b4fcf7740ca1a9c2d301c56edf"


@dataclass(frozen=True)
class ProjectionGraph:
    plan: paired_graph15.Plan
    weights: tuple
    _backend: Graph20

    def candidate_catalog(self, directory):
        """Images and engines to merge into the caller's existing verified catalog."""
        providers = self.plan.graph20["providers"]
        if providers and directory is None:
            raise ValueError("resident candidate image directory required")
        return self._backend.catalog(directory, providers), self._backend.engines(providers)

    def fit(self, resident_bytes):
        """Check the caller's final guarded data and code census against the budget."""
        self._backend.policy.fit(resident_bytes)
        if self._backend.policy21 is not None:
            self._backend.policy21.fit(resident_bytes)
        return self._backend.report()


def lower(steps, capacities, weights, packing, simd, *, arithmetic, row_policy, mode, budget,
          reuse_activation=True, fast_pack=False, candidate_directory=None, graph21=None):
    """Return the native graph plan and retained originals from verified Q8_0 panels.

    Scheduler, KV ownership, image admission and execution remain with the
    framework's native owner. Source weight bytes remain in caller storage
    until Plan.upload reads the original fragments.
    """
    if arithmetic != Q8_0_STREAM16:
        raise ValueError("W20 requires GGML Q8_0, K32 FP16 scales and the Stream16 FP32 contract")
    if not isinstance(row_policy, RowPolicy) or row_policy.variant != "three":
        raise ValueError("W20 requires the reviewed three-digit row policy")
    if (type(reuse_activation) is not bool or type(fast_pack) is not bool or type(budget) not in (list, tuple) or len(budget) != 2
            or any(type(size) is not int or not 0 < size <= PD_CAPACITY for size in budget)):
        raise ValueError("invalid KL1 projection capacity or activation reuse")
    if getattr(simd, "KERNELS", None) not in (q8_simd_v2.KERNELS, q8_lanes.Projection("interleave").KERNELS):
        raise ValueError("W20 requires the reviewed Q8_0 panel source kernels")
    policy21 = None
    if graph21 is not None:
        from compiler.v04.policy21 import Policy21

        if mode != "auto" or candidate_directory is None:
            raise ValueError("W21 requires W20 auto and its reviewed image directory")
        policy21 = Policy21(graph21, budget)
    elif fast_pack:
        if candidate_directory is None:
            raise ValueError("fast pack requires its reviewed image directory")
        encode20.catalog(Path(candidate_directory) / "encode")
    policy = Policy(mode, budget)
    backend = Graph20(mode, policy, fast_pack=fast_pack or policy21 is not None, policy21=policy21)
    weights, packing = tuple(weights), tuple(packing)
    plan = paired_graph15.lower(steps, capacities, weights, packing, simd,
                                all_panels=True, stream16=True, stream16_reuse=reuse_activation,
                                shared_weights=True, row_tile=row_policy, multi_variant="three", graph20=backend)
    plan, retained = shared17.compact(plan, weights, packing)
    graph = ProjectionGraph(plan, retained, backend)
    if policy21 is not None:
        graph.candidate_catalog(Path(candidate_directory))
    return graph


def resident_census(graph, images, reserved=(0, 0)):
    """Count logical residence from the final graph, including guards and used images."""
    if len(reserved) != 2 or any(type(size) is not int or size < 0 for size in reserved):
        raise ValueError("invalid per-domain caller reservation")
    data = [0, 0]
    for (pd, _), size in graph.plan.capacities.items():
        if type(pd) is not int or pd not in (0, 1) or type(size) is not int or size < 1:
            raise ValueError("invalid final projection allocation")
        data[pd] += size + len(GUARD)
    bindings = {}
    for step in graph.plan.steps:
        for cmd in step.commands:
            if isinstance(cmd, Launch):
                key = cmd.owner, cmd.kernel.symbol
                if bindings.setdefault(key, cmd.kernel) != cmd.kernel:
                    raise ValueError("conflicting resident projection binding")
    checked = {}
    for pd, symbol in bindings:
        if symbol not in checked:
            spec, payload = images[symbol]
            if len(payload) != spec["payload_bytes"] or sha256(payload).hexdigest() != spec["sha256"]:
                raise ValueError(f"unverified resident image {symbol}")
            checked[symbol] = (len(payload) + 63) & -64
        data[pd] += checked[symbol]
    return tuple(size + reservation for size, reservation in zip(data, reserved, strict=True))


def calibrated_savings(graph, prices):
    """Sum per-launch projection opportunities. Domain overlap and transfers are outside the model."""
    totals = [0, 0]
    for step in graph.plan.steps:
        for cmd in step.commands:
            if not isinstance(cmd, Launch):
                continue
            if cmd.kernel == scaleadd.PRODUCT:
                rows, n, groups = cmd.arguments[4:]
                head = False
            elif cmd.kernel == group20.PRODUCT:
                n, groups, _, _ = cmd.arguments[5:]
                rows, head = 1, n == HEAD_PREFIX
                if head:
                    n = HEAD_SHAPE[0]
            else:
                continue
            price = prices[cmd.owner, rows, n, groups*32, head]
            totals[cmd.owner] += median_high(price["base"]) - median_high(price["new"])
    return tuple(totals)


def measured_pack_savings():
    """Read the pinned isolated two-arm pack confirmations on both KL1 domains."""
    raw = (Path(__file__).resolve().parents[2] / "docs/research/hpc-exact.json").read_bytes()
    if sha256(raw).hexdigest() != PACK_LEDGER:
        raise ValueError("unreviewed fast pack timing ledger")
    expected_images = {encode20.PACK.symbol: encode20.IMAGE_PIN, stream16.PACK.symbol: stream16.IMAGE_PINS["pack"]}
    results = {}
    for case in json.loads(raw)["cases"]:
        spec = case["spec"]
        rows, groups, split = spec["scalars"]
        if case["stage"] != "confirm" or "product" in spec or rows != 1 or not encode20.supports(groups):
            continue
        encode20.pack_spans((rows, groups, split))
        key = case["pd"], groups
        if (key in results or case["commands"] != [1, 1] or case["arms"] != ["integer", "parallel"]
                or case["images"] != expected_images):
            raise ValueError("invalid fast pack timing case")
        measured = {(pair, arm): elapsed for pair, arm, _, elapsed, _, _ in case["trials"] if pair > 0}
        if set(measured) != {(pair, arm) for pair in range(1, 25) for arm in ("A", "B")}:
            raise ValueError("incomplete fast pack timing pairs")
        results[key] = median_high(measured[pair, "A"] - measured[pair, "B"] for pair in range(1, 25))
    if set(results) != {(pd, groups) for pd in (0, 1) for groups in (64, 192)}:
        raise ValueError("incomplete fast pack calibration")
    return results


def calibrated_pack_savings(graph, deltas):
    totals = [0, 0]
    for step in graph.plan.steps:
        for cmd in step.commands:
            if isinstance(cmd, Launch) and cmd.kernel == encode20.PACK:
                totals[cmd.owner] += deltas[cmd.owner, cmd.arguments[4]]
    return tuple(totals)


def lower_auto(steps, capacities, weights, packing, simd, *, arithmetic, row_policy, budget,
               images, candidate_directory, reserved=(0, 0), reuse_activation=True):
    """Choose a KL1 graph from full compile-time footprints and checked resident images."""
    steps, weights, packing = tuple(steps), tuple(weights), tuple(packing)
    prices = load_prices()
    candidate_directory = None if candidate_directory is None else Path(candidate_directory)
    pack_deltas = None
    if candidate_directory is not None:
        encode_directory = candidate_directory / "encode"
        if encode_directory.exists() or encode_directory.is_symlink():
            encode20.catalog(encode_directory)
            pack_deltas = measured_pack_savings()

    def compile_mode(mode, limits=(PD_CAPACITY, PD_CAPACITY), *, fast_pack=False):
        graph = lower(steps, capacities, weights, packing, simd, arithmetic=arithmetic, row_policy=row_policy,
                      mode=mode, budget=limits, reuse_activation=reuse_activation, fast_pack=fast_pack,
                      candidate_directory=candidate_directory)
        candidate_images, _ = graph.candidate_catalog(candidate_directory)
        for symbol in images.keys() & candidate_images.keys():
            if images[symbol] != candidate_images[symbol]:
                raise ValueError(f"conflicting W20 image {symbol}")
        census = resident_census(graph, dict(images) | candidate_images, reserved)
        pack_savings = calibrated_pack_savings(graph, pack_deltas) if fast_pack else (0, 0)
        return Candidate(mode, graph, census, calibrated_savings(graph, prices), fast_pack, pack_savings)

    def compile_fast(legacy):
        if any(isinstance(cmd, Launch) and cmd.kernel == stream16.PACK and encode20.supports(cmd.arguments[-1])
               for step in legacy.graph.plan.steps for cmd in step.commands):
            return compile_mode(legacy.mode, fast_pack=True)
        return None

    decision = select(compile_mode, budget, build_fast=compile_fast if pack_deltas is not None else None)
    provisional = decision.candidate
    selected = compile_mode(provisional.mode, decision.budget, fast_pack=provisional.fast_pack)
    if ((selected.graph.plan.steps, selected.graph.plan.capacities, selected.graph.weights,
         selected.resident_bytes, selected.projection_savings_ns, selected.pack_savings_ns)
            != (provisional.graph.plan.steps, provisional.graph.plan.capacities, provisional.graph.weights,
                provisional.resident_bytes, provisional.projection_savings_ns, provisional.pack_savings_ns)):
        raise ValueError("fitting W20 route changed when compiled under the requested budget")
    selected.graph.fit(selected.resident_bytes)
    alternatives = tuple(selected if item is provisional else item for item in decision.candidates)
    return replace(decision, candidate=selected, candidates=alternatives,
                   image_directory=str(candidate_directory.resolve()) if candidate_directory is not None else None,
                   pack_ledger_sha256=PACK_LEDGER if pack_deltas is not None else None)
