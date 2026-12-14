# SPDX-License-Identifier: Apache-2.0
"""Run one independently measured resident Q4_0 MLP through Portfolio."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
from time import perf_counter_ns

from compiler.lowbit import mlp35
from compiler.lowbit.capacity import Budget, Pool
from compiler.lowbit.cost36 import Price, Trial
from compiler.platform.execution_audit22 import Placement
from compiler.platform.mixed35 import Node, Tensor
from compiler.portfolio import Limits, digest
from runtime.q4_mlp35 import COMMUNITY_CONTRACT, H, I, X_BYTES


REPORT = "k2rt.mlp37.worker.v1"
REPLAY = "k2rt.mlp37.replay.v1"
NUMERIC = "k2rt.mlp37.numeric.v1"
SCHEMA = "k2rt.mlp37.portfolio.v1"
SCOPE = ("pd", "case", "shape", "manifest_sha256", "expected_y_sha256", "worker_sha256", "native_sha256",
         "owner_sha256", "xre_sha256", "stack_sha256", "elf_sha256", "contract", "runtime_sha256",
         "inputs_sha256", "implementation", "program_sha256", "packed_weights_sha256", "image_sha256", "recipe")
SAMPLES = ((0, "warmup", "graph"), (0, "warmup", "host"),
           (1, "sample", "graph"), (1, "sample", "host"),
           (2, "sample", "host"), (2, "sample", "graph"),
           (3, "sample", "graph"), (3, "sample", "host"),
           (4, "sample", "host"), (4, "sample", "graph"))
ARCHIVES = ("precision", "timing", "numeric", "precision-replay", "timing-replay")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pin(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def bit_hash(data):
    return sha256(data).hexdigest()


def read_pinned(pair):
    filename, expected = pair
    path = Path(filename)
    check(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
          and 0 < path.stat().st_size <= 1 << 20 and pin(expected), "canonical external JSON pin required")
    payload = path.read_bytes()
    check(0 < len(payload) <= 1 << 20 and bit_hash(payload) == expected, f"invalid pin for {path.name}")

    def fields(items):
        obj = dict(items)
        check(len(obj) == len(items), "duplicate receipt field")
        return obj

    def constant(value):
        raise ValueError(f"nonfinite receipt value {value}")

    result = json.loads(payload, object_pairs_hook=fields, parse_constant=constant)
    check(type(result) is dict, "expected receipt object")
    return result, expected


def exact_number(value, expected):
    return type(value) is int and value == expected


def device(grant):
    fields = ("pd", "ordinal", "pci", "model")
    check(all(type(grant[k]) is int and grant[k] >= 0 for k in fields), "invalid qualified device identity")
    return tuple(grant[k] for k in fields)


def queue_counts(value, pd, count):
    check(type(value) is list and len(value) == 2
          and all(type(row) is list and len(row) == 8 and all(type(x) is int and x >= 0 for x in row) for row in value)
          and [sum(row) for row in value] == [count * (1 - pd), count * pd], "invalid physical queue evidence")
    return value


def native_io(kind):
    return (2 * X_BYTES + 128, X_BYTES + 128) if kind == "host" else (0, 0)


def inspect_archive(report, external_replay, report_sha, mode, schedule):
    count = 13 * len(schedule)
    pd = report["pd"]
    expected_y = report["expected_y_sha256"]
    check(type(pd) is int and pd in (0, 1) and report["schema"] == REPORT and report["mode"] == mode
          and report["passed"] is True and report["released"] is True and exact_number(report["close_rc"], 0)
          and report["price_eligible"] is False and report["shape"] == [1, H, I]
          and report["contract"] == COMMUNITY_CONTRACT and device(report["grant"])[0] == pd and pin(expected_y),
          f"invalid {mode} receipt identity")
    check(external_replay["schema"] == REPLAY and external_replay["passed"] is True
          and external_replay["price_eligible"] is False and external_replay["report_sha256"] == report_sha
          and exact_number(external_replay["pd"], pd) and external_replay["mode"] == mode
          and exact_number(external_replay["launches"], count) and exact_number(external_replay["waits"], len(schedule))
          and external_replay["y_sha256"] == expected_y, f"invalid independently replayed {mode} archive")
    verify_scope = ("manifest_sha256", "implementation", "program_sha256", "worker_sha256", "native_sha256",
                    "owner_sha256", "xre_sha256")
    check(all(pin(report[key]) for key in verify_scope)
          and all(pin(value) for key in ("inputs_sha256", "stack_sha256", "image_sha256", "elf_sha256",
                                        "runtime_sha256", "packed_weights_sha256") for value in report[key].values()),
          "missing weight, implementation or stack hashes")
    check(set(report["inputs_sha256"]) == {"g.bin", "u.bin", "d.bin", "x.bin"}
          and set(report["stack_sha256"]) == {"native", "owner", "xre"}
          and set(report["runtime_sha256"]) == {"mlp35", "q4_mlp35", "endpoint37"}
          and set(report["packed_weights_sha256"]) == {"gw", "gs", "uw", "us", "dw", "ds"}
          and len(report["image_sha256"]) == 10 and set(report["image_sha256"]) == set(report["elf_sha256"]),
          "incomplete measured provider inventory")
    counters = report["before_close"]
    setup = report["setup"]["native"]
    check(exact_number(counters["launches"], count) and exact_number(counters["launch_attempts"], count)
          and exact_number(counters["waits"], len(schedule))
          and all(counters[key] == setup[key] for key in ("allocations", "releases", "bindings",
                                                          "code_h2d_bytes", "code_d2h_bytes", "copy_bytes")),
          "native window counters changed")
    events = report["events"]
    check(type(events) is list and len(events) == len(schedule), "event inventory differs")
    deltas = [[0] * 8, [0] * 8]
    for index, (event, (pair, phase, kind)) in enumerate(zip(events, schedule, strict=True)):
        check(exact_number(event["index"], index) and exact_number(event["pair"], pair)
              and (event["phase"], event["kind"]) == (phase, kind)
              and event["post_sha256"]["y"] == expected_y and event["device_kernel_clock_ns"] is None,
              "event phase, precision or clock identity differs")
        elapsed = event["elapsed_ns"]
        check(type(elapsed) is int and elapsed > 0
              and (event["host_request_ns"], event["graph_submit_to_wait_ns"])
              == ((elapsed, None) if kind == "host" else (None, elapsed)), "host and graph timing boundaries differ")
        uploaded, downloaded = native_io(kind)
        delta = event["native_delta"]
        counts = dict(launch_attempts=13, launches=13, waits=1, h2d_bytes=uploaded, d2h_bytes=downloaded,
                      copy_bytes=0, allocations=0, releases=0, bindings=0, code_h2d_bytes=0, code_d2h_bytes=0)
        check(all(exact_number(delta[k], value) for k, value in counts.items()), "per-request native ledger differs")
        for pd_id, row in enumerate(queue_counts(event["physical_delta_by_queue"], pd, 13)):
            deltas[pd_id] = [old + add for old, add in zip(deltas[pd_id], row, strict=True)]
    check(queue_counts(report["window_delta_by_queue"], pd, count) == deltas, "window queue sums differ")


@dataclass(frozen=True)
class Evidence:
    precision: dict
    timing: dict
    pins: dict
    samples: tuple[Trial, ...]

    @property
    def proof(self):
        return digest((SCHEMA, self.pins))


def read_evidence(precision, timing, numeric, precision_replay, timing_replay):
    file_pairs = dict(precision=precision, timing=timing, numeric=numeric,
                      precision_replay=precision_replay, timing_replay=timing_replay)
    parsed = {key: read_pinned(pair) for key, pair in file_pairs.items()}
    pins = {key: value[1] for key, value in parsed.items()}
    p, t, n, pr, tr = (parsed[key][0] for key in file_pairs)
    check(len(set(pins.values())) == len(pins), "aliased archive evidence")
    inspect_archive(p, pr, pins["precision"], "precision", ((0, "precision", "host"),))
    inspect_archive(t, tr, pins["timing"], "timing", SAMPLES)
    check(all(p[key] == t[key] for key in SCOPE) and device(p["grant"]) == device(t["grant"])
          and p["setup"]["reserved_bytes"] == t["setup"]["reserved_bytes"]
          and p["setup"]["allocation_bytes"] == t["setup"]["allocation_bytes"]
          and t["precision_pins"] == dict(precision_report_sha256=pins["precision"], numeric_report_sha256=pins["numeric"]),
          "archive implementation or precision predecessor differs")
    check(n["schema"] == NUMERIC and n["passed"] is True and exact_number(n["pd"], p["pd"])
          and n["precision_report_sha256"] == pins["precision"] and n["manifest_sha256"] == p["manifest_sha256"],
          "independent numeric qualification differs")
    gold = p["events"][0]["post_sha256"]
    check(all(all(gold[name] == value for name, value in event["post_sha256"].items())
              for event in t["events"]), "timing readbacks differ from the precise result")
    samples = tuple(Trial(f"host-pair-{e['pair']}-event-{e['index']}", e["host_request_ns"], pins["timing"])
                    for e in t["events"] if (e["phase"], e["kind"]) == ("sample", "host"))
    check(len(samples) == 4, "four measured host requests required")
    return Evidence(p, t, pins, samples)


def check_live_binding(provider, x, evidence):
    session = provider.session
    recorded = evidence.precision
    check(session.live and session.pd == recorded["pd"] and device(session._grant) == device(recorded["grant"])
          and session.contract == recorded["contract"] and provider.implementation == recorded["implementation"]
          and provider.recipe == recorded["recipe"] and session.program_sha256 == recorded["program_sha256"]
          and dict(session.weights_sha256) == recorded["packed_weights_sha256"]
          and dict(session.image_sha256) == recorded["image_sha256"]
          and dict(session.stack_sha256) == recorded["stack_sha256"]
          and session.allocation_bytes == recorded["setup"]["allocation_bytes"]
          and session.resident_bytes == recorded["setup"]["reserved_bytes"]
          and bit_hash(x) == recorded["inputs_sha256"]["x.bin"], "live graph differs from the measured binding")


def compile_resident(provider, evidence, capacities):
    session = provider.session
    check(session.storage_verified, "Portfolio registration requires verified resident storage")
    budget = Budget(tuple(Pool(pd, *capacities[pd * 2:pd * 2 + 2]) for pd in (0, 1)))
    pd, ordinal, pci, model = device(evidence.precision["grant"])
    hardware = f"kl1/pd{pd}/ordinal{ordinal}/pci{pci}/model{model}"
    limits = Limits(hardware, provider.requires, frozenset((digest(provider.mlp.op),)), budget.limits, requests=1)
    x, y = Tensor("x", (1, H), "f32"), Tensor("y", (1, H), "f32")
    source, target = (("x", mlp35.HOST),), (("y", mlp35.HOST),)
    node = Node("mlp", provider.mlp.op, ("x",), y)
    graph = mlp35.resident_graph((node,), (x,), ("y",), limits, budget, (provider,), resident_key=evidence.proof)
    key = provider.cost_key(graph)
    scope = provider.scope(graph, 0, source, target)
    price = Price(key, scope, evidence.proof, evidence.samples, (), (0,) * len(budget.limits))
    provider.register(graph, 0, source, target, price)
    program = graph.compile(source, target)
    offer, = program.plan.offers
    step, = program.steps
    check(offer.recipe == provider.recipe and offer.setup_ns == 0 and step.binding is session
          and step.cost.price == price and step.placement is Placement.K200, "Portfolio selected an unexpected route")
    return program, offer, step, price


def run_selected(worker, provider, session, program, x, kind, evidence, capacities):
    check(kind == "host" and session is provider.session and program is session._program,
          "only the single host-facing precision invocation may use Portfolio")
    check_live_binding(provider, x, evidence)
    qualification = session.verify_storage()
    route, offer, step, price = compile_resident(provider, evidence, capacities)
    source_pin = evidence.precision["inputs_sha256"]["x.bin"]
    output_pin = evidence.precision["expected_y_sha256"]

    def admit(workload, proposed_offer, proposed_step):
        return (workload == route.workload and proposed_offer is offer and proposed_step is step
                and session.live and session.storage_verified and proposed_step.binding is session
                and proposed_step.cost.price == price)

    def validate(tensor, storage, data):
        pins = {"x": source_pin, "y": output_pin}
        return (tensor.name in pins and storage == mlp35.HOST and type(data) is bytes and len(data) == X_BYTES
                and bit_hash(data) == pins[tensor.name])

    native = session._native
    before = session._ready_report()
    calls = native.execution_calls
    start = perf_counter_ns()
    output, audits = route.execute({"x": x}, admission=admit, validate=validate)
    elapsed = perf_counter_ns() - start
    after = session._ready_report()
    check(native.execution_calls - calls == 1 and len(audits) == 1 and audits[0].passed
          and len(audits[0].events) == 1 and audits[0].events[0].placement is Placement.K200
          and audits[0].events[0].owner == session.owner_label, "Portfolio path did not execute one admitted operator")
    uploaded, downloaded = native_io("host")
    native_delta = worker.counters(before, after, dict(launch_attempts=13, launches=13, waits=1,
                                                        h2d_bytes=uploaded, d2h_bytes=downloaded), session.pd)
    event = audits[0].events[0]
    receipt = dict(schema=SCHEMA, workload=route.workload, recipe=offer.recipe, cost_key_sha256=price.key.sha256,
                   cost_scope_sha256=price.scope, proof_sha256=price.receipt, archive_sha256=evidence.pins,
                   candidates=1, host_samples_ns=[sample.wall_ns for sample in price.requests],
                   setup_ns=offer.setup_ns, selection_score_ns=route.plan.score_ns, execution_ns=elapsed,
                   plan=route.plan.record(),
                   qualification=qualification, audit=dict(operator=event.operator_id, placement=event.placement.value,
                                                          evidence_id=event.evidence_id, owner=event.owner))
    return output["y"], dict(kind="host", elapsed_ns=elapsed, native_before=before, native_after=after,
                             native_delta=native_delta, host_request_ns=elapsed, graph_submit_to_wait_ns=None,
                             device_kernel_clock_ns=None, portfolio=receipt)


def add_options(parser):
    """Add optional Portfolio inputs to the guarded worker's existing CLI."""
    for label in ARCHIVES:
        parser.add_argument("--portfolio-" + label, nargs=2, metavar=("ABS_JSON", "SHA256"))
    parser.add_argument("--portfolio-pools", nargs=4, type=int, metavar=("HBM0", "L30", "HBM1", "L31"))


def _pairs(args):
    return tuple(getattr(args, "portfolio_" + label.replace("-", "_")) for label in ARCHIVES)


def load(args):
    """Return the independently pinned route evidence and admitted capacity vector."""
    files = _pairs(args)
    if not any((*files, args.portfolio_pools)):
        return None
    capacities = args.portfolio_pools
    check(all(files) and capacities and len(capacities) == 4
          and all(type(value) is int and value >= 0 for value in capacities), "complete pinned archives and pools required")
    evidence = read_evidence(*files)
    check(args.mode == "precision" and args.pd == evidence.precision["pd"]
          and args.manifest_sha == evidence.precision["manifest_sha256"]
          and args.expected_y_sha == evidence.precision["expected_y_sha256"], "worker case differs from archived price")
    runtime_modules = {name: import_module(package) for name, package in (
        ("mlp35", "compiler.lowbit.mlp35"), ("q4_mlp35", "runtime.q4_mlp35"), ("endpoint37", "runtime.endpoint37"))}
    check({name: bit_hash(Path(module.__file__).read_bytes()) for name, module in runtime_modules.items()}
          == evidence.precision["runtime_sha256"], "current runtime differs from the priced archive")
    return evidence, tuple(capacities)


def main():
    """Replay the five compact archive proofs and print the request samples."""
    parser = argparse.ArgumentParser(description=main.__doc__, allow_abbrev=False)
    add_options(parser)
    args = parser.parse_args()
    files = _pairs(args)
    check(all(files) and args.portfolio_pools is None, "quote command takes the five archive JSON and SHA pairs")
    evidence = read_evidence(*files)
    print(json.dumps(dict(schema=SCHEMA, proof_sha256=evidence.proof, archive_sha256=evidence.pins,
                          pd=evidence.precision["pd"], recipe=evidence.precision["recipe"],
                          host_samples_ns=[sample.wall_ns for sample in evidence.samples]), sort_keys=True))


if __name__ == "__main__":
    main()
