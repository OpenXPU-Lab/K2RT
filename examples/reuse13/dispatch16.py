# SPDX-License-Identifier: Apache-2.0
"""Calibrated resident fan-out on one logical card, with striped and no-reuse controls."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.dispatch import Binding, Task, schedule
from compiler.portfolio import Limits, Offer, Op, Registry, View as Layout, digest
from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from compiler.v04.stream16 import PACK, PRODUCT, prepare_stream_weights, packed_reference
from compiler.v04.stream16_coalesce import fanout
from examples.reuse13.stream16_run import (fixture, stream_plan, parse_grants, STREAM_PINS, require,
                                         NO_ACTIVITY, digest as sha)
from runtime.native import Native, counter_delta

HISTORY = "3834fa91f1ee8d972c096dd76473d604fb2a618bb5b1adde5e3113d19fd8f4fc"
CONTRACT = "paired-k32-left-fold"
ORDER = ("striped", "placed", "shared", "shared", "placed", "striped") * 3


def plan(path, width=256):
    return _plan(path.read_bytes(), width)


def _plan(raw, width):
    require(sha(raw) == HISTORY, "stale fanout timing history")
    rows = json.loads(raw)
    group = {}
    limits = Limits(digest(STREAM_PINS), frozenset(("cl", "sdnn")), frozenset((CONTRACT,)), (128 << 20,)*2)
    for r in rows:
        _, k, n = r["shape"]
        mode, pd = r["mode"], r["pd"]
        op = Op("gemv", (1, k, n), "q8_0" if mode == 16 else "q4_0", digest([mode, k, n, r["output"]]))
        pool = "hbm" + str(pd)
        peak = tuple(((r["arena"] + 131071)//131072 + 1)*131072 if i == pd else 0
                     for i in range(len(limits.budget)))
        o = Offer("stream16", (op,), Layout("f32", pool), Layout("f32", pool), limits.hardware,
                  limits.capabilities, CONTRACT, peak, tuple(r["samples"]), r["proof"])
        domain_choices = group.setdefault((k, n, mode, r["output"]), [])
        require(pd == len(domain_choices), "calibration domain order")
        domain_choices.append(Binding(o, (pd_to_name(pd),)))
    jobs = list(group)
    require(len(jobs) == 8 and all(len(g) == 2 for g in group.values()), "incomplete calibration")
    tasks = [Task((), tuple(group[job]), job[-1]) for job in jobs]
    start = perf_counter_ns()
    result = schedule(tasks, limits, width=width)
    cost = perf_counter_ns() - start
    selected = [(item.task, group[jobs[item.task]].index(item.choice)) for item in result.timeline]
    stripe = [(i, i % 2) for i in range(len(jobs))]
    paths = dict(striped=stripe, placed=selected, shared=selected)
    return jobs, paths, result.finish_ns, cost


def pd_to_name(i):
    return f"domain-{i}"


FIT = "b2c6220a16bdbea071e19446908d71596d5f383d428a34390ecd5d6befa322c1"


def select(history, fit, native_pin):
    start = perf_counter_ns()
    events = history.read_bytes()
    jobs, paths, _, search = _plan(events, 4)
    entries = json.loads(events)
    raw = fit.read_bytes()
    require(sha(raw) == FIT, "untrusted graph calibration")
    data = json.loads(raw)
    r = data["report"]
    require(data["native"] == native_pin and r["calibration"] == HISTORY and
            digest(paths) == digest(r["plans"]) and counts(jobs, paths) == data["queues"] and
            tuple(row[0] for row in r["runs"]) == ORDER, "stale graphs or incomplete comparison")
    source, target = Layout("fp32", "replicated"), Layout("fp32", "distributed")
    region = tuple(Op("gemv", (1,k,n), "q8_0" if mode == 16 else "q4_0", digest(job))
                   for job in jobs for k,n,mode,_ in (job,))
    caps = frozenset(("sdnn","cl"))
    reg = Registry()
    for arm, route in paths.items():
        peaks = [0,0]
        for idx,pd in route:
            row = entries[idx+pd*len(jobs)]
            require(row["pd"] == pd and row["output"] == jobs[idx][-1], "placement identity")
            peaks[pd] += ((row["arena"]+131071)//131072+1)*131072
        samples = tuple(ns for name,ns,_,_ in r["runs"] if name == arm)
        offer = Offer(arm,region,source,target,native_pin,caps,CONTRACT,tuple(peaks),samples,FIT)
        reg.register(offer,lambda arm=arm: (arm,paths[arm]))
    choice = reg.choose(region,source,target,Limits(native_pin,caps,frozenset((CONTRACT,)),(128<<20,)*2))
    ((name,route),) = choice.invoke()
    return jobs,{name:route},choice.record(),search,perf_counter_ns()-start


def counts(jobs, paths, order=ORDER):
    queue = [0, 0]
    for name in order:
        seen = set()
        for i, pd in paths[name]:
            k = jobs[i][0]
            queue[pd] += 1 if name == "shared" and (pd, k) in seen else 2
            seen.add((pd, k))
    return queue


def run(args):
    selected = None
    if args.fit:
        jobs, paths, selected, setup, total = select(args.history, args.fit, args.native_sha256)
        predicted = selected["score_ns"]
        order = tuple(paths) * 12
    else:
        jobs, paths, predicted, setup = plan(args.history)
        order, total = ORDER, None
    require(sha(args.native.read_bytes()) == args.native_sha256, "native identity")
    grants, _ = parse_grants(args.grants, {0, 1})
    images = {name: (args.images / (name + ".bin")).read_bytes() for name in STREAM_PINS}
    require({k: sha(v) for k, v in images.items()} == STREAM_PINS, "admission")
    sources, data, branches, checks = {}, {}, {}, {}
    for i, (k, n, mode, expected) in enumerate(jobs):
        x, model = fixture(k, n, mode)
        w = prepare_stream_weights(model.ggml(), n, k, mode)
        for pd in sorted({p for route in paths.values() for idx, p in route if idx == i}):
            source = View(pd, 0 if k == 2048 else 1, 0, len(x))
            require(sources.setdefault(source, x) == x, "shared input identity")
            pair, arena, initial, output, guards, _, _ = stream_plan(source, w)

            def remap(v):
                return replace(v, allocation=2+i) if isinstance(v, View) and v.allocation == 2 else v
            data[remap(arena)] = initial
            checks[i, pd] = remap(output), tuple(map(remap, guards)), expected
            branches[i, pd] = tuple(replace(c, arguments=tuple(map(remap, c.arguments))) for c in pair)
    data.update(sources)
    caps = {(v.owner, v.allocation): v.size for v in data}
    actual = [sum((v.size+131071)//131072*131072 for v in data if v.owner == pd) for pd in (0, 1)]
    require(len(caps) == len(data) and max(actual) <= 256 << 20, "control plus candidate allocation")
    graphs = {name: fanout([branches[key] for key in route], caps, reuse=name == "shared")
              for name, route in paths.items()}
    measured = []
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    try:
        native.open(grants)
        for v, raw in data.items():
            native.allocate(v.owner, v.allocation, v.size)
            native.upload(v, raw)
        for pd in (0, 1):
            for name, kernel, engine in (("pack", PACK, "cl"), ("product", PRODUCT, "sdnn")):
                native.bind(pd, kernel, dict(sha256=STREAM_PINS[name], pc=0), images[name], engine=engine)
        for graph, _ in graphs.values():
            native.prevalidate(graph)
        for name in order:
            graph, records = graphs[name]
            # Poison every logical result before each replay. These diagnostic
            # transfers and validation reads are outside the resident interval.
            for key in paths[name]:
                y = checks[key][0]
                native.upload(y, b"\xa5" * y.size)
            before = native.report()
            start = perf_counter_ns()
            native.execute(graph)
            elapsed = perf_counter_ns() - start
            after = native.report()
            delta = counter_delta(before, after)
            fences = sum(isinstance(c, Wait) for c in graph)
            require(delta["launches"] == delta["launch_attempts"] == len(graph)-fences
                    and delta["waits"] == fences and all(delta[k] == 0 for k in NO_ACTIVITY)
                    and not any(after[k] for k in ("pending_mask", "ambiguous_mask", "failed")), "retirement")
            for x, a, s, g in records:
                require((native.download(a), native.download(s)) == packed_reference(sources[x], g), "producer")
            for key in paths[name]:
                y, guards, expected = checks[key]
                require(all(native.download(v) == GUARD for v in guards) and
                        sha(native.download(y)) == expected, "wrong consumer or extent")
            measured.append([name, elapsed, delta["launches"], delta["waits"]])
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "owner not retired")
    return dict(event="dispatch16_pass", plans=paths, expected=counts(jobs, paths, order),
                selection=selected, full_planning_ns=total,
                calibration=HISTORY, estimated_ns=predicted, planning_ns=setup,
                combined_page_bytes=actual, runs=measured,
                median_ns={n: median(v for arm, v, *_ in measured if arm == n) for n in paths})


if __name__ == "__main__":
    cli = ArgumentParser()
    for key in ("native", "grants", "images", "history"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--fit", type=Path)
    cli.add_argument("--native-sha256", required=True)
    print(json.dumps(run(cli.parse_args())), flush=True)
