"""Run a compiled graph through the capacity-aware dual-domain CPU mock queue."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

from run import compile_graph, digest, digits, require, write_json
from compiler.v01.chain_adapter import adapt_chain
from runtime.scheduler.chain import DomainBudget, HostIO, HostLink, plan_chain
from runtime.scheduler.host_stream import ChainRequest, HostStream


LINK = HostLink(staging_bytes=192, d2h_bytes_per_second=800_000_000,
                h2d_bytes_per_second=600_000_000, chunk_overhead_ns=100)
HOST_IO = HostIO(1_000_000_000, 1_000_000_000)
CAPACITY = {"split": 5632, "local": 8192}


def run_arm(chain, activation, expected, hidden, name):
    budgets = (DomainBudget(CAPACITY[name]),) * 2
    if name == "split":
        try:
            plan_chain(budgets, chain.stages, len(activation), host_io=HOST_IO)
        except MemoryError as error:
            local = str(error)
        else:
            raise ValueError("small capacity unexpectedly permits a local chain")
    else:
        local = None

    lanes, completed = {}, []

    def queue():
        return chain.queue(budgets, host_link=LINK, host_io=HOST_IO, lanes=lanes)

    def execute(owner, request):
        result = ChainRequest.execute(owner, request)
        # The owner call has settled all lane work before these snapshots.
        completed.append((result, {pd: dict(lane.counters) for pd, lane in lanes.items()}))
        return digest(result[0])

    request = chain.request(activation)
    stream = HostStream(queue, execute, capacity=2)
    try:
        tickets = stream.submit_batch((request, request))
        require(tickets[-1].wait(timeout=20) == digest(expected) and len(completed) == 2,
                "host tail wait did not settle both requests")
        fifo = stream.stats()
        require((fifo["accepted"], fifo["completed"], fifo["failed"], fifo["not_dispatched"]) == (2, 2, 0, 0),
                "host FIFO receipt mismatch")
    finally:
        stream.close()

    all_stages = {pd: lane.stages_executed for pd, lane in lanes.items()}
    teardown = {pd: lane.counters for pd, lane in lanes.items()}
    weights, paths = ((4160, 2048), (0, 1)) if name == "split" else ((6208, 0), (0, 0))
    live = {pd: counters["live"] for pd, counters in completed[-1][1].items()}
    require(tuple(live[pd] for pd in sorted(live)) == weights, "warm graph weights not resident")
    for pd, counters in teardown.items():
        require(counters["live"] == 0 and counters["allocations"] == counters["frees"], "PD leases leaked")
        require(lanes[pd].closed, "mock domain owner remains open")
    phases, raw = {}, {}
    for i, ((output, plan, observed), snapshot) in enumerate(completed):
        phase = ("cold", "warm")[i]
        require(output == expected and len(output) == 1024, "fixed digit model scores differ from oracle")
        require(plan.domains == paths and plan.new_weight_bytes == (weights if i == 0 else (0, 0)) and
                tuple(snapshot[pd]["peak"] for pd in sorted(snapshot)) == plan.peak_bytes, "route or peak bookkeeping")
        require(observed["stages_completed"] == 2 and
                tuple(c["launches"] for _, c in sorted(snapshot.items())) == ((i+1, i+1) if name == "split" else (2*i+2, 0)),
                "scheduled launches mismatch")
        if name == "split":
            require(len(plan.handoffs) == 1 and plan.handoffs[0].payload_bytes == len(hidden) and
                    (observed["handoff_chunks"], observed["peak_host_staging_bytes"]) == (3, 192), "host staged handoff geometry")
            require((observed["h2d_bytes"], observed["d2h_bytes"]) ==
                    ([4672, 2560] if i == 0 else [512, 512], [512, 1024]), "dual-domain byte accounting")
            first, second = all_stages[0][i], all_stages[1][i]
        else:
            require(not plan.handoffs and observed["handoff_chunks"] == 0 and observed["peak_host_staging_bytes"] == 0,
                    "local control performed a cross-domain handoff")
            require((observed["h2d_bytes"], observed["d2h_bytes"]) ==
                    ([6720, 0] if i == 0 else [512, 0], [1024, 0]), "local byte accounting")
            first, second = all_stages[0][2*i:2*i+2]
        require(first["output_sha256"] == second["input_sha256"] == digest(hidden), "hidden byte chain mismatch")
        phases[phase] = {"plan": asdict(plan), "observed": observed, "mock_lane_snapshot": snapshot,
                         "hidden_producer": first, "hidden_consumer": second}
        raw[phase] = output
    if name == "split":
        require([size for kind, size in lanes[0].events if kind == "d2h"] == [192, 192, 128] * 2 and
                [size for kind, size in lanes[1].events if kind == "h2d"] == [2048] + [192, 192, 128] * 2,
                "mock copied exact hidden transfer chunks")
    return raw, {"budget_bytes_per_mock_domain": CAPACITY[name], "no_link_rejection": local,
                 "phases": phases, "host_fifo": fifo, "tail_ticket_sequence": tickets[-1].sequence,
                 "caller_host_tail_waits": 1, "post_close": teardown,
                 "lane_events": {pd: lane.events for pd, lane in lanes.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "require a new empty output directory")
    graph, payloads, expected, intermediates, source = digits()
    plan = compile_graph(graph)
    chain = adapt_chain(plan, {v: payloads[v] for v in graph.constants})
    arms = {}
    for name in CAPACITY:
        outputs, arms[name] = run_arm(chain, payloads[chain.input_name], expected["scores"], intermediates["hidden"], name)
        for phase, blob in outputs.items():
            (args.out / f"{name}-{phase}.i32").write_bytes(blob)
        print(name, "PASS", arms[name]["phases"]["cold"]["plan"]["domains"], "1024 exact output bytes", flush=True)
    (args.out / "oracle-hidden.i8").write_bytes(intermediates["hidden"])
    (args.out / "oracle-scores.i32").write_bytes(expected["scores"])
    write_json(args.out / "compiler-plan.json", plan.report())
    write_json(args.out / "summary.json", {"status": "pass", "mode": "typed graph on bounded CPU-only independent PD mock lanes",
               "source": source, "compiled_stages": [asdict(s) for s in chain.stages],
               "weight_sha256": {stage: digest(data) for stage, data in chain.packed_constants},
               "oracle_hidden_sha256": digest(intermediates["hidden"]), "oracle_scores_sha256": digest(expected["scores"]),
               "assumed_mock_cost_model": {"host_link": asdict(LINK), "host_io": asdict(HOST_IO),
                                           "stage_compute_ns": chain.stages[0].compute_ns},
               "results": arms, "observed_device_events": None, "observed_device_kernel_launches": None})


if __name__ == "__main__":
    main()
