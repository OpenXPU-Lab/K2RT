"""Compile and deploy a real MiniCPM attention/MLP block on isolated Mock lanes."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from platform import platform, python_version
from time import perf_counter_ns

import numpy as np

from compiler.v02 import Compiler, MockExecutor, execute_cpu, placement_options, plan_placement
from examples.model_v02.model import Checkpoint, build_graph
from examples.model_v02.oracle import Oracle
from runtime.scheduler.chain import DomainBudget, HostIO, HostLink


CHECKPOINT_SHA256 = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
TRACE = ("layer0.q_rope", "layer0.probability", "layer0.attention", "layer0.attention_residual")


def sha(data):
    return sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def difference(actual, expected):
    require_same_shape = actual.shape == expected.shape
    if not require_same_shape or not np.all(np.isfinite(actual) == np.isfinite(expected)):
        raise ValueError("mismatched tensor shape or finite mask")
    domain = np.isfinite(expected)
    if not np.array_equal(actual[~domain], expected[~domain]):
        raise ValueError("mismatched non-finite values")
    a, b = actual[domain].astype(np.float64), expected[domain].astype(np.float64)
    delta = a - b
    return {"shape": actual.shape, "elements": actual.size, "actual_sha256": sha(actual), "reference_sha256": sha(expected),
            "max_abs": float(np.max(np.abs(delta), initial=0)),
            "rmse": float(np.sqrt(np.mean(delta**2))) if len(delta) else 0.0,
            "relative_l2": float(np.linalg.norm(delta) / max(np.linalg.norm(b), np.finfo(np.float64).tiny)),
            "equal_value": bool(np.array_equal(actual, expected)), "equal_bytes": actual.dtype == expected.dtype and sha(actual) == sha(expected)}


def reference_block(oracle, hidden, positions, previous):
    cfg = oracle.config
    root = "blk.0."
    x = hidden.astype(np.float64)
    result = {}

    def save(name, tensor):
        result["layer0." + name] = tensor
        return tensor

    norm = save("attn_norm", oracle.rms(x, root + "attn_norm.weight"))
    q = save("attn_q", oracle.project(norm, root + "attn_q"))
    k = save("attn_k", oracle.project(norm, root + "attn_k"))
    v = save("attn_v", oracle.project(norm, root + "attn_v"))
    q = save("q_layout", q.reshape(-1, cfg.heads, cfg.head_dim))
    k = save("k_layout", k.reshape(-1, cfg.kv_heads, cfg.head_dim))
    v = save("v_layout", v.reshape(-1, cfg.kv_heads, cfg.head_dim))
    q = save("q_rope", oracle.phase(q, positions))
    k = save("k_rope", oracle.phase(k, positions))
    k = save("k_cache", np.vstack((previous[0], k)))
    v = save("v_cache", np.vstack((previous[1], v)))
    repeat = cfg.heads // cfg.kv_heads
    scores = save("scores", np.einsum("thd,shd->hts", q, np.repeat(k, repeat, axis=1)) * cfg.attention_scale)
    masked = save("masked", np.where(np.arange(len(k))[None, :] <= positions[:, None], scores, -np.inf))
    prob = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
    prob = save("probability", prob / np.sum(prob, axis=-1, keepdims=True))
    attention = save("attention_layout", oracle.attention(q, k, v, positions))
    save("attention", attention.reshape(-1, cfg.heads, cfg.head_dim))
    projected = save("attn_output", oracle.project(attention, root + "attn_output"))
    x = save("attention_residual", x + projected)
    norm = save("ffn_norm", oracle.rms(x, root + "ffn_norm.weight"))
    gate = save("ffn_gate", oracle.project(norm, root + "ffn_gate"))
    gate = save("silu", gate * (0.5 + 0.5 * np.tanh(gate * 0.5)))
    up = save("ffn_up", oracle.project(norm, root + "ffn_up"))
    gated = save("swiglu", gate * up)
    down = save("ffn_down", oracle.project(gated, root + "ffn_down"))
    save("output", x + down)
    return result


def check_bitwise(outputs, reference):
    values = {name: difference(array, reference[name]) for name, array in outputs.items()}
    if not all(x["equal_bytes"] for x in values.values()):
        raise AssertionError("placement or fusion changed the model output bytes")
    return values


def negative(thunk):
    try:
        thunk()
    except MemoryError as exc:
        return str(exc)
    raise AssertionError("infeasible placement was admitted")


def save(output, name, data):
    (output / name).write_text(dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_case(name, checkpoint, independent, interface, bindings, oracle_cache, output, repetitions):
    c = Compiler()
    g = interface.graph
    begin = perf_counter_ns()
    fused = c.compile(g, bindings, expose=TRACE)
    compile_cold = perf_counter_ns() - begin
    begin = perf_counter_ns()
    assert c.compile(g, bindings, expose=TRACE) is fused
    compile_hit = perf_counter_ns() - begin
    plain = c.compile(g, bindings, expose=TRACE, fuse=False)
    observed = c.compile(g, bindings, expose=tuple(node.name for node in g.nodes), fuse=False)
    direct = execute_cpu(observed, bindings)
    candidate = execute_cpu(fused, bindings)
    unfused = execute_cpu(plain, bindings)
    exact_fusion = check_bitwise(candidate.outputs, unfused.outputs)
    exact_trace = check_bitwise(candidate.outputs, direct.outputs)
    expected = reference_block(Oracle(checkpoint), bindings["hidden"], bindings["position_ids"], oracle_cache)
    oracle = {}
    for key, actual in direct.outputs.items():
        ref = expected[key]
        np.testing.assert_allclose(actual, ref, rtol=2e-4, atol=3e-5, err_msg=key)
        oracle[key] = difference(actual, ref)
    llama = np.fromfile(independent / "l_out-0.f32", dtype="<f4").reshape(-1, checkpoint.config.hidden)
    cpp = difference(candidate.outputs[interface.output], llama)
    if cpp["relative_l2"] > 0.03:
        raise AssertionError("real block diverged from separately executed llama.cpp CPU")

    link = HostLink(4093, 790_000_000, 790_000_000, chunk_overhead_ns=400)
    io = HostIO(12_000_000_000, 12_000_000_000, copy_overhead_ns=200)
    unrestricted = (DomainBudget(64 << 20, reserved=4096),) * 2
    constrained = (DomainBudget(37 << 20, reserved=1 << 20),) * 2
    begin = perf_counter_ns()
    every = placement_options(fused, unrestricted, host_link=link, host_io=io)
    allowed = placement_options(fused, constrained, host_link=link, host_io=io)
    planning_ns = perf_counter_ns() - begin
    if not allowed or any(len(set(p.domains)) != 2 for p in allowed):
        raise AssertionError("constrained budgets must force an actual split")
    arm_specs = {
        "all_pd0": (unrestricted, next(p for p in every if set(p.domains) == {0})),
        "all_pd1": (unrestricted, next(p for p in every if set(p.domains) == {1})),
        "constrained_auto": (constrained, allowed[0]),
        "constrained_reverse": (constrained, next(p for p in allowed if p.domains[0] != allowed[0].domains[0])),
    }
    actual_runs, sample = {}, {}
    for arm, (budget, assigned) in arm_specs.items():
        actual_runs[arm] = []
        with MockExecutor(fused, budget, placement=assigned.domains, host_link=link, host_io=io) as mock:
            expected_domains = set(assigned.domains)
            if {i[1] for i in mock.identities} != expected_domains:
                raise AssertionError("unexpected address-space identity")
            for index in range(repetitions):
                inference = mock.run(bindings)
                checks = check_bitwise(inference.outputs, candidate.outputs)
                metrics = inference.metrics
                if tuple(metrics["pd_dispatches"]) != tuple(assigned.domains.count(pd) for pd in (0, 1)):
                    raise AssertionError("wrong domain performed a compiled command")
                if len(expected_domains) == 2 and not (0 < metrics["peak_host_staging_bytes"] <= link.staging_bytes and
                                                       metrics["handoff_chunks"] > 0):
                    raise AssertionError("the split did not execute the bounded host relay")
                actual_runs[arm].append({"pair_id": f"{name}-{index:02d}", "run_id": f"{name}-{arm}-{index:02d}",
                                         "metrics": metrics, "outputs": checks})
                if arm == "constrained_auto" and index == 0:
                    sample = inference.outputs
            save(output, f"{name}-{arm}-receipt.json", {"owners": mock.identities, "placement": mock.deployment.report(),
                                                        "runs": actual_runs[arm]})

    no_link = negative(lambda: plan_placement(fused, constrained, host_io=io))
    too_small = negative(lambda: plan_placement(fused, (DomainBudget(1),) * 2, host_link=link, host_io=io))
    save(output, f"{name}-fused-plan.json", fused.report())
    save(output, f"{name}-unfused-plan.json", plain.report())
    save(output, f"{name}-diagnostic-plan.json", observed.report())
    np.savez_compressed(output / f"{name}-tensors.npz", **{f"input.{k}": v for k, v in bindings.items()},
                        **{f"cpu.{k}": v for k, v in direct.outputs.items()}, **{f"fp64.{k}": v for k, v in expected.items()},
                        **{f"dual.{k}": v for k, v in sample.items()}, **{"llama.layer0.output": llama})
    save(output, f"{name}-measurements.json", {"compile_cold_ns": compile_cold, "compile_cache_hit_ns": compile_hit,
                                              "placement_enumeration_wall_ns": planning_ns, "inputs": {name: sha(arr) for name, arr in bindings.items()},
                                              "unrestricted_options": [p.report() for p in every], "constrained_options": [p.report() for p in allowed],
                                              "cpu_dispatch_metrics": {"fused": candidate.metrics, "plain": unfused.metrics,
                                                                       "fully_observed": direct.metrics},
                                              "fusion_difference": exact_fusion, "diagnostic_difference": exact_trace,
                                              "fp64_difference": oracle, "llama_cpp_cpu_difference": cpp,
                                              "negative_controls": {"without_host_relay": no_link, "too_small": too_small},
                                              "arm_runs": {arm: [run["run_id"] for run in runs] for arm, runs in actual_runs.items()}})
    print(f"{name} PASS {len(plain.commands)} -> {len(fused.commands)} dispatches, {len(allowed)} legal constrained splits", flush=True)
    return candidate.outputs, expected


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--llama-cpu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("at least one cold and one warm observation required")
    digest = sha256()
    with args.checkpoint.open("rb") as source:
        for chunk in iter(lambda: source.read(4 << 20), b""):
            digest.update(chunk)
    identity = digest.hexdigest()
    if identity != CHECKPOINT_SHA256:
        parser.error("checkpoint SHA-256 differs from the real MiniCPM fixture")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = Checkpoint(args.checkpoint)
    graph = build_graph(checkpoint, block=0)
    frozen = loads((Path(__file__).parent.parent / "model_v02" / "minicpm_fixture.json").read_text("utf-8"))
    prompt = [int(x) for x in (args.llama_cpu / "prompt.txt").read_text("utf-8").split()]
    if prompt != frozen["prompt"]:
        raise ValueError("independent CPU tokens differ from frozen prompt")
    generated = [int(x) for x in (args.llama_cpu / "generated.txt").read_text("utf-8").split()]
    cfg = checkpoint.config
    empty = np.empty((0, cfg.kv_heads, cfg.head_dim), dtype=np.float32)
    prefill = args.llama_cpu / "step-0"
    decode = args.llama_cpu / "step-1"
    embedding = Oracle(checkpoint).weight_rows
    head = np.fromfile(prefill / "embd.f32", dtype="<f4").reshape(len(prompt), cfg.hidden)
    np.testing.assert_array_equal(head, embedding("token_embd.weight", prompt).astype(np.float32))
    activation = np.fromfile(decode / "embd.f32", dtype="<f4").reshape(1, cfg.hidden)
    np.testing.assert_array_equal(activation, embedding("token_embd.weight", [generated[0]]).astype(np.float32))
    a, o = run_case("prefill", checkpoint, prefill, graph,
                    {"hidden": head, "position_ids": np.arange(len(prompt), dtype=np.int32), "k0": empty, "v0": empty},
                    (empty, empty), args.output, args.repetitions)
    k, v = graph.cache_outputs[0]
    run_case("decode", checkpoint, decode, graph,
             {"hidden": activation, "position_ids": np.array([len(prompt)], np.int32), "k0": a[k], "v0": a[v]},
             (o[k], o[v]), args.output, args.repetitions)
    save(args.output, "identity.json", {"checkpoint_sha256": identity, "model_config": asdict(cfg),
                                      "model_scope": "MiniCPM5-2B real block 0", "prompt": prompt, "decode_token": generated[0],
                                      "platform": platform(), "python": python_version(), "numpy": np.__version__,
                                      "scope": "offline CPU and CPU-backed isolated Mock, synchronous input-to-output wall clock",
                                      "reference": "float64 direct tensor evaluation plus independent llama.cpp CPU trace"})


if __name__ == "__main__":
    main()
