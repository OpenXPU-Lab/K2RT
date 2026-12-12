"""Projection and attention cost from a serialized v0.2 plan, independent of model names."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite, prod
from pathlib import Path
import json


def estimate(plan, bandwidth_gbs, compute_gflops):
    if plan["schema"] != "k2rt.graph.plan.v02":
        raise ValueError("expected a specialized v0.2 plan")
    if not all(isfinite(x) and x > 0 for x in (bandwidth_gbs, compute_gflops)):
        raise ValueError("positive finite decimal GB/s and GFLOP/s required")
    tensors = plan["tensors"]
    weights, caches = {}, {}
    projections = attention = 0
    covered, omitted = Counter(), Counter()
    for command in plan["commands"]:
        for _, op, inputs, _ in command["source_nodes"]:
            if op == "linear_q8":
                activation, weight = inputs
                *axes, columns = tensors[activation]["shape"]
                rows, blocks, packet = tensors[weight]["shape"]
                if packet != 34 or blocks * 32 != columns or tensors[weight]["dtype"] != "u8":
                    raise ValueError("projection disagrees with Q8_0 packed storage")
                projections += 2 * prod(axes) * columns * rows
                weights[weight] = tensors[weight]["logical_bytes"]
            elif op in ("attention_scores", "attention_values"):
                main, cache = (tensors[name] for name in inputs)
                positions, kv_heads, width = cache["shape"]
                if op == "attention_scores":
                    count, heads, dim = main["shape"]
                    if dim != width:
                        raise ValueError("inconsistent Q/K head dimension")
                else:
                    heads, count, columns = main["shape"]
                    if columns != positions:
                        raise ValueError("inconsistent weight/V position axis")
                if kv_heads <= 0 or heads % kv_heads:
                    raise ValueError("inconsistent grouped-query head count")
                attention += 2 * heads * count * positions * width
                caches[inputs[1]] = cache["logical_bytes"]
            else:
                omitted[op] += 1
                continue
            covered[op] += 1
    if not covered:
        raise ValueError("no supported work in this plan")
    packed, kv = sum(weights.values()), sum(caches.values())
    payload = packed + kv
    ops = projections + attention
    if not payload or not ops:
        raise ValueError("zero-size workload")
    memory_ms = payload / (bandwidth_gbs * 1e6)
    compute_ms = ops / (compute_gflops * 1e6)
    return dict(plan_identity=plan["identity"], symbols=plan["symbols"], covered_operations=dict(covered),
                omitted_operations=dict(omitted), projection_flops=projections, rectangular_qk_pv_flops=attention,
                distinct_packed_weight_bytes=packed, distinct_kv_bytes=kv, intensity_flop_per_B=ops/payload,
                assumed_bandwidth_GB_s=bandwidth_gbs, assumed_equivalent_compute_GFLOP_s=compute_gflops,
                balance_point_GFLOP_s=bandwidth_gbs*ops/payload, bandwidth_component_ms=memory_ms,
                compute_component_ms=compute_ms, ideal_component_floor_ms=max(memory_ms, compute_ms),
                physical_device_ms=None,
                assumptions="One multiply-add is two operations. Count the dense rectangular QK/PV contractions in the CPU graph before masking. Count each projection weight and attention K/V array once with perfect query-head reuse. Assume these operands come from HBM; omit writes, intermediates, dequantization, other operators, launch and communication. The equivalent compute rate must apply to this numerical contract. The maximum of the two component times assumes overlap.")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--gb-s", type=float, required=True)
    p.add_argument("--gflop-s", type=float, required=True)
    args = p.parse_args()
    print(json.dumps(estimate(json.loads(args.plan.read_bytes()), args.gb_s, args.gflop_s), indent=2))
