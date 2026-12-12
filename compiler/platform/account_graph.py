"""Recompute per-request cost of an exported resident graph from both measured routes."""
import argparse
import json
from pathlib import Path
from statistics import median

from routes import require
from verify_routes import verify_routes


def contraction_work(ir):
    dims = ir["dims"]
    operations = 0
    weight_ids = set()
    for node in ir["nodes"]:
        if node["op"] == "linear":
            m, k = dims[node["x"]]
            n, w_k = dims[node["w"]]
            require(k == w_k and dims[node["y"]] == [m, n] and min(m, n, k) > 0,
                    "linear shape")
            operations += 2 * m * n * k
            weight_ids.add(node["w"])
    return operations, sum(4 * dims[i][0] * dims[i][1] for i in weight_ids)


def profile(folder):
    verified = verify_routes(folder)
    require(verified["backend"] == "sdk", "device receipt required")
    ir = json.loads((folder / "plan.json").read_bytes())["ir"]
    operations, weight_bytes = contraction_work(ir)
    arms = []
    counters = ("h2d_calls", "h2d_bytes", "h2d_ns", "d2h_calls", "d2h_bytes",
                "d2h_ns", "launches", "submit_ns", "waits", "wait_ns")
    for i in range(4):
        record = json.loads((folder / f"arm{i}.json").read_bytes())
        last = record["loaded"]
        requests = []
        for r in record["requests"]:
            start, end = r["begin"], r["end"]
            graph = r["graph_end"] - r["graph_begin"]
            domains = []
            for old, new in zip(last["pd"], r["after"]["pd"]):
                if new["pid"]:
                    delta = {k: new[k] - old[k] for k in counters}
                    require(all(v >= 0 for v in delta.values()), "nonmonotonic worker counter")
                    domains.append(dict(pd=new["pd"], **delta))
            requests.append(dict(wall_ns=end-start, graph_wall_ns=graph,
                                 outside_graph_ns=end-start-graph, domains=domains))
            last = r["after"]
        warm = median(r["wall_ns"] for r in requests[1:])
        arms.append(dict(route=record["route"], cold_ns=record["requests"][0]["end"]-record["begin"],
                         warm_median_ns=warm, warm_linear_gops_s=operations/warm,
                         once_h2d=[p["h2d_bytes"] for p in record["loaded"]["pd"]],
                         requests=requests))
    return dict(source_profile_sha256=verified["profile_sha256"], shape=ir["dims"][ir["result"]],
                linear_ops_per_request=operations, unique_fp32_weight_bytes=weight_bytes,
                ops_per_unique_weight_byte=operations/weight_bytes, arms=arms,
                storage_dtype="f32", internal_accumulator=None, physical_hbm_bytes=None,
                physical_busy_fraction=None,
                scope="One multiply plus one add counts as two. Work counts linear layers only. "
                      "Warm wall includes input and output. Worker clock deltas are per domain and "
                      "can overlap. Unique weight bytes describe the model, not observed HBM traffic.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(profile(p.parse_args().folder), indent=2, allow_nan=False))
