# SPDX-License-Identifier: Apache-2.0
"""Check the exported aggregate and recompute rates. Does not access a device."""
from pathlib import Path
from statistics import median
from math import isfinite
import json


def require(ok, why):
    if not ok:
        raise ValueError(why)


def replay(document):
    require(document["schema"] == "k2rt.gguf38.v1", "unexpected evidence version")
    summary = {}
    for name, layers in (("tiny", 22), ("llama2", 32)):
        model = document["models"][name]
        original, route, cpu = (model[k] for k in ("upstream", "route", "cpu"))
        require(original["logits"] == route["logits"] == model["natural"]["logits_sha256"]
                == model["rebuild"]["logits_sha256"], "device results disagree")
        require(len(cpu["tokens"]) == 16 and cpu["tokens"] == model["natural"]["tokens"],
                "different histories, compare only a shared prefix")
        require(len(document["prompt_ids"]) == 6 and original["text"] == route["text"], "request")
        require(all(v["gguf"] == cpu["gguf"] for v in
                    [original, route, model["natural"], model["rebuild"], *model["hot"]]), "model")
        ledger = route["dispatch"]
        require(not ledger["cpu_nodes_by_phase_op"], "unexpected compute placement")
        for phase, factor in (("pp", 1), ("tg", 15)):
            require(ledger["projected_by_phase"][phase] == factor * layers * 7, "projection count")
            writes = ledger["kv_writer_by_phase"][phase]
            require(writes["device"] == factor * layers * 2 and writes["host_legacy"] == 0,
                    "missing device KV write or host scatter")
        require(sum(ledger["successful_dispatch_paths"].values()) == ledger["graph_q4_projections"],
                "dispatch mismatch")
        require([x["arm"] for x in model["hot"]] == ["upstream", "route", "route", "upstream"], "order")
        summary[name] = {}
        for arm in ("upstream", "route"):
            runs = [row for row in model["hot"] if row["arm"] == arm]
            samples = []
            for run in runs:
                require(len(run["samples"]) == 3, "trial count")
                require(run["ggml_kunlun"] == model[arm]["ggml_kunlun"] and
                        run["q4_library"] == model[arm]["q4_library"], "backend drift")
                pd0, pd1 = run["queue_delta"]
                require(len(pd0) == len(pd1) == 8 and min(pd0) >= 0 and not any(pd1)
                        and sum(pd0) == 4 * sum(model["natural"]["queue_delta"][0]), "dispatch count")
                for pp, tg in run["samples"]:
                    require(all(isfinite(t) and t > 0 for t in (pp, tg)), "invalid timing")
                    samples.append((6000 / pp, 15000 / tg, pp, tg / 15, pp + tg))
            keys = ("prefill_tps", "decode_tps", "prompt_ms", "step_ms", "model_ms")
            stats = {key: median(values) for key, values in zip(keys, zip(*samples))}
            stats["peak_sample_mib"] = max(x["hbm_peak_sample_bytes"] for x in runs) / (1 << 20)
            summary[name][arm] = stats
    return summary


if __name__ == "__main__":
    ledger = Path(__file__).resolve().parents[2] / "docs/research/gguf38.json"
    print(json.dumps(replay(json.loads(ledger.read_bytes())), indent=2))
