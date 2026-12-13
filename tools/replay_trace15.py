# SPDX-License-Identifier: Apache-2.0
"""Check serialized, host-observed operator totals separately from graph replay."""
import json
from pathlib import Path


def summarize(trace):
    if (trace["schema"] != "k2rt/host-serialized-operations/1"
            or trace["trace"] != "--trace-ops" or len(trace["steps"]) != 6):
        raise ValueError("wrong trace contract")
    launches, output = 0, []
    for i, step in enumerate(trace["steps"]):
        total = projection = large = 0
        for name, (count, ns) in step["groups"].items():
            if type(count) != int or type(ns) != int or min(count, ns) <= 0:
                raise ValueError("invalid operation group")
            total += ns
            if name.startswith("k2rt_"):
                launches += count
            if name.startswith("k2rt_perf_q8_interleaved_"):
                projection += ns
                n, k, t = map(int, name.split("/")[1].split("x"))
                if t != (1 if i or n == 65280 else 28):
                    raise ValueError("unexpected projection width")
                if (n, k) in ((2048, 6144), (6144, 2048)):
                    large += ns
        if step["step"] != i or total != step["total_ns"] or not 0 < large < projection < total:
            raise ValueError("invalid serialized trace")
        output.append(dict(step=i, serialized_ns=total, projection_fraction=projection/total,
                           large_projection_fraction=large/total))
    if launches != sum(trace["queue_delta"]) or trace["queue_delta"] != [3798, 510]:
        raise ValueError("kernel count mismatch")
    return output


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/research/trace15.json"
    print(json.dumps(summarize(json.loads(path.read_bytes())), indent=2))
