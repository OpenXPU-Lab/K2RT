"""Compare all materialized vocabulary rows, layer boundaries and KV on identical trajectories."""
import json
from pathlib import Path
import sys
import numpy as np

from compiler.v03.lower import check


def compare(folder):
    result = {}
    for mode in ("graph","single","last","full"):
        root = folder/mode
        data = json.loads((root/"result.json").read_bytes())
        check(data["pass"] and len(data["calls"])==6,"incomplete full-model trajectory")
        count = 0
        for idx,call in enumerate(data["calls"]):
            filename = f"call-{idx:02d}.npz"
            with np.load(folder/"graph"/filename) as ref, np.load(root/filename) as actual:
                for key in ("logits","layers","k0","v0"):
                    expected = ref[key]
                    if key=="logits" and mode=="last":
                        expected = expected[-1:]
                    check(expected.shape==actual[key].shape and expected.tobytes()==actual[key].tobytes(),
                          f"{mode} changed {filename} {key}")
                    count += expected.size
        result[mode] = dict(words_exact_to_split=count,greedy=[r["next_token"] for r in data["calls"]],
                            launches=sum(sum(r["launches"]) for r in data["calls"]),
                            transferred=sum(r["copy_bytes"] for r in data["calls"]),
                            rows=sum(r["logits"]["values"]//130560 for r in data["calls"]),
                            top1=sum(r["top1"] for r in data["calls"]),
                            top5=sum(r["ordered_top5"] for r in data["calls"]),
                            max_abs_logits_to_fp64=max(r["logits"]["max_abs"] for r in data["calls"]),
                            worst_layer_rel_l2=max(v["rel_l2"] for r in data["calls"] for v in r["layer_errors"]))
    (folder/"comparison.json").write_text(json.dumps(dict(host_source_only=True,physical_submissions=0,
                                             results=result),indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
