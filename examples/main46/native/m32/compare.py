# SPDX-License-Identifier: Apache-2.0
"""Read completed MOE53 archives and report the repeated-body diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from wide_account import account


def read(path):
    return json.loads(path.read_bytes())


def arm(root, role, ids):
    task = read(root / "task.json")
    result = root / "run"
    ready = read(result / "ready.json")
    metrics = read(result / "measurements.json")
    retired = read(result / "closed.json")["retired"]
    if task["arm"] != role or metrics["arm"] != role or ready["suite"] != "steady":
        raise ValueError("arm identity")
    engine_cmd = ready["engine_command"]
    for option, value in (("-b", "64"), ("-ub", "64"), ("--parallel", "1"), ("--threads", "4")):
        if engine_cmd.count(option) != 1 or engine_cmd[engine_cmd.index(option) + 1] != value:
            raise ValueError(f"engine option {option}")
    if len(retired) != 2 or any(x["signal_kill"] or x["exit_code"] != 0 for x in retired):
        raise ValueError("retirement")
    if set(metrics["cases"]) != {"repeat-1"}:
        raise ValueError("unexpected extra requests")
    request = read(result / "cases/repeat-1/request.json")
    if request["prompt"] != ids or request["n_predict"] != 1 or request["cache_prompt"] is not False:
        raise ValueError("prompt")
    log = (result / "service/llama-server.log").read_text(encoding="utf-8", errors="replace")
    if role == "cpu":
        if any(x in log for x in ("K41 layer=", "K46 batch layer=", "K2RT41 event=top8 ")):
            raise ValueError("CPU provider usage")
        physical = None
    else:
        physical = account(log, read(root / "delta.json"), task["layers"])
    if not (root / "ok.json").is_file() or (root / "failure.json").exists():
        raise ValueError("unclean controller completion")
    return request, metrics["cases"]["repeat-1"], log, physical, ready


def compare(cpu, hybrid, token_file):
    raw = token_file.read_bytes()
    ids = [int(token) for token in raw.split()]
    a, x, _, _, cpu_ready = arm(cpu, "cpu", ids)
    b, y, log, physical, hybrid_ready = arm(hybrid, "hybrid", ids)
    if a != b or any(cpu_ready[k] != hybrid_ready[k] for k in
                    ("threads", "context", "weights", "reuse_prefix")):
        raise ValueError("unmatched request or launch identity")
    for k in ("prompt_tokens", "computed_prompt_tokens", "reused_prompt_tokens"):
        if x[k] != y[k]:
            raise ValueError(f"unmatched token work {k}")
    if x["reused_prompt_tokens"]:
        raise ValueError("cached prompt tokens")
    max_rows = max(map(int, re.findall(r"K2RT41 event=top8 [^\n]*?\brows=(\d+)", log)), default=0)
    if max_rows > 64:
        raise ValueError("callback exceeds diagnostic batch")
    return dict(diagnostic=True, prompt_sha256=hashlib.sha256(raw).hexdigest(), max_callback_rows=max_rows,
                same_sampled_ids=x["sampled_ids"] == y["sampled_ids"], same_text=x["text"] == y["text"],
                cpu=x, hybrid=y, physical=physical)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("hybrid", type=Path)
    parser.add_argument("tokens", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.cpu, args.hybrid, args.tokens), indent=2, ensure_ascii=False))
