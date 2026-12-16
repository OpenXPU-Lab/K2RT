# SPDX-License-Identifier: Apache-2.0
"""One raw-token request after widea's owned-local-listener readiness gates."""
import http.client
import json
from pathlib import Path
import time


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def diagnose(run, engine_port, timeout, receipt):
    ids = [int(token) for token in Path(__file__).with_name("prompt-token-ids.txt").read_bytes().split()]
    if len(ids) != 60 or any(token < 0 for token in ids):
        raise ValueError("raw diagnostic prompt")
    case = run / "cases/repeat-1"
    case.mkdir(parents=True)
    body = {"prompt": ids, "n_predict": 1, "cache_prompt": False, "stream": False,
            "return_tokens": True, "temperature": 0, "seed": 42}
    save(case / "request.json", body)
    server = http.client.HTTPConnection("127.0.0.1", engine_port, timeout=timeout)
    start = time.monotonic_ns()
    try:
        server.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
        reply = server.getresponse()
        raw = reply.read()
        (case / "response.raw.json").write_bytes(raw)
        if reply.status != 200:
            raise RuntimeError(f"raw completion HTTP {reply.status}")
    finally:
        server.close()
    duration_ns = time.monotonic_ns() - start
    data = json.loads(raw)
    timings = data["timings"]
    tokens = data["tokens"]
    if (data["tokens_evaluated"] != len(ids) or data["tokens_predicted"] != 1
            or type(tokens) is not list or len(tokens) != 1
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError("raw completion evidence")
    metrics = {"text": data["content"], "sampled_ids": tokens, "prompt_tokens": len(ids),
               "computed_prompt_tokens": timings["prompt_n"], "prefill_ms": timings["prompt_ms"],
               "reused_prompt_tokens": len(ids) - timings["prompt_n"], "wall_ms": duration_ns / 1e6}
    if metrics["reused_prompt_tokens"]:
        raise ValueError("raw completion reused prefix")
    save(run / "measurements.json", {"arm": receipt["arm"], "suite": "steady",
                                     "diagnostic": "raw-token-repeat", "cases": {"repeat-1": metrics}})
