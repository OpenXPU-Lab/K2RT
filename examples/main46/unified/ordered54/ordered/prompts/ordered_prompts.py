# SPDX-License-Identifier: Apache-2.0
"""Run two serial, cache-disabled requests through the already-owned listener."""
import hashlib
import http.client
import json
import math
import time

REPEAT = [760,12515,369,6105,13] + [561,12515,369,6105,13]*11
NATURAL_IDS = [5836, 279, 6353, 49813, 26655, 290, 11, 48654, 11354, 264, 3618, 314, 6522, 6265, 685, 279, 23198, 13, 357, 7808, 18291, 5467, 279, 5817, 1345, 1292, 9770, 279, 9403, 20485, 11, 1179, 13874, 1024, 8574, 264, 11012, 63080, 1332, 279, 90956, 557, 27355, 32263, 13640, 13]
NATURAL = (
    "After the morning ferry docked, Maya carried a box of library books up the hill. "
    "A shopkeeper held the door while she checked the delivery slip, then pointed her "
    "toward a quiet courtyard where the librarian was sorting donated maps."
)

def save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

def post(port, timeout, endpoint, body, raw_path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", endpoint, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        with raw_path.open("xb") as out:
            out.write(raw)
        if response.status != 200:
            raise ValueError(f"{endpoint} HTTP {response.status}")
        return json.loads(raw)
    finally:
        conn.close()

def ids_in_range(ids, low, high):
    return (type(ids) is list and low <= len(ids) <= high
            and all(type(token) is int and token >= 0 for token in ids))

def prefix(log):
    raw = log.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("engine log boundary is not a complete line")
    return len(raw), hashlib.sha256(raw).hexdigest()

def measure(data, prompt_ids):
    timings = data["timings"]
    tokens = data["tokens"]
    if (data["stop_type"] != "limit" or data["truncated"]
            or not isinstance(data["content"], str) or not ids_in_range(tokens, 2, 2)
            or data["tokens_predicted"] != 2 or data["tokens_evaluated"] != len(prompt_ids)
            or timings["predicted_n"] != 2 or timings["cache_n"] != 0
            or timings["prompt_n"] != len(prompt_ids)
            or not math.isfinite(timings["prompt_ms"]) or timings["prompt_ms"] <= 0):
        raise ValueError("completion work, token limit, or prefix-cache gate")
    return dict(text=data["content"], sampled_ids=tokens, prompt_tokens=len(prompt_ids),
                computed_prompt_tokens=timings["prompt_n"], reused_prompt_tokens=timings["cache_n"],
                prefill_ms=timings["prompt_ms"], predicted_tokens=timings["predicted_n"])

def run_requests(run, port, timeout, receipt):
    if receipt["reuse_prefix"]:
        raise ValueError("prefix reuse must be disabled")
    log = run / "service" / "llama-server.log"
    tokenizer = run / "tokenizer"
    tokenizer.mkdir()
    tokenize = dict(content=NATURAL, add_special=False, parse_special=False)
    save(tokenizer / "request.json", tokenize)
    natural = post(port, timeout, "/tokenize", tokenize, tokenizer / "response.raw.json")["tokens"]
    if not ids_in_range(natural, 46, 46) or natural != NATURAL_IDS:
        raise ValueError("ordinary prompt tokenizer mismatch")
    cases = {}
    for name, ids in (("repeat-1", REPEAT), ("natural-1", natural)):
        case = run / "cases" / name
        case.mkdir(parents=True)
        body = dict(prompt=ids, n_predict=2, cache_prompt=False, stream=False,
                    return_tokens=True, temperature=0, seed=42)
        save(case / "request.json", body)
        log_start, start_sha = prefix(log)
        start_ns = time.monotonic_ns()
        result = post(port, timeout, "/completion", body, case / "response.raw.json")
        end_ns = time.monotonic_ns()
        log_end, end_sha = prefix(log)
        save(case / "boundary.json", dict(log_start=log_start, log_end=log_end,
            log_start_sha256=start_sha, log_end_sha256=end_sha, start_ns=start_ns, end_ns=end_ns))
        if log_end <= log_start or end_ns <= start_ns:
            raise ValueError("empty request interval")
        cases[name] = measure(result, ids)
        cases[name]["wall_ms"] = (end_ns - start_ns)/1e6
    save(run / "measurements.json", dict(arm=receipt["arm"], suite=receipt["suite"],
          diagnostic="ordered-repeat-and-natural-raw", cases=cases))
