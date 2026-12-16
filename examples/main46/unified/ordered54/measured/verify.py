# SPDX-License-Identifier: Apache-2.0
"""Replay the MOE54 ordered graph from its sanitized operation evidence."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lib"))

BUCKETS = ("startup", "stable64", "ordinary", "shutdown")


def need(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory():
    listed = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        value, name = line.split("  ")
        path = Path(name)
        need(re.fullmatch(r"[a-f0-9]{64}", value) and not path.is_absolute() and
             ".." not in path.parts and name not in listed, "manifest entry")
        listed[name] = value
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and
             p.name != "SHA256SUMS" and "__pycache__" not in p.parts}
    need(listed.keys() == files, "manifest file inventory")
    need(all(digest(ROOT / name) == value for name, value in listed.items()), "file checksum")


def physical(receipts):
    before, after = [receipts["physical"][key] for key in ("start", "exit")]
    need(all(len(capture) == 2 and all(len(domain) == 8 for domain in capture)
             for capture in (before, after)), "16 queue snapshots")
    delta = []
    for leading, trailing in zip(before, after, strict=True):
        pd = []
        for earlier, later in zip(leading, trailing, strict=True):
            need(len(earlier) == len(later) == 4 and
                 all(type(a) is int and type(b) is int and 0 <= a <= b
                     for a, b in zip(earlier, later, strict=True)), "queue counters")
            pd.append(later[0]-earlier[0])
        delta.append(pd)
    need(delta == receipts["expected_delta"], "physical queue deltas")
    return delta


def request_proof(receipts, records):
    from request_account import GDN, number_rows

    token_input = load("tokenizer/request.json")
    token_output = load("tokenizer/response.raw.json")
    raw = receipts["original_sha256"]
    need(set(token_input) == {"content", "add_special", "parse_special"} and
         isinstance(token_input["content"], str) and bool(token_input["content"]) and
         token_input["add_special"] is token_input["parse_special"] is False and
         set(token_output) == {"tokens"}, "tokenizer request and response")
    need(digest(ROOT/"tokenizer/request.json") == raw["tokenizer_request"] and
         digest(ROOT/"tokenizer/response.raw.json") == raw["tokenizer_response"], "tokenizer source pin")
    full = {}
    for key, count in (("stable64", 60), ("ordinary", 46)):
        path = f"requests/{key}.json"
        request = load(path)
        prompt = request["prompt"]
        need(digest(ROOT/path) == raw[key+"_request"] and
             request == dict(prompt=prompt, n_predict=2, cache_prompt=False, stream=False,
                             return_tokens=True, temperature=0, seed=42) and
             len(prompt) == count and all(type(x) is int and 0 <= x < 248320 for x in prompt),
             "completion request "+key)
        if key == "ordinary":
            need(prompt == token_output["tokens"], "tokenizer bound to ordinary prompt")
        if key == "stable64":
            need(prompt[1:] == prompt[1:5] + prompt[5:10]*11 and prompt[0] != prompt[5],
                 "repeat prompt pattern")
        chunks = [rows for layer, _, rows, *_ in number_rows(GDN, records[key]) if layer == 0]
        receipt = receipts["requests"][key]
        need(chunks == receipt["prefill_chunks"] + [receipt["decode_rows"]] and chunks[-1] == 1 and
             sum(chunks[:-1]) == count and all(1 <= r <= 64 for r in chunks), "prefill geometry "+key)
        need(receipt["prompt_tokens"] == receipt["computed_prompt_tokens"] == count and
             receipt["reused_prompt_tokens"] == 0 and receipt["stop_type"] == "limit" and
             receipt["truncated"] is False and receipt["predicted_tokens"] == len(receipt["sampled_ids"]) == 2 and
             all(type(x) is int and 0 <= x < 248320 for x in receipt["sampled_ids"]) and
             type(receipt["elapsed_ns"]) is int and 0 < receipt["prefill_ms"] <= receipt["elapsed_ns"]/1e6 and
             math.isfinite(receipt["prefill_ms"]), "response receipt "+key)
        full[key] = receipt
    return full


def replay(receipts, records):
    from account_unified import account as unified
    from joint_account import account as base
    from request_account import ledger

    need(receipts["schema"] == "moe54-ordered-public-v1", "receipt schema")
    raw = receipts["original_sha256"]
    need(all(re.fullmatch(r"[a-f0-9]{64}", value) for value in raw.values()) and
         {"entry", "exit", "closure", "global_verified", "worker_exit", "engine_evidence"} <= raw.keys(),
         "source provenance")
    need(receipts["retired"] == dict(
         passed=True, hold=False, exclusive=False, device_status="ready", compute_holders=0,
         shared_lock_identities=2, restored_identities=["services", "boot_id", "shared_locks", "module_health"],
         worker_exit_codes=[0, 0], worker_signal_kills=[False, False]), "retirement receipt")
    delta = physical(receipts)
    result = unified(base, "".join(records[k] for k in BUCKETS), delta, receipts["layers"],
                     "candidate", receipts["pd"])
    need(all(result[k] == value for k, value in receipts["expected"].items()), "whole-run counts")
    buckets = {k: ledger(records[k], required=k in ("stable64", "ordinary")) for k in BUCKETS}
    for key in ("startup", "stable64", "ordinary"):
        expected = receipts["expected_buckets"][key]
        actual = json.loads(json.dumps(buckets[key]))
        need(all(actual[k] == v for k, v in expected.items()), "matched source partition "+key)
    need(not buckets["shutdown"]["launches"] and not buckets["shutdown"]["qsa_fallback_rows"] and
         not buckets["shutdown"]["lazy_bind"]["domains"], "shutdown operator activity")
    for sub, total in (("launches", "submissions"), ("waits", "waits"), ("h2d", "hot_h2d"), ("d2h", "hot_d2h")):
        need(sum(v[sub] for v in buckets.values()) == result[total], "request partition "+sub)
    for key in ("m4", "m8", "m16", "m32"):
        need(sum(v["widths"][key] for v in buckets.values()) == result[key], "request width "+key)
    need([sum(v["launches_by_pd"][pd] for v in buckets.values()) for pd in (0, 1)] ==
         list(map(sum, delta)), "request partition PD")
    for key in ("code_h2d_bytes", "code_d2h_bytes"):
        need(sum(v["lazy_bind"][key] for v in buckets.values()) == result["lazy_bind"][key], "lazy code bytes")
    for key, value in request_proof(receipts, records).items():
        buckets[key]["measurement"] = value
    totals = {k: result[k] for k in ("gdn", "submissions", "waits", "hot_h2d", "hot_d2h",
                                     "queues", "lazy_bind", "heads", "m4", "m8", "m16", "m32")}
    totals["hc"] = {k: v for k, v in result["hc"].items() if k != "events"}
    totals["qsa"] = {k: v for k, v in result["qsa_direct"].items() if k not in ("events", "fallback")}
    return {"global": totals, "buckets": buckets}


def negative(receipts, records):
    tests = (
        ("stable64", r"^K54 bind .+\n", ""),
        ("ordinary", r"^K46 ordered_qsa panel=(\d+) launches=3 waits=1", r"K46 ordered_qsa panel=\1 launches=3 waits=2"),
        ("stable64", r"(K52 prep [^\n]*?intersection_ns=)\d+", r"\g<1>999999999999"),
        ("stable64", r"(K53 layer=\d+ rows=\d+ verified=1 ids_order=)[0-9a-f]{16}", r"\g<1>0000000000000000"),
    )
    for bucket, pattern, replacement in tests:
        modified, count = re.subn(pattern, replacement, records[bucket], count=1, flags=re.M)
        need(count == 1, "unused negative fixture " + pattern)
        try:
            replay(receipts, dict(records, **{bucket: modified}))
        except ValueError:
            continue
        raise ValueError("accepted corrupted receipt "+pattern)


if __name__ == "__main__":
    # Verify text and dependency pins before replaying any evidence.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative", action="store_true")
    args = parser.parse_args()
    inventory()
    receipts = load("receipts.json")
    records = {k: (ROOT / "events" / (k+".txt")).read_text(encoding="ascii") for k in BUCKETS}
    result = replay(receipts, records)
    if args.negative:
        negative(receipts, records)
    print(json.dumps(result, indent=2, sort_keys=True))
