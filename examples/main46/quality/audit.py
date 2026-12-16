"""Reduce and replay archived MAIN45 retrieval evidence without a service."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parent
CLIENT = runpy.run_path(str(ROOT / "client.py"))
NAMES = CLIENT["CORE_CASES"]
PROMPT = re.compile(r"new prompt, .*task\.n_tokens = (\d+)")
CANDIDATE = re.compile(r"checking checkpoint with \[(\d+), (\d+)\] against (\d+)")
RESTORED = re.compile(r"restored context checkpoint .*n_tokens = (\d+), n_past = (\d+)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checkpoint_rows(path):
    rows = []
    active = None
    with path.open(encoding="utf8", errors="replace") as lines:
        for line in lines:
            if match := PROMPT.search(line):
                length = int(match[1])
                active = None
                if length in (128, 512):
                    active = dict(prompt=length, checked=[], restored=None)
                    rows.append(active)
            elif active is not None:
                if match := CANDIDATE.search(line):
                    active["checked"].append(list(map(int, match.groups())))
                elif match := RESTORED.search(line):
                    require(active["restored"] is None, "multiple checkpoint restores in one selected request")
                    active["restored"] = list(map(int, match.groups()))
    require([row["prompt"] for row in rows] == [128, 128, 512, 512], "unexpected ladder prompt order")
    return rows


def reduce_historical(run):
    base = run / "evidence/run"
    ladder = base / "suites/ladder"
    logs = base / "service/llama-server.log"
    checkpoints = checkpoint_rows(logs)
    plan_path = ladder / "suite-plan.json"
    plan = CLIENT["read"](plan_path)["cases"]
    result = {}
    for index, (name, checkpoint) in enumerate(zip(NAMES, checkpoints, strict=True)):
        case = ladder / "cases" / name
        request_path, sse_path, stats_path = (case / suffix for suffix in ("request.json", "raw.sse", "summary.json"))
        request = CLIENT["read"](request_path)
        goal = CLIENT["read"](case / "goal.json")
        fixture = CLIENT["read"](ROOT / "fixtures" / f"{name}.json")
        require(request == fixture["request"] and goal == fixture["goal"], f"{name} fixture drift")
        require(plan[name]["goal"] == goal and plan[name]["request_sha256"] == sha256(json.dumps(request, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf8")).hexdigest(), f"{name} plan drift")
        ids = plan[name]["rendered_ids"]
        require(len(ids) == goal["prompt_target"], f"{name} rendered length")
        if index:
            previous = plan[NAMES[index - 1]]["rendered_ids"]
            lcp = next((i for i, (a, b) in enumerate(zip(previous, ids)) if a != b),
                       min(len(previous), len(ids)))
            require(lcp == goal["previous_prefix_tokens"], f"{name} rendered prefix")
        payload = CLIENT["parse_sse"](sse_path.read_bytes())
        stats = CLIENT["read"](stats_path)
        require(payload["answer"] == stats["text"] and payload["finish"] == stats["finish"]
                and payload["cached_tokens"] == stats["reused_prompt_tokens"], f"{name} SSE summary")
        result[name] = dict(request_sha256=digest(request_path), sse_sha256=digest(sse_path),
                            goal=goal, checkpoint=checkpoint, sampled_ids=stats["sampled_ids"], **payload)
    return dict(cases=result, plan_sha256=digest(plan_path), server_log_sha256=digest(logs))


def reduce_service(service):
    result = {}
    for folder in ("ctx512-exact", "ctx512-diagnostic"):
        case = service / folder
        request_path, sse_path, bridge_path = (case / f for f in ("request.json", "result.sse", "bridge.log"))
        request = CLIENT["read"](request_path)
        expected = CLIENT["read"](ROOT / "fixtures/ctx512-reuse.json")["request"]
        cap = 32 if folder.endswith("exact") else 128
        require(request == dict(expected, max_tokens=cap), "service request identity changed")
        payload = CLIENT["parse_sse"](sse_path.read_bytes())
        events = [json.loads(line[6:]) for line in bridge_path.read_bytes().splitlines()
                  if line.startswith(b"SSE40 ") and b'"kind":"done"' in line]
        event = events[-1]
        require(payload["finish"] == event["finish"] and payload["cached_tokens"] == event["reused"],
                "service SSE disagrees with bridge")
        result[folder] = dict(request_sha256=digest(request_path), sse_sha256=digest(sse_path),
                              bridge_sha256=digest(bridge_path), max_tokens=cap,
                              sampled_ids=event["tokens"], **payload)
    return result


def replay(data):
    a, b = (data[tag]["cases"] for tag in ("main43", "main45"))
    service = data["service"]
    for R in (a, b):
        for index, name in enumerate(NAMES):
            row = R[name]
            goal = row["goal"]
            quality = CLIENT["quality"](row["answer"], goal["answer_words"])
            want = [7, 96, 7, 480][index]
            checks = row["checkpoint"]["checked"]
            require(bool(checks) and row["checkpoint"]["restored"] == [want, want], f"{name} checkpoint")
            require(row["cached_tokens"] == want and row["prompt_tokens"] == goal["prompt_target"],
                    f"{name} cache/prompt mismatch")
            require(not quality["exact"] and quality["codes_ordered"] == (index < 3), f"{name} quality drift")
            require(row["completion_tokens"] == len(row["sampled_ids"]), f"{name} ID count")
    for name in NAMES:
        require(a[name]["sampled_ids"] == b[name]["sampled_ids"]
                and a[name]["request_sha256"] == b[name]["request_sha256"], f"{name} cross-build drift")
    short, long = (service[tag] for tag in ("ctx512-exact", "ctx512-diagnostic"))
    for row in (short, long):
        require(row["prompt_tokens"] == 512 and row["cached_tokens"] == 0 and row["finish"] == "stop"
                and len(row["sampled_ids"]) == row["completion_tokens"] == 32, "service cache-off counts")
        require(CLIENT["quality"](row["answer"], ["birch", "garnet"])
                == {"exact": False, "codes_ordered": True}, "service quality drift")
    require(short["sampled_ids"] == long["sampled_ids"] and short["answer"] == long["answer"],
            "service caps disagree")
    require(short["sampled_ids"][0] != b["ctx512-reuse"]["sampled_ids"][0], "expected first-ID divergence")
    print("Eight ladder requests: exact 0/8, both codes 6/8, cached 7/96/7/480 in each run")
    print("512 cache-off: both caps match all 32 sampled IDs and recover both codes with prose")
    print(f"512 first sampled ID: reuse={b['ctx512-reuse']['sampled_ids'][0]}, off={short['sampled_ids'][0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", nargs=3, type=Path, metavar=("MAIN43", "MAIN45", "SERVICE"))
    ap.add_argument("--ledger", type=Path, default=ROOT / "historical.json")
    args = ap.parse_args()
    if args.capture:
        a, b, service = args.capture
        reduced = dict(main43=reduce_historical(a), main45=reduce_historical(b), service=reduce_service(service))
        replay(reduced)
        CLIENT["record"](args.ledger, reduced)
    else:
        replay(CLIENT["read"](args.ledger))


if __name__ == "__main__":
    main()
