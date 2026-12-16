"""Matched retrieval probes against an existing loopback Strata API."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import signal
import time

ROOT = Path(__file__).resolve().parent
CORE_CASES = ("ctx128-cold", "ctx128-reuse", "ctx512-cold", "ctx512-reuse")


def read(path):
    return json.loads(path.read_bytes())


def record(path, value):
    with path.open("x", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def quality(text, answers):
    words = re.findall(r"[a-z]+", text.casefold())
    cursor = 0
    for answer in answers:
        try:
            cursor = words.index(answer, cursor) + 1
        except ValueError:
            return {"exact": False, "codes_ordered": False}
    return {"exact": words == answers, "codes_ordered": True}


def parse_sse(payload):
    contents, finish, usages, timings = [], [], [], []
    done = False
    for line in payload.splitlines():
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if done:
            raise ValueError("additional data after DONE")
        if event == b"[DONE]":
            done = True
            continue
        packet = json.loads(event)
        if "error" in packet:
            raise ValueError(f"API error: {packet['error']}")
        if packet.get("usage") is not None:
            usages.append(packet["usage"])
        if packet.get("timings") is not None:
            timings.append(packet["timings"])
        for choice in packet["choices"]:
            if choice.get("index") != 0:
                raise ValueError("unexpected choice index")
            delta = choice.get("delta", {})
            contents.append(delta.get("content") or "")
            if choice.get("finish_reason") is not None:
                finish.append(choice["finish_reason"])
    if not done or len(finish) != 1 or len(usages) != 1 or len(timings) != 1:
        raise ValueError("incomplete or ambiguous SSE evidence")
    usage, timing = usages[0], timings[0]
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if any(type(x) is not int for x in (prompt, completion, cached)) or not (
            prompt > 0 and completion > 0 and 0 <= cached <= prompt
            and usage["total_tokens"] == prompt + completion
            and timing["cache_n"] == cached and timing["predicted_n"] == completion):
        raise ValueError("inconsistent token counts")
    return dict(answer="".join(contents), finish=finish[0], prompt_tokens=prompt,
                completion_tokens=completion, cached_tokens=cached, timings=timing)


def validated(row, goal, max_tokens, cache):
    target = goal["prompt_target"]
    if row["prompt_tokens"] != target:
        raise ValueError(f"expected {target} rendered tokens, got {row['prompt_tokens']}")
    if row["completion_tokens"] > max_tokens or row["finish"] not in {"length", "stop"}:
        raise ValueError("completion outside the request contract")
    count = row["cached_tokens"]
    if cache == "off":
        cache_gate = count == 0
    elif cache == "previous":
        cache_gate = (0 < count <= goal["shared_prefix_tokens"] if goal["role"] == "reuse"
                      else None)
    else:
        cache_gate = None
    row.update(quality(row["answer"], goal["answer_words"]), cache_gate=cache_gate)
    return row


def capture(port, request, path, remaining):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(1, remaining))
    try:
        body = json.dumps(request, ensure_ascii=False).encode("utf8")
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200 or "text/event-stream" not in response.getheader("Content-Type", ""):
            raise ValueError(f"unexpected API response {response.status} {response.reason}")
        with path.open("xb") as output:
            while line := response.readline(65537):
                if len(line) > 65536 or output.tell() >= 2 * 1024 * 1024:
                    raise ValueError("SSE evidence exceeds configured bound")
                output.write(line)
                if line.strip() == b"data: [DONE]":
                    break
        return path.read_bytes()
    finally:
        conn.close()


def execute(args):
    if not 1 <= args.port <= 65535 or not 1 <= args.total_seconds <= 900:
        raise ValueError("invalid endpoint port or time budget")
    cases = [read(args.fixtures / f"{name}.json") for name in args.cases]
    for item in cases:
        cap = item["request"]["max_tokens"]
        if item["goal"]["prompt_target"] + cap + 8 > args.context:
            raise ValueError("rendered prompt, generation cap and slack exceed context")
        if cap > 32:
            raise ValueError("completion cap exceeds 32-token short regression budget")
    if args.cache == "previous":
        for i, item in enumerate(cases):
            if item["goal"]["role"] == "reuse" and (
                    not i or cases[i - 1]["goal"]["role"] != "cold"
                    or cases[i - 1]["goal"]["prompt_target"] != item["goal"]["prompt_target"]):
                raise ValueError("reuse case requires its corresponding predecessor")
    args.output.mkdir()
    deadline = time.monotonic() + args.total_seconds
    def timeout(_signum, _frame):
        raise TimeoutError("total regression budget elapsed")
    old_handler = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, args.total_seconds)
    try:
        for name, item in zip(args.cases, cases, strict=True):
            started = time.monotonic()
            request = item["request"].copy()
            if args.model:
                request["model"] = args.model
            dest = args.output / name
            dest.mkdir()
            record(dest / "request.json", request)
            payload = capture(args.port, request, dest / "raw.sse", deadline - started)
            row = validated(parse_sse(payload), item["goal"], request["max_tokens"], args.cache)
            row.update(case=name, expected=item["goal"]["answer_words"],
                       elapsed_seconds=time.monotonic() - started,
                       sse_sha256=hashlib.sha256(payload).hexdigest())
            record(dest / "summary.json", row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if row["cache_gate"] is False:
                raise ValueError(f"{name}: measured cache count failed declared mode")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, default=ROOT / "fixtures")
    ap.add_argument("--cases", nargs="+", default=list(CORE_CASES))
    ap.add_argument("--port", type=int, default=23063)
    ap.add_argument("--model")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--total-seconds", type=int, default=150)
    ap.add_argument("--cache", choices=("off", "previous", "observe"), default="off")
    args = ap.parse_args()
    if len(set(args.cases)) != len(args.cases) or any(
            not re.fullmatch(r"ctx\d+-(cold|reuse)", case) for case in args.cases):
        ap.error("duplicate or invalid case name")
    try:
        execute(args)
    except (OSError, ValueError, KeyError) as error:
        ap.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
