# SPDX-License-Identifier: Apache-2.0
"""Measure real sampled-token streams on the service host."""

import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import signal
import statistics
import threading
import time


SHORT = {"en": [("Name the capital of France. Answer with the city name only.", 4, "paris")],
         "zh": [("请用一句话介绍长江。", 8, "长江")]}
MULTI = {"en": SHORT["en"] + [("What country is that city in? Reply with the country name only.", 4, "france")],
         "zh": [("请只回答中国的首都名称。", 6, "北京"), ("刚才所说的城市位于哪个国家？请只回答国名。", 6, "中国")]}
LONG_PROMPTS = {
    "en": ("Write a detailed step-by-step guide for a team turning an empty city lot into a public garden. "
           "Cover twelve stages in chronological order. At every stage, give the goal, three concrete actions, "
           "a likely complication, and how to handle it. Write at least 700 complete words in English. "
           "Start with the first stage immediately and continue through all twelve stages."),
    "zh": ("请撰写一份完整的中文实操指南，主题是把城市里闲置的一块空地改建成社区花园。"
           "按时间顺序写十二个阶段，每个阶段逐项说明目标、三项具体操作、一项可能遇到的问题和对应的处理办法，"
           "附上明确示例。全文至少一千二百字，直接开始第一阶段，依次展开，不要只列提纲。"),
}
EXTENDED = {"sustain", "ladder"}
LADDER_TARGETS = (128, 512, 2048, 4096, 8192)
LADDER_ANSWERS = {
    128: ("cedar", "alder", "coral", "pearl"),
    512: ("oak", "birch", "topaz", "garnet"),
    2048: ("maple", "willow", "agate", "sapphire"),
    4096: ("spruce", "beech", "opal", "jade"),
    8192: ("elm", "pine", "amber", "quartz"),
}


class SuiteDeadline(TimeoutError):
    pass


@contextmanager
def deadline_scope(seconds):
    if seconds is None:
        yield
        return
    if seconds <= 0:
        raise SuiteDeadline("suite wall deadline elapsed")

    def alarm(_signal, _frame):
        raise SuiteDeadline("suite wall deadline elapsed")

    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def record(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def sse(lines, on_line=lambda _line: None):
    data = []
    for line in lines:
        on_line(line)
        field = line.removesuffix(b"\n").removesuffix(b"\r")
        if not field and data:
            payload = b"\n".join(data).decode("utf-8")
            yield "[DONE]" if payload == "[DONE]" else json.loads(payload)
            data.clear()
        elif field.startswith(b"data:"):
            data.append(field[5:].removeprefix(b" "))
        elif field and not field.startswith(b":"):
            raise ValueError(f"unexpected Strata SSE field {field[:100]!r}")
    if data:
        raise ValueError("Strata SSE ended inside an event")


def capture(port, timeout, output, request, prepared=False):
    if not prepared:
        output.mkdir()
    save(output / "request.json", request)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.monotonic_ns()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(request).encode(),
                     {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
        with conn.getresponse() as response, (output / "raw.sse").open("xb") as raw, \
             (output / "events.jsonl").open("x", encoding="utf-8", buffering=1) as events:
            save(output / "transport.json", {"start_ns": started, "headers_ns": time.monotonic_ns(),
                 "http_status": response.status, "headers": list(response.headers.items())})
            if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                raw.write(response.read(4096))
                raise RuntimeError(f"Strata returned HTTP {response.status} or a non-streaming response")
            for event in sse(response, raw.write):
                record(events, {"ns": time.monotonic_ns(), "event": event})
                if isinstance(event, dict) and "error" in event:
                    raise ValueError(event["error"])
    finally:
        conn.close()
        save(output / "finished.json", {"end_ns": time.monotonic_ns()})


def bridge_trace(path):
    return [json.loads(line[6:]) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith("SSE40 ")]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def content_latency(sample_ns):
    gaps = sorted((later - earlier) / 1e6 for earlier, later in zip(sample_ns, sample_ns[1:]))
    return {"source": "bridge_ledger_content_received_ns", "intervals": len(gaps),
            "p50_ms": statistics.median(gaps) if gaps else None,
            "p95_ms": gaps[math.ceil(0.95 * len(gaps)) - 1] if gaps else None}


def summarize(output, trace, eos_ids, extended=False):
    transport = load(output / "transport.json")
    started, headers = transport["start_ns"], transport["headers_ns"]
    ended = load(output / "finished.json")["end_ns"]
    request = load(output / "request.json")
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    times = [item["ns"] for item in events]
    with (output / "raw.sse").open("rb") as transcript:
        wire = list(sse(transcript))
    if (transport["http_status"] != 200 or times != sorted(times) or not started <= headers <= ended
            or any(not headers <= ns <= ended for ns in times) or [item["event"] for item in events] != wire
            or not wire or wire[-1] != "[DONE]" or wire.count("[DONE]") != 1):
        raise ValueError("incomplete or inconsistent Strata SSE capture")
    pieces, finishes, usages = [], [], []
    for ns, event in zip(times[:-1], wire[:-1]):
        if not isinstance(event, dict) or "error" in event:
            raise ValueError(f"unexpected Strata event {event!r}")
        if event.get("usage") is not None:
            usages.append(event["usage"])
        for choice in event.get("choices", []):
            part = choice.get("delta", {}).get("content")
            if part:
                pieces.append((ns, part))
            if choice.get("finish_reason") is not None:
                finishes.append(choice["finish_reason"])
    text = "".join(piece for _, piece in pieces)
    first = next((ns for ns, piece in pieces if piece.strip()), None)
    if first is None or "\ufffd" in text or len(finishes) != 1 or len(usages) != 1:
        raise ValueError("Strata stream lacks clean visible text, an exact finish, or usage")
    starts = [item for item in trace if item["kind"] == "start" and started <= item["generation_ns"] <= ended]
    if len(starts) != 1:
        raise ValueError("expected one real bridge generation inside the request interval")
    start = starts[0]
    one = [item for item in trace if item["generation_ns"] == start["generation_ns"]]
    sent = [item for item in one if item["kind"] == "token"]
    outcomes = [item for item in one if item["kind"] in ("done", "error", "cancel")]
    if len(outcomes) != 1 or outcomes[0]["kind"] != "done" or not sent:
        raise ValueError("missing native sampling ledger or terminal outcome")
    outcome = outcomes[0]
    terminal = outcome.get("terminal")
    ids = [item["token"] for item in sent] + ([] if terminal is None else [terminal])
    sample_ns = [item["received_ns"] for item in sent]
    prompt, n, reuse = start["prompt_tokens"], len(ids), outcome["reused"]
    if ([item["index"] for item in sent] != list(range(1, len(sent) + 1)) or ids != outcome["tokens"]
            or sample_ns != sorted(sample_ns) or not all(started <= ns <= ended for ns in sample_ns)
            or request["max_tokens"] != start["limit"] or not 0 < n <= start["limit"] or not 0 <= reuse <= prompt
            or usages[0].get("completion_tokens") != n or usages[0].get("prompt_tokens") != prompt
            or finishes[0] != outcome["finish"] or any(token in eos_ids for token in ids[:-1])
            or not ((finishes[0] == "stop" and terminal in eos_ids)
                    or (finishes[0] == "length" and terminal is None and n == start["limit"] and ids[-1] not in eos_ids))):
        raise ValueError("Strata usage, limit or finish disagrees with the matching native ledger")
    prompt_ms, decode_ms = outcome["prompt_ms"], outcome["predicted_ms"]
    intervals = n - 1
    result = {"text": text, "finish": finishes[0], "prompt_tokens": prompt, "reused_prompt_tokens": reuse,
            "computed_prompt_tokens": prompt - reuse, "prefill_ms": prompt_ms,
            "prefill_tokens_s": 1000 * (prompt - reuse) / prompt_ms if prompt_ms > 0 else None,
            "sampled_ids": ids, "sampled_tokens": n, "eos_id": terminal, "tpot_intervals": intervals,
            "decode_ms": decode_ms, "tpot_ms": decode_ms / intervals if intervals else None,
            "decode_tokens_s": intervals * 1000 / decode_ms if intervals and decode_ms > 0 else None,
            "wall_sampled_tokens_s": n * 1e9 / (ended - started), "visible_chunks": len(pieces),
            "visible_while_native_running": first < outcome["monotonic_ns"],
            "ttft_ms": (first - started) / 1e6, "first_sample_ms": (sample_ns[0] - started) / 1e6,
            "http_headers_ms": (headers - started) / 1e6, "wall_ms": (ended - started) / 1e6}
    if extended:
        result.update(content_tokens=len(sample_ns), sampled_content_ns=sample_ns,
                      token_interval=content_latency(sample_ns),
                      cache_hit=bool(reuse), cache_hit_fraction=reuse / prompt)
    return result


def proc_snapshot(pid):
    base = Path(f"/proc/{pid}")
    result = {"pid": pid}
    try:
        fields = dict(line.split(":", 1) for line in (base / "status").read_text().splitlines() if ":" in line)
        for key in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "VmSwap"):
            result[key + "_bytes"] = int(fields[key].split()[0]) * 1024 if key in fields else None
        stat = (base / "stat").read_text().rsplit(")", 1)[-1].split()
        result.update(minflt=int(stat[7]), majflt=int(stat[9]), utime_ticks=int(stat[11]), stime_ticks=int(stat[12]),
                      start_ticks=int(stat[19]))
        result["io_bytes"] = {key: int(value) for key, value in
                              (line.split(":", 1) for line in (base / "io").read_text().splitlines())
                              if key in {"read_bytes", "write_bytes"}}
    except OSError as exc:
        result["error"] = str(exc)
    return result


def cgroup_path():
    unified = next((line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")), None)
    if unified is None:
        return None
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        head, tail = line.split(" - ", 1)
        if tail.startswith("cgroup2 "):
            root, mount = map(Path, head.split()[3:5])
            group = Path(unified)
            if group.is_relative_to(root):
                candidate = mount / group.relative_to(root)
                return candidate if candidate.is_dir() else None
            if group == Path("/"):
                return mount
    return None


def resources(known, group):
    field = next((line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")), None)
    report = {"ns": time.monotonic_ns(), "host_available_bytes": int(field.split()[1]) * 1024 if field else None,
              "processes": {kind: proc_snapshot(pid) for kind, pid in known.items()}, "cgroup_v2": {}}
    if group:
        for key in ("memory.current", "memory.peak", "memory.max", "memory.swap.current", "memory.events"):
            path = group / key
            if path.is_file():
                report["cgroup_v2"][key] = path.read_text().strip()
    return report


@contextmanager
def resource_record(path, known, interval=1):
    group = cgroup_path()
    stopped = threading.Event()
    with path.open("x", encoding="utf-8", buffering=1) as out:
        def sample():
            try:
                while not stopped.is_set():
                    record(out, resources(known, group))
                    stopped.wait(interval)
            except OSError as exc:
                record(out, {"error": str(exc)})
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()
            record(out, resources(known, group))


def summarize_resources(sample, process_samples):
    before = load(sample / "resources-before.json")
    after = load(sample / "resources-after.json")
    transport = load(sample / "transport.json")
    finished = load(sample / "finished.json")
    if not before["ns"] <= transport["start_ns"] <= finished["end_ns"] <= after["ns"]:
        raise ValueError("resource boundaries do not enclose the request")
    samples = [row for row in process_samples if before["ns"] < row.get("ns", -1) < after["ns"]]
    values = {}
    for kind, start in before["processes"].items():
        end = after["processes"][kind]
        identity = start.get("pid"), start.get("start_ticks")
        stable = identity[1] is not None and identity == (end.get("pid"), end.get("start_ticks"))
        rows = [row["processes"][kind] for row in [before, *samples, after]]
        stable = stable and all(identity == (row.get("pid"), row.get("start_ticks")) for row in rows)
        fields = ("VmRSS_bytes", "VmSwap_bytes", "minflt", "majflt")
        available = stable and all(row.get(field) is not None for row in rows for field in fields)
        available = available and all("io_bytes" in row and {"read_bytes", "write_bytes"} <= row["io_bytes"].keys()
                                      for row in rows)
        if available:
            delta = {key: end[key] - start[key] for key in ("minflt", "majflt")}
            delta.update({key: end["io_bytes"][key] - start["io_bytes"][key]
                          for key in ("read_bytes", "write_bytes")})
            available = min(delta.values()) >= 0
        values[kind] = {"available": available, "before": start, "after": end,
                        "peak_sampled_rss_bytes": max(row["VmRSS_bytes"] for row in rows) if available else None,
                        "peak_sampled_swap_bytes": max(row["VmSwap_bytes"] for row in rows) if available else None,
                        "delta": delta if available else None}
    return {"processes": values, "interior_samples": len(samples),
            "before_ns": before["ns"], "after_ns": after["ns"],
            "host_available_bytes_before": before["host_available_bytes"],
            "host_available_bytes_after": after["host_available_bytes"],
            "cgroup_v2_before": before["cgroup_v2"], "cgroup_v2_after": after["cgroup_v2"]}


def request_body(model, history, limit):
    return {"model": model, "messages": history, "max_tokens": limit, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}


def sustain_cases(model, limits):
    return [(f"{language}-{limit}", request_body(model, [{"role": "user", "content": prompt}], limit),
             {"content_target": limit, "language": language})
            for limit in limits for language, prompt in LONG_PROMPTS.items()]


def strata_encoder(tokenizer_dir, frontend_paths):
    # Read the same tokenizer export, request conversion, and Qwen4 template as the Strata frontend.
    import sys
    sys.path[:0] = [str(path) for path in frontend_paths]
    sys.path.insert(0, str(Path(frontend_paths[0]) / "tools"))
    from serve import qwen4_dialect
    from serve.frontend import ChatTemplate, openai_to_messages
    from strata_tokenizer import Tokenizer

    vocab = load(tokenizer_dir / "vocab.json")
    tokens = [None] * len(vocab)
    for word, index in vocab.items():
        tokens[index] = word
    merges = (tokenizer_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    config = load(tokenizer_dir / "tokenizer.json")
    tokenizer = Tokenizer(tokens, merges, load(tokenizer_dir / "token_type.json"),
                          config.get("pre") or "qwen35", config.get("special_ids") or None,
                          normalizer=config.get("normalizer"))
    template = ChatTemplate(tokenizer_dir / "chat_template.jinja")

    def encode(request):
        messages, tools, kwargs = openai_to_messages(request)
        rendered = template.render(messages, tools=tools, **qwen4_dialect.template_kwargs(kwargs))
        return tokenizer.encode(rendered, parse_special=True)

    return encode


def ladder_slots(targets):
    return [(f"ctx{target}-{part}", target, part) for target in targets for part in ("cold", "reuse")]


def ladder_cases(model, options, encode):
    cases = []
    previous = []
    for target in options["ladder_targets"]:
        head_a, head_b, tail_a, tail_b = LADDER_ANSWERS[target]
        rng = random.Random(target)
        entries = ("Each survey crew logged wind, temperature, and visibility",
                   "The operations guide lists the backup routes for deliveries",
                   "Later inspections compared paved trails with older roads",
                   "Field sketches tracked erosion and seasonal changes near the water")
        # Distinct document header ensures each rung begins with unrelated KV content.
        header = {"cedar": "Almanac", "oak": "Bulletin", "maple": "Catalog",
                  "spruce": "Dispatch", "elm": "Expedition"}[head_a]
        base = f"{header} FIELD ARCHIVE\nOpening codes: A={head_a}, B={head_b}.\n"
        tail = f"\nClosing codes: A={tail_a}, B={tail_b}.\n"
        filler = " ".join(f"{rng.choice(entries)} at site {rng.randrange(10, 99)}."
                          for _ in range(target // 4 + 8)).split()

        def make(words, mark, adjust=0):
            question = f"Report only the opening and closing codes for entry {mark}, in that order."
            prompt = base + " ".join(filler[:words]) + tail + question + " Now" * adjust
            return request_body(model, [{"role": "user", "content": prompt}], options["ladder_max_new"])

        low, high = 0, len(filler)
        while low <= high:
            middle = (low + high) // 2
            required = max(len(encode(make(middle, mark))) for mark in ("A", "B"))
            if required <= target:
                low = middle + 1
            else:
                high = middle - 1
        if high < 0:
            raise ValueError(f"ladder target {target} is shorter than the complete fixture")

        pair = []
        for mark in ("A", "B"):
            for adjust in range(16):
                request = make(high, mark, adjust)
                ids = encode(request)
                if len(ids) == target:
                    pair.append((request, ids))
                    break
            else:
                raise ValueError(f"cannot construct exact {target}-token ladder arm {mark}")
        shared = common_prefix(pair[0][1], pair[1][1])
        if not target // 2 <= shared < target:
            raise ValueError(f"ladder {target} lacks a long prefix and a unique question")
        for index, part in enumerate(("cold", "reuse")):
            request, ids = pair[index]
            answers = [head_a, tail_a] if index == 0 else [head_b, tail_b]
            goal = {"prompt_target": target, "role": part, "answer_words": answers,
                    "prefix_reuse_enabled": options["prefix_reuse_enabled"], "shared_prefix_tokens": shared,
                    "previous_prefix_tokens": common_prefix(previous, ids)}
            cases.append((f"ctx{target}-{part}", request, goal, ids))
            previous = ids
    return cases


def json_digest(value):
    canonical = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def common_prefix(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def assess_case(summary, goal):
    if not all(row["available"] for row in summary["resources"]["processes"].values()):
        return "resource_evidence_unavailable"
    if "content_target" in goal:
        if summary["finish"] != "length" or summary["content_tokens"] != goal["content_target"]:
            return "early_eos" if summary["finish"] == "stop" else "insufficient_content"
    if "prompt_target" in goal:
        if summary["prompt_tokens"] != goal["prompt_target"]:
            return "prompt_length_mismatch"
        if re.findall(r"[a-z]+", summary["text"].casefold()) != goal["answer_words"]:
            return "boundary_answer_mismatch"
        reused = summary["reused_prompt_tokens"]
        if (not goal["prefix_reuse_enabled"] and reused != 0
                or goal["prefix_reuse_enabled"] and goal["role"] == "reuse"
                and not 0 < reused <= goal["shared_prefix_tokens"]
                or goal["role"] == "cold" and reused > goal["previous_prefix_tokens"]):
            return "cache_reuse_mismatch"
    return "passed"


def extended_summary(sample, trace, eos_ids, process_samples):
    summary = summarize(sample, trace, eos_ids, extended=True)
    goal = load(sample / "goal.json")
    summary["resources"] = summarize_resources(sample, process_samples)
    summary["goal"] = goal
    summary["acceptance"] = assess_case(summary, goal)
    return summary


def prepare_extended(service, model, receipt, frontend_paths):
    options = receipt["suite_options"]
    if receipt["suite"] == "sustain":
        return [(name, request, goal, None) for name, request, goal in
                sustain_cases(model, options["sustain_limits"])]
    encode = strata_encoder(service / "tokenizer", frontend_paths)
    return ladder_cases(model, options, encode)


def extended_slots(suite, options):
    if suite == "sustain":
        return [(name, goal) for name, _, goal in sustain_cases(None, options["sustain_limits"])]
    return [(name, {"prompt_target": target, "role": part}) for name, target, part in
            ladder_slots(options["ladder_targets"])]


def run_extended(run, port, timeout, model, receipt, frontend_paths, service=None, absolute_deadline=None):
    output = run / "cases"
    output.mkdir()
    service = service or run / "service"
    trace_path = service / "bridge.log"
    eos_ids = set(load(service / "bridge.json")["eos_ids"])
    known = {"engine": receipt["engine_pid"], "strata": receipt["api_pid"]}
    group = cgroup_path()
    resource_path = run / "resources.jsonl"
    options = receipt["suite_options"]
    results = {}
    started = time.monotonic_ns()
    deadline_ns = started + options["suite_timeout_s"] * 10**9
    if absolute_deadline is not None:
        deadline_ns = min(deadline_ns, absolute_deadline)
    slots = extended_slots(receipt["suite"], options)
    cases = []
    failure = None
    try:
        with deadline_scope((deadline_ns - time.monotonic_ns()) / 1e9):
            cases = prepare_extended(service, model, receipt, frontend_paths)
        save(run / "suite-plan.json", {"suite": receipt["suite"], "options": options,
             "cases": {name: {"request_sha256": json_digest(request), "goal": goal,
                              "rendered_ids": ids} for name, request, goal, ids in cases}})
    except (OSError, ValueError, ImportError, TypeError, KeyError, RuntimeError) as exc:
        cases = []
        failure = {"acceptance": "planning_deadline" if isinstance(exc, SuiteDeadline) else "planning_failed",
                   "error_type": type(exc).__name__, "error": str(exc)}
        save(run / "planning-failure.json", failure)
    with resource_record(resource_path, known, interval=0.25):
        for case, request, goal, _ in cases:
            sample = output / case
            if time.monotonic_ns() >= deadline_ns:
                results[case] = {"goal": goal, "acceptance": "not_started_deadline"}
                continue
            sample.mkdir()
            save(sample / "goal.json", goal)
            save(sample / "resources-before.json", resources(known, group))
            try:
                with deadline_scope((deadline_ns - time.monotonic_ns()) / 1e9):
                    capture(port, timeout, sample, request, prepared=True)
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                status = "suite_deadline" if isinstance(exc, SuiteDeadline) else "request_failed"
                failure = {"goal": goal, "acceptance": status,
                           "error_type": type(exc).__name__, "error": str(exc)}
                results[case] = failure
                save(sample / "failure.json", failure)
            finally:
                save(sample / "resources-after.json", resources(known, group))
            if failure:
                break
            try:
                results[case] = summarize(sample, bridge_trace(trace_path), eos_ids, extended=True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failure = {"goal": goal, "acceptance": "ledger_failed",
                           "error_type": type(exc).__name__, "error": str(exc)}
                results[case] = failure
                save(sample / "failure.json", failure)
                break
    trace = bridge_trace(trace_path) if trace_path.is_file() else []
    process_samples = read_jsonl(resource_path)
    goals = {name: goal for name, _, goal, _ in cases}
    for case, slot_goal in slots:
        if case not in results:
            status = ("not_started_planning_failure" if not cases else
                      "not_started_deadline" if time.monotonic_ns() >= deadline_ns else "not_started_after_failure")
            results[case] = {"goal": goals.get(case, slot_goal), "acceptance": status}
        elif "sampled_ids" in results[case]:
            summary = extended_summary(output / case, trace, eos_ids, process_samples)
            results[case] = summary
            save(output / case / "summary.json", summary)
    accepted = all(row["acceptance"] == "passed" for row in results.values())
    ordered_results = {case: results[case] for case, _ in slots}
    save(run / "measurements.json", {"arm": receipt["arm"], "suite": receipt["suite"], "cases": ordered_results,
         "accepted": accepted, "suite_start_ns": started, "suite_deadline_ns": deadline_ns,
         "suite_end_ns": time.monotonic_ns(),
         "engine_ready_ms": (receipt["engine_ready_ns"] - receipt["start_ns"]) / 1e6,
         "strata_ready_ms": (receipt["api_ready_ns"] - receipt["start_ns"]) / 1e6})
    if not accepted:
        raise RuntimeError(f"{receipt['suite']} acceptance failed; see {run / 'measurements.json'}")


def run_suite(run, port, timeout, model, receipt, frontend_paths=(), *, service=None, absolute_deadline=None):
    service = service or run / "service"
    if receipt["suite"] in EXTENDED:
        return run_extended(run, port, timeout, model, receipt, frontend_paths, service, absolute_deadline)
    steady = {"science": [("Explain why the sky appears blue during a clear day. Use two sentences.", 40, "blue")],
              "city": [("用两句话介绍北京的故宫，说明它的历史用途。", 40, "故宫")],
              "repeat": [("Explain why the sky appears blue during a clear day. Use two sentences.", 40, "blue")]}
    suite = {"multi": MULTI, "short": SHORT, "steady": steady, "nodes": {"river": SHORT["zh"]},
             "paired": {**MULTI, "river": SHORT["zh"]}}[receipt["suite"]]
    output = run / "cases"
    output.mkdir()
    eos_ids = set(load(service / "bridge.json")["eos_ids"])
    results = {}
    known = {"engine": receipt["engine_pid"], "strata": receipt["api_pid"]}
    group = cgroup_path()
    resource_path = run / "resources.jsonl"
    case_names = [f"{language}-{index}" for language, turns in suite.items()
                  for index in range(1, len(turns) + 1)]
    failure = None
    with resource_record(resource_path, known, interval=0.25):
        for language, turns in suite.items():
            history = []
            for turn, (prompt, limit, anchor) in enumerate(turns, 1):
                case = f"{language}-{turn}"
                if failure is not None:
                    break
                history.append({"role": "user", "content": prompt})
                request = request_body(model, history, limit)
                sample = output / case
                sample.mkdir()
                save(sample / "resources-before.json", resources(known, group))
                try:
                    remaining = None if absolute_deadline is None else (absolute_deadline - time.monotonic_ns()) / 1e9
                    with deadline_scope(remaining):
                        capture(port, timeout, sample, request, prepared=True)
                except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                    if absolute_deadline is None:
                        raise
                    failure = {"case": case, "status": "suite_deadline" if isinstance(exc, SuiteDeadline) else "request_failed",
                               "error_type": type(exc).__name__, "error": str(exc)}
                    save(sample / "failure.json", failure)
                    break
                finally:
                    save(sample / "resources-after.json", resources(known, group))
                try:
                    summary = summarize(sample, bridge_trace(service / "bridge.log"), eos_ids, extended=True)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    if absolute_deadline is None:
                        raise
                    failure = {"case": case, "status": "ledger_failed", "error_type": type(exc).__name__, "error": str(exc)}
                    save(sample / "failure.json", failure)
                    break
                summary["anchor"] = anchor
                summary["contains_expected"] = anchor in summary["text"].casefold()
                results[case] = summary
                history.append({"role": "assistant", "content": summary["text"]})
    process_samples = read_jsonl(resource_path)
    for case, summary in results.items():
        sample = output / case
        summary["resources"] = summarize_resources(sample, process_samples)
        save(sample / "summary.json", summary)
    report = {"arm": receipt["arm"], "suite": receipt["suite"], "cases": results,
              "engine_ready_ms": (receipt["engine_ready_ns"] - receipt["start_ns"]) / 1e6,
              "strata_ready_ms": (receipt["api_ready_ns"] - receipt["start_ns"]) / 1e6}
    if absolute_deadline is not None:
        report.update(planned_cases=case_names, failure=failure, absolute_deadline_ns=absolute_deadline)
    save(run / "measurements.json", report)
    if failure is not None:
        raise RuntimeError(f"{receipt['suite']} request sequence aborted at {failure['case']}")


def route_evidence(run, arm):
    log = (run / "service/llama-server.log").read_text(encoding="utf-8", errors="replace")
    rows = [dict(field.split("=", 1) for field in line.split()[1:]) for line in log.splitlines()
            if line.startswith("K2RT41 event=")]
    cpu = [line for line in log.splitlines() if line.startswith("K2RT41_CPU ")]
    if arm == "cpu":
        return {"abi_active": bool(rows), "abi_checked": not rows, "cpu_graph_summaries": len(cpu)}
    calls = [row for row in rows if row["event"] == "top8"]
    summary = [row for row in rows if row["event"] == "summary"]
    opened = [row for row in rows if row["event"] == "open"]
    closed = [row for row in rows if row["event"] == "close"]
    ok = bool(calls and len(opened) == len(closed) == len(summary) == 1
              and opened[0]["status"] == closed[0]["status"] == "0"
              and all(call["status"] == "0" and call["valid"] == "1" for call in calls)
              and summary[0]["attempted"] == summary[0]["completed"] == str(len(calls))
              and summary[0]["failed"] == "0")
    return {"abi_active": bool(calls), "abi_checked": ok, "process_top8_calls": len(calls),
            "cpu_graph_summaries": len(cpu), "owner_close": closed, "process_summary": summary}


def verify_extended_plan(run, started, results, expected):
    path = run / "suite-plan.json"
    options = started["suite_options"]
    # Early sustain receipts predate raw plan capture.
    if not options.get("plan_schema") and started["suite"] == "sustain" and not path.is_file():
        return None
    if (run / "planning-failure.json").is_file():
        failure = load(run / "planning-failure.json")
        if failure["acceptance"] not in ("planning_failed", "planning_deadline") or any(
                row["acceptance"] != "not_started_planning_failure" for row in results["cases"].values()):
            raise ValueError(f"planning failure conflicts with request evidence for {run}")
        return {}
    plan = load(path)
    rows = plan["cases"]
    if (plan["options"] != options or plan["suite"] != started["suite"]
            or list(rows) != [name for name, _ in expected]):
        raise ValueError(f"extended plan identity differs for {run}")
    previous = []
    for name, goal_subset in expected:
        row = rows[name]
        digest(row["request_sha256"])
        goal, ids = row["goal"], row["rendered_ids"]
        if (any(goal.get(key) != value for key, value in goal_subset.items())
                or results["cases"][name]["goal"] != goal):
            raise ValueError(f"extended plan case differs for {run}/{name}")
        if started["suite"] == "ladder":
            target, role = goal["prompt_target"], goal["role"]
            head_a, head_b, tail_a, tail_b = LADDER_ANSWERS[target]
            answers = [head_a, tail_a] if role == "cold" else [head_b, tail_b]
            if (not isinstance(ids, list) or len(ids) != target or
                    any(type(token) is not int or token < 0 for token in ids)
                    or goal["previous_prefix_tokens"] != common_prefix(previous, ids)
                    or goal["prefix_reuse_enabled"] != options["prefix_reuse_enabled"]
                    or goal["answer_words"] != answers
                    or not target // 2 <= goal["shared_prefix_tokens"] < target
                    or role == "reuse" and goal["shared_prefix_tokens"] != goal["previous_prefix_tokens"]):
                raise ValueError(f"extended ladder token plan differs for {run}/{name}")
            previous = ids
        elif ids is not None:
            raise ValueError(f"unexpected planned prompt IDs for sustain case {name}")
    return rows


def load_run(run):
    started = load(run / "ready.json")
    resident = started.get("measurement_scope") == "resident-suite"
    owner = run.parent.parent if resident else run
    closed = load(owner / "closed.json")
    if len(closed["retired"]) != 2 or any(entry["signal_kill"] for entry in closed["retired"]):
        raise ValueError(f"unverified normal service shutdown in {run}")
    if resident:
        from combined42 import check_binding
        check_binding(run, started, owner)
        if ([row["pid"] for row in closed["retired"]] != [started["api_pid"], started["engine_pid"]]
                or any(entry["exit_code"] != 0 for entry in closed["retired"])):
            raise ValueError(f"resident service processes did not retire cleanly for {run}")
    results = load(run / "measurements.json")
    trace = bridge_trace(run / "service/bridge.log")
    eos_ids = set(load(run / "service/bridge.json")["eos_ids"])
    extended = started["suite"] in EXTENDED
    has_request_stats = extended or any("resources" in row for row in results["cases"].values())
    process_samples = read_jsonl(run / "resources.jsonl") if has_request_stats else None
    if extended:
        expected = extended_slots(started["suite"], started["suite_options"])
        if list(results["cases"]) != [name for name, _ in expected]:
            raise ValueError(f"extended suite case set or order differs for {run}")
        if results["accepted"] != all(row["acceptance"] == "passed" for row in results["cases"].values()):
            raise ValueError(f"extended suite acceptance differs for {run}")
        plan = verify_extended_plan(run, started, results, expected)
    elif resident:
        failure = results.get("failure")
        planned = results["planned_cases"]
        completed = list(results["cases"])
        if failure is None:
            if completed != planned:
                raise ValueError(f"resident suite case order differs for {run}")
        elif (completed != planned[:len(completed)] or len(planned) == len(completed)
              or failure["case"] != planned[len(completed)]
              or load(run / "cases" / failure["case"] / "failure.json") != failure):
            raise ValueError(f"resident interrupted suite failure receipt differs for {run}")
    for name, summary in results["cases"].items():
        sample = run / "cases" / name
        if extended and "sampled_ids" not in summary:
            if not summary["acceptance"].startswith("not_started_") and load(sample / "failure.json") != summary:
                raise ValueError(f"extended suite failure receipt differs for {run}/{name}")
            continue
        if extended and plan is not None and (json_digest(load(sample / "request.json")) != plan[name]["request_sha256"]
                                             or load(sample / "goal.json") != plan[name]["goal"]):
            raise ValueError(f"request or acceptance goal differs from the plan for {run}/{name}")
        if extended:
            rebuilt = extended_summary(sample, trace, eos_ids, process_samples)
        else:
            rebuilt = summarize(sample, trace, eos_ids, extended=has_request_stats)
            if has_request_stats:
                rebuilt["resources"] = summarize_resources(sample, process_samples)
        if any(summary.get(key) != value for key, value in rebuilt.items()):
            raise ValueError(f"measurement summary differs from raw sources for {run}/{name}")
    route = route_evidence(owner, started["arm"])
    if resident:
        log = (run / "service/llama-server.log").read_text(encoding="utf-8", errors="replace")
        suite_calls = [line for line in log.splitlines() if line.startswith("K2RT41 event=top8")]
        route["proof_scope"] = "resident_process"
        route["suite_top8_calls"] = len(suite_calls)
        if started["arm"] == "hybrid" and not suite_calls:
            route["abi_checked"] = False
    return started, results, route


def receipt_path(raw):
    path = PurePosixPath(raw)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"expected an absolute Linux receipt path: {raw!r}")
    return path


def digest(raw):
    if not isinstance(raw, str) or len(raw) != 64 or any(char not in "0123456789abcdef" for char in raw):
        raise ValueError("invalid SHA-256 in launch receipt")
    return raw


def engine_identity(files):
    if not {"llama-server", "libllama.so.1", "libllama-server-impl.so"} <= files.keys():
        raise ValueError("incomplete engine identity in launch receipt")
    identity = {}
    for name, entry in files.items():
        if PurePosixPath(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"invalid engine file name {name!r}")
        actual = receipt_path(entry["path"]).name
        # A SONAME symlink can resolve to its versioned target on the launch host.
        suffix = actual.removeprefix(name + ".")
        alias = ".so." in name and suffix != actual and all(piece.isdecimal() for piece in suffix.split("."))
        if actual != name and not alias:
            raise ValueError(f"engine file {name!r} resolves to a different file name {actual!r}")
        identity[name] = digest(entry["sha256"])
    return identity


def source_identity(sources):
    by_role = {}
    for raw, pin in sources.items():
        path = receipt_path(raw)
        if path.name in by_role:
            raise ValueError(f"duplicate source role {path.name!r}")
        by_role[path.name] = (path, digest(pin))
    common = {"local41.py", "measure41.py", "stream_bridge.py", "prepare_cpu.py", "server.py"}
    roles = by_role.keys()
    if roles in (common | {"bridge_protocol.py"}, common | {"bridge_protocol.py", "combined42.py"}):
        checkout_groups = (set(roles) - {"server.py"},)
    elif roles == common | {"llama_cpu_bridge.py"}:
        checkout_groups = ({"local41.py", "measure41.py"}, {"prepare_cpu.py", "llama_cpu_bridge.py"})
    else:
        raise ValueError("unrecognized Strata launcher source roles")
    if by_role["server.py"][0].parts[-3:] != ("terminal", "serve", "server.py"):
        raise ValueError("server.py is outside the Strata frontend source role")
    for group in checkout_groups:
        if len({by_role[role][0].parent for role in group}) != 1:
            raise ValueError("Strata source roles do not share the expected checkout directories")
    return {role: pin for role, (_, pin) in by_role.items()}


def command_workload(config):
    engine = list(config["engine_command"])
    frontend = list(config["api_command"])
    engine[0] = receipt_path(engine[0]).name
    if engine[0] != "llama-server":
        raise ValueError("unexpected engine command executable")
    for args in (engine, frontend):
        if args.count("--port") != 1:
            raise ValueError("expected one listener port in launch command")
        port = args.index("--port") + 1
        if port == len(args) or not args[port].isdecimal() or not 1024 < int(args[port]) <= 65535:
            raise ValueError("invalid listener port in launch command")
        args[port] = "<port>"
    if frontend.count("--config") != 1 or frontend.index("--config") + 1 == len(frontend):
        raise ValueError("expected one Strata service config in launch command")
    config_index = frontend.index("--config") + 1
    if receipt_path(frontend[config_index]).parts[-2:] != ("service", "run.json"):
        raise ValueError("unexpected Strata service config path")
    frontend[config_index] = "<service/run.json>"
    return engine, frontend


def compare(first, second):
    cfg_a, a, route_a = load_run(first)
    cfg_b, b, route_b = load_run(second)
    if {cfg_a["arm"], cfg_b["arm"]} != {"cpu", "hybrid"}:
        raise ValueError("compare one explicitly configured CPU arm and one hybrid arm")
    if cfg_a["arm"] == "hybrid":
        first, second = second, first
        cfg_a, cfg_b, a, b, route_a, route_b = cfg_b, cfg_a, b, a, route_b, route_a
    for key in ("suite", "context", "threads", "reuse_prefix", "engine_build_info", "suite_options",
                "measurement_scope", "suite_index", "combined_plan"):
        if cfg_a.get(key) != cfg_b.get(key):
            raise ValueError(f"unmatched launch setting {key}")
    if list(cfg_a.get("combined_plan", {})) != list(cfg_b.get("combined_plan", {})):
        raise ValueError("resident paired arms require the same ordered suite plan")
    if engine_identity(cfg_a["files"]) != engine_identity(cfg_b["files"]) or cfg_a["weights"]["files"] != cfg_b["weights"]["files"]:
        raise ValueError("paired arms must use the same executable, libraries and model files")
    if cfg_a["weights"].get("native17") != cfg_b["weights"].get("native17"):
        raise ValueError("unmatched Native17 model inspection")
    if source_identity(cfg_a["sources"]) != source_identity(cfg_b["sources"]):
        raise ValueError("paired arms must use the same source for each Strata role")
    if command_workload(cfg_a) != command_workload(cfg_b):
        raise ValueError("paired arms must use the same engine and frontend workload options")
    if cfg_a.get("cache_map") != cfg_b.get("cache_map"):
        raise ValueError("paired arms must use the same cache-map file or both omit it")
    if cfg_a.get("engine_environment", {}).get("K2RT42_EMBED_ADVICE") != cfg_b.get(
            "engine_environment", {}).get("K2RT42_EMBED_ADVICE"):
        raise ValueError("paired arms require the same MAIN42 embedding advice setting")
    diagnostic = any(cfg.get("engine_environment", {}).get(flag) == "1" for cfg in (cfg_a, cfg_b)
                     for flag in ("K2RT41_TRACE", "K2RT41_CPU_TIMING", "K2RT42_PROFILE", "K2RT42_ROUTE_HIST"))
    if a["cases"].keys() != b["cases"].keys():
        raise ValueError("paired suites cover different requests")
    rows = {}
    for key, left in a["cases"].items():
        right = b["cases"][key]
        if cfg_a["suite"] in EXTENDED and any("sampled_ids" not in row for row in (left, right)):
            rows[key] = {"matching_requests": False, "same_prompt_work": False, "sampled_ids_match": False,
                         "text_match": False, "cpu_over_hybrid": {}, "cpu": left, "hybrid": right}
            continue
        matched = load(first / "cases" / key / "request.json") == load(second / "cases" / key / "request.json")
        same_prompt = matched and all(left[k] == right[k] for k in ("prompt_tokens", "computed_prompt_tokens"))
        ids_match = left["sampled_ids"] == right["sampled_ids"]
        ratios = {}
        accepted = all(row.get("acceptance", "passed") == "passed" for row in (left, right))
        if cfg_a.get("measurement_scope") == "resident-suite":
            accepted = accepted and all(row.get("contains_expected", True) for row in (left, right))
        if route_a["abi_checked"] and route_b["abi_checked"] and same_prompt and not diagnostic and accepted:
            for metric in ("ttft_ms", "prefill_ms", *(["tpot_ms", "wall_ms"] if ids_match else [])):
                if left[metric] and right[metric]:
                    ratios[metric] = left[metric] / right[metric]
            if ids_match and "token_interval" in left and "token_interval" in right:
                for metric in ("p50_ms", "p95_ms"):
                    a_interval, b_interval = left["token_interval"][metric], right["token_interval"][metric]
                    if a_interval and b_interval:
                        ratios[f"content_interval_{metric}"] = a_interval / b_interval
        rows[key] = {"matching_requests": matched, "same_prompt_work": same_prompt,
                     "sampled_ids_match": ids_match, "text_match": left["text"] == right["text"],
                     "cpu_over_hybrid": ratios, "cpu": left, "hybrid": right}
    return {"order": [str(first), str(second)] if cfg_a["start_ns"] < cfg_b["start_ns"] else [str(second), str(first)],
            "cpu_route": route_a, "hybrid_route": route_b, "hybrid_trace_enabled": diagnostic,
            "hybrid_rowwise_enabled": cfg_b.get("engine_environment", {}).get("K2RT41_ROWWISE") == "1", "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="an even list of consecutive paired run directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", action="store_true", help="verify each run independently without pairing")
    args = parser.parse_args()
    if args.replay:
        runs = {}
        for root in args.runs:
            ready, measurements, route = load_run(root)
            runs[str(root)] = {"arm": ready["arm"], "measurements": measurements, "route": route}
        save(args.output, {"runs": runs})
        raise SystemExit(0)
    if len(args.runs) % 2:
        parser.error("provide CPU/hybrid run directories in adjacent pairs")
    pairs = [compare(left, right) for left, right in zip(args.runs[::2], args.runs[1::2])]
    cells = {}
    for pair in pairs:
        for case, row in pair["cases"].items():
            for metric, value in row["cpu_over_hybrid"].items():
                cells.setdefault(case, {}).setdefault(metric, []).append(value)
    save(args.output, {"pairs": pairs, "paired_medians": {
        case: {metric: {"median": statistics.median(values), "pairs": len(values)} for metric, values in stats.items()}
        for case, stats in cells.items()}})
