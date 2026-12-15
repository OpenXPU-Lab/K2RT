# SPDX-License-Identifier: Apache-2.0
"""Measure real sampled-token streams on the service host."""

import argparse
from contextlib import contextmanager
import http.client
import json
from pathlib import Path, PurePosixPath
import statistics
import threading
import time


SHORT = {"en": [("Name the capital of France. Answer with the city name only.", 4, "paris")],
         "zh": [("请用一句话介绍长江。", 8, "长江")]}
MULTI = {"en": SHORT["en"] + [("What country is that city in? Reply with the country name only.", 4, "france")],
         "zh": [("请只回答中国的首都名称。", 6, "北京"), ("刚才所说的城市位于哪个国家？请只回答国名。", 6, "中国")]}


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


def capture(port, timeout, output, request):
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


def summarize(output, trace, eos_ids):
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
    return {"text": text, "finish": finishes[0], "prompt_tokens": prompt, "reused_prompt_tokens": reuse,
            "computed_prompt_tokens": prompt - reuse, "prefill_ms": prompt_ms,
            "prefill_tokens_s": 1000 * (prompt - reuse) / prompt_ms if prompt_ms > 0 else None,
            "sampled_ids": ids, "sampled_tokens": n, "eos_id": terminal, "tpot_intervals": intervals,
            "decode_ms": decode_ms, "tpot_ms": decode_ms / intervals if intervals else None,
            "decode_tokens_s": intervals * 1000 / decode_ms if intervals and decode_ms > 0 else None,
            "wall_sampled_tokens_s": n * 1e9 / (ended - started), "visible_chunks": len(pieces),
            "visible_while_native_running": first < outcome["monotonic_ns"],
            "ttft_ms": (first - started) / 1e6, "first_sample_ms": (sample_ns[0] - started) / 1e6,
            "http_headers_ms": (headers - started) / 1e6, "wall_ms": (ended - started) / 1e6}


def proc_snapshot(pid):
    base = Path(f"/proc/{pid}")
    result = {"pid": pid}
    try:
        fields = dict(line.split(":", 1) for line in (base / "status").read_text().splitlines() if ":" in line)
        for key in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "VmSwap"):
            result[key + "_bytes"] = int(fields[key].split()[0]) * 1024 if key in fields else None
        stat = (base / "stat").read_text().rsplit(")", 1)[-1].split()
        result.update(minflt=int(stat[7]), majflt=int(stat[9]), utime_ticks=int(stat[11]), stime_ticks=int(stat[12]))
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
def resource_record(path, known):
    group = cgroup_path()
    stopped = threading.Event()
    with path.open("x", encoding="utf-8", buffering=1) as out:
        def sample():
            try:
                while not stopped.is_set():
                    record(out, resources(known, group))
                    stopped.wait(1)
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


def run_suite(run, port, timeout, model, receipt):
    steady = {"science": [("Explain why the sky appears blue during a clear day. Use two sentences.", 40, "blue")],
              "city": [("用两句话介绍北京的故宫，说明它的历史用途。", 40, "故宫")],
              "repeat": [("Explain why the sky appears blue during a clear day. Use two sentences.", 40, "blue")]}
    suite = {"multi": MULTI, "short": SHORT, "steady": steady, "nodes": {"river": SHORT["zh"]},
             "paired": {**MULTI, "river": SHORT["zh"]}}[receipt["suite"]]
    output = run / "cases"
    output.mkdir()
    eos_ids = set(load(run / "service/bridge.json")["eos_ids"])
    results = {}
    with resource_record(run / "resources.jsonl", {"engine": receipt["engine_pid"], "strata": receipt["api_pid"]}):
        for language, turns in suite.items():
            history = []
            for turn, (prompt, limit, anchor) in enumerate(turns, 1):
                case = f"{language}-{turn}"
                history.append({"role": "user", "content": prompt})
                request = {"model": model, "messages": history, "max_tokens": limit, "temperature": 0,
                           "stream": True, "stream_options": {"include_usage": True},
                           "chat_template_kwargs": {"enable_thinking": False}}
                sample = output / case
                capture(port, timeout, sample, request)
                summary = summarize(sample, bridge_trace(run / "service/bridge.log"), eos_ids)
                summary["anchor"] = anchor
                summary["contains_expected"] = anchor in summary["text"].casefold()
                results[case] = summary
                save(sample / "summary.json", summary)
                history.append({"role": "assistant", "content": summary["text"]})
    save(run / "measurements.json", {"arm": receipt["arm"], "suite": receipt["suite"], "cases": results,
        "engine_ready_ms": (receipt["engine_ready_ns"] - receipt["start_ns"]) / 1e6,
        "strata_ready_ms": (receipt["api_ready_ns"] - receipt["start_ns"]) / 1e6})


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


def load_run(run):
    started = load(run / "ready.json")
    closed = load(run / "closed.json")
    if len(closed["retired"]) != 2 or any(entry["signal_kill"] for entry in closed["retired"]):
        raise ValueError(f"unverified normal service shutdown in {run}")
    results = load(run / "measurements.json")
    trace = bridge_trace(run / "service/bridge.log")
    eos_ids = set(load(run / "service/bridge.json")["eos_ids"])
    for name, summary in results["cases"].items():
        rebuilt = summarize(run / "cases" / name, trace, eos_ids)
        if any(summary[key] != value for key, value in rebuilt.items()):
            raise ValueError(f"measurement summary differs from raw sources for {run}/{name}")
    return started, results, route_evidence(run, started["arm"])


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
    if roles == common | {"bridge_protocol.py"}:
        checkout_groups = (common - {"server.py"} | {"bridge_protocol.py"},)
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
    for key in ("suite", "context", "threads", "reuse_prefix", "engine_build_info"):
        if cfg_a[key] != cfg_b[key]:
            raise ValueError(f"unmatched launch setting {key}")
    if engine_identity(cfg_a["files"]) != engine_identity(cfg_b["files"]) or cfg_a["weights"]["files"] != cfg_b["weights"]["files"]:
        raise ValueError("paired arms must use the same executable, libraries and model files")
    if source_identity(cfg_a["sources"]) != source_identity(cfg_b["sources"]):
        raise ValueError("paired arms must use the same source for each Strata role")
    if command_workload(cfg_a) != command_workload(cfg_b):
        raise ValueError("paired arms must use the same engine and frontend workload options")
    if cfg_a.get("cache_map") != cfg_b.get("cache_map"):
        raise ValueError("paired arms must use the same cache-map file or both omit it")
    diagnostic = any(cfg.get("engine_environment", {}).get(flag) == "1"
                     for cfg in (cfg_a, cfg_b) for flag in ("K2RT41_TRACE", "K2RT41_CPU_TIMING"))
    if a["cases"].keys() != b["cases"].keys():
        raise ValueError("paired suites cover different requests")
    rows = {}
    for key, left in a["cases"].items():
        right = b["cases"][key]
        matched = load(first / "cases" / key / "request.json") == load(second / "cases" / key / "request.json")
        same_prompt = matched and all(left[k] == right[k] for k in ("prompt_tokens", "computed_prompt_tokens"))
        ids_match = left["sampled_ids"] == right["sampled_ids"]
        ratios = {}
        if route_a["abi_checked"] and route_b["abi_checked"] and same_prompt and not diagnostic:
            for metric in ("ttft_ms", "prefill_ms", *(["tpot_ms", "wall_ms"] if ids_match else [])):
                if left[metric] and right[metric]:
                    ratios[metric] = left[metric] / right[metric]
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
