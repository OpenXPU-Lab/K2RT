"""Loopback only. Preserve raw SSE, request parameters, errors and timing evidence."""
import argparse
import concurrent.futures
import json
import pathlib
import threading
import time
import urllib.request

PROMPTS = {"en": "The sky is", "zh": "请用两句话说明春雨对农作物的作用。"}
clock = time.monotonic_ns


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def consume(stream, raw, r):
    ids, pieces, times = [], [], []
    stop = None
    done = False
    for line in stream:
        now = clock()
        raw.write(line)
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("unknown SSE record")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            break
        data = json.loads(payload)
        if data.get("error"):
            raise RuntimeError(str(data["error"]))
        if data.get("usage"):
            r["usage"] = data["usage"]
        if data.get("prompt_token_ids") is not None:
            r["prompt_token_ids"] = data["prompt_token_ids"]
        choices = data["choices"]
        if not choices:
            continue
        if len(choices) != 1 or choices[0]["index"] != 0:
            raise ValueError("invalid choices")
        choice = choices[0]
        text = choice["text"]
        token_ids = choice.get("token_ids") or []
        if choice.get("prompt_token_ids") is not None:
            r["prompt_token_ids"] = choice["prompt_token_ids"]
        if choice.get("finish_reason"):
            stop = choice["finish_reason"]
        if text:
            pieces.append(text)
            r.setdefault("first_text_ns", now)
            r["last_text_ns"] = now
        if token_ids:
            ids.extend(token_ids)
            times.append([now, len(token_ids)])
    r.update(text="".join(pieces), ids=ids, token_events=times, finish_reason=stop,
             end_ns=clock(), sse_done=done)
    n = r["usage"]["completion_tokens"]
    if (not done or not pieces or stop != "length" or n != r["request"]["max_tokens"]
            or r["usage"]["prompt_tokens"] <= 0):
        raise ValueError("incomplete response")
    if r["request"].get("return_token_ids") and len(ids) != n:
        raise ValueError("token IDs unavailable or inconsistent")
    r["ttft_text_ns"] = r["first_text_ns"] - r["begin_ns"]
    if len(ids) == n and times:
        r["ttft_token_ns"] = times[0][0] - r["begin_ns"]
        r["after_first_chunk_tokens"] = n - times[0][1]
        r["after_first_chunk_ns"] = times[-1][0] - times[0][0]
    r["ok"] = True


def request(args, name, index, prompt, count, barrier):
    data = dict(model="minicpm", prompt=PROMPTS[prompt], temperature=0, max_tokens=count,
                ignore_eos=True, stream=True, stream_options=dict(include_usage=True))
    if not args.text_only:
        data["return_token_ids"] = True
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions",
                                 data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    r = dict(request=data, ok=False, run=args.run, pair=args.pair, group=name, index=index)
    stem = args.out / f"{name}-{index:02d}"
    write(stem.with_suffix(".request.json"), data)
    try:
        with stem.with_suffix(".sse").open("xb") as raw:
            barrier.wait(timeout=10)
            r["begin_ns"] = clock()
            with opener.open(req, timeout=180) as stream:
                r["http"] = stream.status
                if stream.status != 200:
                    raise ValueError("HTTP failure")
                consume(stream, raw, r)
    except Exception as e:
        r.update(error=repr(e), end_ns=clock(), ok=False)
        if isinstance(e, urllib.error.HTTPError):
            r.update(http=e.code, detail=e.read(4096).decode("utf8", errors="replace"))
    write(stem.with_suffix(".json"), r)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--port", type=int, default=18481)
    p.add_argument("--pair", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = []
    plan = [("warm", "en", 8, 1)]
    for i in range(args.repeat):
        plan.extend([(f"en-{i}", "en", 32, 1), (f"zh-{i}", "zh", 32, 1),
                     (f"batch-{i}", "en", 32, 8)])
    for name, prompt, count, workers in plan:
        gate = threading.Barrier(workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda j: request(args, name, j, prompt, count, gate),
                                    range(workers)))
        s = dict(group=name, ok=all(r["ok"] for r in results), requests=workers,
                 pair=args.pair, run=args.run)
        if s["ok"]:
            ns = max(r["end_ns"] for r in results) - min(r["begin_ns"] for r in results)
            tokens = sum(r["usage"]["completion_tokens"] for r in results)
            s.update(wall_ns=ns, tokens=tokens, tokens_s=tokens * 1e9 / ns,
                     ttft_text_ns=[r["ttft_text_ns"] for r in results])
        summary.append(s)
        write(args.out / "summary.json", summary)
        print(json.dumps(s), flush=True)
        if not s["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
