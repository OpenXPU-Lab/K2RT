"""Issue short indexed diagnostic requests to the temporary service."""
import argparse
from pathlib import Path
import json
import time
from urllib.request import Request, ProxyHandler, build_opener
from fixed_batch import EN, ZH, collect, dump


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18481)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capture-dir", type=Path, required=True)
    a = p.parse_args()
    if not 1024 <= a.port <= 65535 or not (a.capture_dir/"events.tsv").is_file():
        raise SystemExit("missing capture target or invalid port")
    a.out.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{a.port}/v1/completions"
    op = build_opener(ProxyHandler({}))
    batches = [("single", [EN]), ("eight-rows", [EN+EN]), ("same", [EN]*8),
               ("mixed", [EN, ZH]*4), ("reverse", [ZH, EN]*4), ("single-zh", [ZH])]
    for i, (name, prompts) in enumerate(batches, 1):
        data = dict(model="minicpm", prompt=prompts, temperature=0, ignore_eos=True,
                    return_token_ids=True, stream=True, max_tokens=4, stream_options={"include_usage": True})
        dump(a.out/f"{name}.request.json", data)
        req = Request(url, data=json.dumps(data).encode(), headers={"Content-Type":"application/json"})
        tmp = a.capture_dir/f"next-{i}"
        tmp.write_bytes(str(i).encode())
        tmp.replace(a.capture_dir/"phase")
        with (a.out/f"{name}.sse").open("xb") as raw, op.open(req, timeout=90) as resp:
            def lines():
                for line in resp:
                    raw.write(line)
                    yield time.monotonic_ns(), line
            rows, usage = collect(lines(), prompts, 4)
        dump(a.out/f"{name}.json", dict(phase=i, name=name, choices=rows, usage=usage))
        print(i, name, usage, flush=True)


if __name__ == "__main__":
    main()
