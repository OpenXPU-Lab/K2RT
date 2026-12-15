# SPDX-License-Identifier: Apache-2.0
"""Compare the same rendered tokens with and without a primed KV prefix on a local engine."""
import argparse
import http.client
import json
from pathlib import Path
import re
import time


def complete(ids, cache, limit, port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1000)
    req = {"prompt": ids, "cache_prompt": cache, "id_slot": 0, "n_predict": limit,
           "stream": False, "return_tokens": True, "temperature": 0, "top_p": 1,
           "top_k": 0, "min_p": 0, "repeat_penalty": 1, "frequency_penalty": 0,
           "presence_penalty": 0}
    start = time.monotonic_ns()
    try:
        conn.request("POST", "/completion", json.dumps(req), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"completion failed with HTTP {response.status}")
    finally:
        conn.close()
    result = json.loads(data)
    if result["tokens_evaluated"] != len(ids) or result["truncated"]:
        raise ValueError("incomplete prompt")
    if not isinstance(result["tokens"], list) or not result["tokens"] or result["tokens_predicted"] < 1:
        raise ValueError("missing response tokens")
    result["wall_ns"] = time.monotonic_ns() - start
    return result


def assess(cold, prime, warm, a, b, answer):
    lcp = next((i for i, p in enumerate(zip(a, b)) if p[0] != p[1]), min(len(a), len(b)))
    reused = [x["timings"]["cache_n"] for x in (cold, prime, warm)]
    if reused[:2] != [0, 0] or not 0 < reused[2] <= lcp < len(b):
        raise ValueError("missing or invalid reuse evidence")

    def score(x):
        words = re.findall("[a-z]+", x["content"].lower())
        it = iter(words)
        return dict(exact=words == answer, ordered=all(w in it for w in answer))

    return dict(reused=reused, lcp=lcp, token_parity=cold["tokens"] == warm["tokens"],
                text_parity=cold["content"] == warm["content"], cold=score(cold), warm=score(warm))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("length", type=int, choices=(128, 512, 2048))
    parser.add_argument("--port", type=int, default=23062)
    args = parser.parse_args()
    cases = json.loads(args.plan.read_bytes())["cases"]
    a = cases[f"ctx{args.length}-cold"]["rendered_ids"]
    target = cases[f"ctx{args.length}-reuse"]
    b = target["rendered_ids"]
    if len(a) != args.length or len(b) != args.length:
        raise ValueError("unexpected ladder plan")
    args.out.mkdir(mode=0o700)
    values = []
    for key, ids, cache, n in (("cold", b, False, 64), ("prime", a, False, 1), ("warm", b, True, 64)):
        result = complete(ids, cache, n, args.port)
        (args.out / f"{key}.json").write_text(json.dumps(result), encoding="utf-8")
        values.append(result)
    summary = assess(*values, a, b, target["goal"]["answer_words"])
    (args.out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
