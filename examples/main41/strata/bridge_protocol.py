# SPDX-License-Identifier: Apache-2.0
"""Small Strata resident-engine line protocol adapter used by the SSE bridge."""

import http.client
import json
import math


SAMPLING_KEYS = {
    "temperature": ("temperature", float), "top_p": ("top_p", float),
    "top_k": ("top_k", int), "min_p": ("min_p", float), "seed": ("seed", int),
    "penalty_repeat": ("repeat_penalty", float), "penalty_freq": ("frequency_penalty", float),
    "penalty_present": ("presence_penalty", float), "penalty_last_n": ("repeat_last_n", int),
}


def say(line):
    print(line, flush=True)


def error(message):
    say("ERR " + " ".join(str(message).split())[:2048])


def request_payload(line, context, reuse_prefix=False, max_completion_tokens=0):
    _, limit, *tail = line.split()
    ids = [int(value) for value in tail.pop().split(",")]
    limit = int(limit)
    if min(ids) < 0 or limit < 1 or len(ids) + limit > context:
        raise ValueError("invalid token IDs or generation length for the configured context")
    if max_completion_tokens and limit > max_completion_tokens:
        raise ValueError(f"set max_tokens to at most {max_completion_tokens}")
    payload = {
        "prompt": ids, "n_predict": limit, "stream": False, "return_tokens": True,
        "cache_prompt": reuse_prefix, "temperature": 0, "top_p": 1, "top_k": 0,
        "min_p": 0, "repeat_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
    }
    for option in tail:
        key, value = option.split("=", 1)
        if key not in SAMPLING_KEYS:
            raise ValueError(f"bridge does not support GEN option {key}")
        target, parse = SAMPLING_KEYS[key]
        number = parse(value)
        if not math.isfinite(number):
            raise ValueError(f"non-finite sampling value for {key}")
        payload[target] = number
    return payload


def get_json(port, target):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", target)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"llama-server {target} returned HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()
