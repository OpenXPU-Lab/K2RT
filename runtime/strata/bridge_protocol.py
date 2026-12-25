# SPDX-License-Identifier: Apache-2.0
"""Strata GEN and native sampled-token stream validation, independent of transport."""
import json
import math


SAMPLING_KEYS = {
    "temperature": ("temperature", float), "top_p": ("top_p", float),
    "top_k": ("top_k", int), "min_p": ("min_p", float), "seed": ("seed", int),
    "penalty_repeat": ("repeat_penalty", float), "penalty_freq": ("frequency_penalty", float),
    "penalty_present": ("presence_penalty", float), "penalty_last_n": ("repeat_last_n", int),
}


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


def events(response):
    data = []
    for line in response:
        field = line.removesuffix(b"\n").removesuffix(b"\r")
        if not field:
            if data:
                yield json.loads(b"\n".join(data).decode("utf-8"))
                data.clear()
        elif field.startswith(b"data:"):
            data.append(field[5:].removeprefix(b" "))
        elif not field.startswith(b":"):
            raise ValueError("unexpected field on the native completion stream")
    if data:
        raise ValueError("native completion stream ended inside an event")


class TokenLedger:
    def __init__(self, payload, vocab, eos_ids):
        self.prompt_size = len(payload["prompt"])
        self.limit = payload["n_predict"]
        self.vocab = vocab
        self.eos_ids = eos_ids
        self.ids = []
        self.final = None

    def accept(self, event):
        if not isinstance(event, dict):
            raise ValueError("native completion event must be an object")
        if "error" in event:
            raise ValueError(event["error"])
        if self.final is not None:
            raise ValueError("event followed the final native completion")
        if type(event.get("tokens_evaluated")) is not int or event["tokens_evaluated"] != self.prompt_size:
            raise ValueError("native completion changed the supplied prompt length")
        count = event.get("tokens_predicted")
        ids = event.get("tokens")
        if (type(count) is not int or not isinstance(ids, list)
                or any(type(token) is not int or not 0 <= token < self.vocab for token in ids)):
            raise ValueError("malformed native token count or IDs")
        if event.get("stop") is True:
            if count != len(self.ids) or ids != self.ids or event.get("truncated") is not False:
                raise ValueError("final native ledger differs from emitted partial IDs, or prompt was truncated")
            stop_type = event["stop_type"]
            last_is_eos = bool(ids and ids[-1] in self.eos_ids)
            if stop_type == "eos" and last_is_eos:
                finish = "stop"
            elif stop_type == "limit" and count == self.limit and not last_is_eos:
                finish = "length"
            else:
                raise ValueError("native stop reason disagrees with sampled IDs or the requested limit")
            timings = event["timings"]
            reused = timings.get("cache_n", 0)
            prompt_ms = float(timings["prompt_ms"])
            predicted_ms = float(timings["predicted_ms"])
            if (type(reused) is not int or not 0 <= reused <= self.prompt_size
                    or not all(math.isfinite(n) and n >= 0 for n in (prompt_ms, predicted_ms))):
                raise ValueError("invalid native timing counters")
            self.final = (finish, prompt_ms, predicted_ms, reused)
            return None
        if event.get("stop") is not False or count != len(self.ids) + 1 or count > self.limit or len(ids) != 1:
            raise ValueError("gap, repeat or non-token event on the native completion stream")
        if self.ids and self.ids[-1] in self.eos_ids:
            raise ValueError("native completion sampled again after EOS")
        self.ids.append(ids[0])
        return ids[0]


def stream_payload(line, context, config):
    """Validate a single GEN line against the parent-selected model."""
    if not line.startswith("GEN ") or len(line.split()) < 3:
        raise ValueError("expected a GEN command with length and prompt")
    payload = request_payload(line, context, config.get("reuse_prefix", False),
                              config.get("max_completion_tokens", 0))
    if max(payload["prompt"]) >= config["vocab_size"]:
        raise ValueError("prompt ID outside configured vocabulary")
    payload.update(stream=True, return_progress=False)
    return payload


def stream_lines(response, payload, config):
    """Yield wire records. Only DONE commits a validated generation.

    The parent checks the model, context, transport status and cancellation.
    An error after partial output must terminate this request without retry.
    """
    ledger = TokenLedger(payload, config["vocab_size"], frozenset(config["eos_ids"]))
    for event in events(response):
        token = ledger.accept(event)
        if token is not None and token not in ledger.eos_ids:
            yield f"T {token}"
    if ledger.final is None:
        raise ValueError("native completion stream ended without a validated final ledger")
    finish, prompt_ms, predicted_ms, reused = ledger.final
    if finish == "stop":
        yield f"T {ledger.ids[-1]}"
    yield (f"DONE {len(ledger.ids)} {ledger.prompt_size} {prompt_ms:.3f} {predicted_ms:.3f} "
           f"{finish} 0 0 {reused} 0 0")


def say(line):
    print(line, flush=True)


def error(message):
    say("ERR " + " ".join(str(message).split())[:2048])


def get_json(port, target):
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", target)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"llama-server {target} returned HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()
