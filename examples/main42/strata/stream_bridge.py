# SPDX-License-Identifier: Apache-2.0
"""Feed native sampled IDs to the existing Strata line protocol as they arrive."""

import argparse
import http.client
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time


from bridge_protocol import error, get_json, request_payload, say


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


class Generation:
    def __init__(self, config, payload):
        self.config = config
        self.payload = payload
        self.ledger = TokenLedger(payload, config["vocab_size"], frozenset(config["eos_ids"]))
        self.lock = threading.Lock()
        self.stopped = False
        self.finished = False
        self.sock = None
        self.made = 0
        self.start_ns = time.monotonic_ns()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def trace(self, kind, **fields):
        if self.config.get("trace"):
            value = {"kind": kind, "generation_ns": self.start_ns, "monotonic_ns": time.monotonic_ns(), **fields}
            print("SSE40 " + json.dumps(value, separators=(",", ":")), file=sys.stderr, flush=True)

    def stop(self):
        with self.lock:
            if self.finished:
                return
            self.stopped = True
            if self.sock is not None:
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def run(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.config["engine_port"],
                                                timeout=self.config["generation_timeout"])
        self.trace("start", prompt_tokens=self.ledger.prompt_size, limit=self.ledger.limit)
        try:
            connection.connect()
            with self.lock:
                self.sock = connection.sock
                if self.stopped:
                    return
            connection.request("POST", "/completion", json.dumps(self.payload),
                               {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
            with connection.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                    raise ValueError(f"native streaming /completion returned HTTP {response.status}: "
                                     f"{response.read(4096).decode(errors='replace')}")
                self.trace("headers")
                for event in events(response):
                    received_ns = time.monotonic_ns()
                    token = self.ledger.accept(event)
                    with self.lock:
                        if self.stopped:
                            return
                        if token is not None and token not in self.ledger.eos_ids:
                            say(f"T {token}")
                            self.made += 1
                            self.trace("token", index=self.made, token=token, received_ns=received_ns,
                                       native_content_bytes=len(event["content"].encode("utf-8")))
                if self.ledger.final is None:
                    raise ValueError("native completion stream ended without a validated final ledger")
            with self.lock:
                if self.stopped:
                    return
                finish, prompt_ms, predicted_ms, reused = self.ledger.final
                self.finished = True
                self.made = len(self.ledger.ids)
                done = f"DONE {self.made} {self.ledger.prompt_size} {prompt_ms:.3f} {predicted_ms:.3f} {finish} 0 0 {reused} 0 0"
                terminal = self.ledger.ids[-1] if finish == "stop" else None
                say(f"T {terminal}\n{done}" if terminal is not None else done)
                self.trace("done", tokens=self.ledger.ids, terminal=terminal, finish=finish,
                           prompt_ms=prompt_ms, predicted_ms=predicted_ms, reused=reused)
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
            with self.lock:
                if not self.stopped and not self.finished:
                    self.finished = True
                    error(exc)
                    self.trace("error", error=str(exc))
        finally:
            connection.close()
            with self.lock:
                self.sock = None
                if self.stopped and not self.finished:
                    self.finished = True
                    say(f"DONE {self.made} {self.ledger.prompt_size} 0 0 cancel 0 0 0 0 0")
                    self.trace("cancel", tokens_sent=self.made)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="Strata native sampled-token bridge 40")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--bridge-config", type=Path)
    parser.add_argument("--max-ctx", type=int)
    args = parser.parse_args()
    if args.features:
        say("features vision=0 mtp=0")
        return 0
    if not args.serve or not args.max_ctx or args.bridge_config is None:
        parser.error("--serve, --bridge-config and --max-ctx are required")
    config = json.loads(args.bridge_config.read_bytes())
    try:
        port = config["engine_port"]
        if get_json(port, "/health").get("status") != "ok":
            raise ValueError("llama-server is not healthy")
        props = get_json(port, "/props")
        actual = Path(props["model_path"])
        if not actual.is_absolute() or not actual.samefile(config["model_path"]):
            raise ValueError("llama-server is serving a different model path")
        context = props["default_generation_settings"]["n_ctx"]
        if context not in (args.max_ctx, ((args.max_ctx + 255) // 256) * 256) or props["total_slots"] != 1:
            raise ValueError("llama-server must expose the configured context and one slot")
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        error(exc)
        return 1

    say(f"INFO engine=llama-native-sse-bridge arch={config['arch']} backend=cpu vocab={config['vocab_size']} images=0")
    say(f"READY {args.max_ctx} stop")
    current = None
    for text in sys.stdin:
        line = text.strip()
        if line == "QUIT":
            break
        if line == "STOP":
            if current:
                current.stop()
            continue
        if not line.startswith("GEN "):
            error("stream bridge accepts GEN, STOP and QUIT")
            continue
        if current:
            current.thread.join(timeout=0.2)
            if current.thread.is_alive():
                error("another generation is running")
                continue
        try:
            payload = request_payload(line, args.max_ctx, config.get("reuse_prefix", False), config.get("max_completion_tokens", 0))
            if max(payload["prompt"]) >= config["vocab_size"]:
                raise ValueError("prompt ID outside configured vocabulary")
            payload.update(stream=True, return_progress=False)
        except (IndexError, ValueError) as exc:
            error(exc)
            continue
        current = Generation(config, payload)
    if current and current.thread.is_alive():
        current.stop()
        current.thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
