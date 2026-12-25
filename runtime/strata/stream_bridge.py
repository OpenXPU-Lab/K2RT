# SPDX-License-Identifier: Apache-2.0
"""Feed native sampled IDs to the existing Strata line protocol as they arrive."""

import argparse
import http.client
import json
from pathlib import Path
import socket
import sys
import threading
import time


if __package__:
    from .bridge_protocol import error, get_json, request_payload, say, events, TokenLedger, stream_payload
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bridge_protocol import error, get_json, request_payload, say, events, TokenLedger, stream_payload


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
            payload = stream_payload(line, args.max_ctx, config)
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
