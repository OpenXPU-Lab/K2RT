# SPDX-License-Identifier: Apache-2.0
"""Controlled instruction ablation. Each variant keeps both archive entries."""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import runpy
import time

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT / "client.py"))
SUFFIX = "\nUse exactly two lowercase words separated by a single space. No other characters."


def run(port, output, reverse=False):
    output.mkdir()
    rows = {}
    for role in ("cold", "reuse"):
        name = f"ctx128-{role}"
        item = api["read"](ROOT / "fixtures" / (name + ".json"))
        answers = item["goal"]["answer_words"]
        order = ("original", "explicit") if role == "cold" else ("explicit", "original")
        for style in order:
            request = deepcopy(item["request"])
            if reverse:
                # Change only the presentation order of the two closing entries.
                msg = request["messages"][-1]
                before = "Closing codes: A=coral, B=pearl."
                if msg["content"].count(before) != 1:
                    raise ValueError("unexpected archive")
                msg["content"] = msg["content"].replace(before, "Closing codes: B=pearl, A=coral.")
            if style == "explicit":
                request["messages"][-1]["content"] += SUFFIX
            key = f"{name}-{style}"
            start = time.monotonic()
            payload = api["capture"](port, request, output / (key + ".sse"), 150)
            row = api["parse_sse"](payload)
            n = row["prompt_tokens"]
            if not (n == 128 if style == "original" else 128 < n <= 192):
                raise ValueError("unexpected rendered length")
            goal = dict(item["goal"], prompt_target=n)
            row = api["validated"](row, goal, request["max_tokens"], "off")
            if not row["cache_gate"]:
                raise ValueError("unexpected reuse")
            row.update(byte_exact=row["answer"] == " ".join(answers),
                       sse_sha256=hashlib.sha256(payload).hexdigest(),
                       elapsed_seconds=time.monotonic()-start)
            api["record"](output / (key + ".json"), row)
            rows[key] = row
    api["record"](output / "results.json", rows)


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--port", type=int, default=23063)
    opts.add_argument("--output", type=Path, required=True)
    opts.add_argument("--reverse", action="store_true")
    args = opts.parse_args()
    run(args.port, args.output, args.reverse)
