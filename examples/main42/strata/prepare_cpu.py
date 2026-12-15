# SPDX-License-Identifier: Apache-2.0
"""Prepare the model's own Strata tokenizer and local service config."""

import argparse
import json
from pathlib import Path
import shlex
import sys


ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", type=Path, required=True, help="Strata checkout root")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--engine-port", type=int, required=True)
    parser.add_argument("--api-port", type=int, required=True)
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--generation-timeout", type=int, default=300)
    parser.add_argument("--max-completion-tokens", type=int, default=0)
    parser.add_argument("--max-queue", type=int, default=-1)
    args = parser.parse_args()
    sys.path.insert(0, str(args.strata.resolve(strict=True) / "terminal/tools"))
    from gguf_reader import GGUFFile
    from strata_tokenizer import extract
    if args.context < 32 or not all(0 < port < 65536 for port in (args.engine_port, args.api_port)):
        parser.error("invalid context or port")
    if args.engine_port == args.api_port:
        parser.error("engine and API ports must be distinct")
    if args.generation_timeout <= 0:
        parser.error("generation timeout must be positive")
    if not 0 <= args.max_completion_tokens <= args.context:
        parser.error("completion cap must be zero (disabled) or fit the context")
    if not -1 <= args.max_queue <= 4096:
        parser.error("queue limit must be -1 (upstream default) or 0 through 4096")

    model = args.model.resolve(strict=True)
    metadata = GGUFFile(model).metadata
    arch = metadata["general.architecture"]
    if arch != "qwen4exp":
        parser.error("this adapter requires a Qwen4Exp GGUF")
    if metadata["tokenizer.ggml.model"] != "gpt2" or not metadata.get("tokenizer.chat_template"):
        parser.error("the Strata bridge requires a GGUF BPE tokenizer and its own chat template")
    out = args.output.resolve()
    out.mkdir(parents=True)
    tokenizer = extract(model, out)
    vocab = json.loads((out / "tokenizer" / "vocab.json").read_bytes())
    eos_ids = sorted({vocab[name] for name in ("<|im_end|>", "<|endoftext|>") if name in vocab})
    if eos_ids != [248044, 248046]:
        raise ValueError("Qwen4 end-of-generation IDs differ from the pinned Strata dialect")
    launcher = out / "llama-sse-bridge"
    command = shlex.join([sys.executable, "-B", str(ROOT / "stream_bridge.py")])
    launcher.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    launcher.chmod(0o700)
    write_json(out / "bridge.json", {
        "model_path": str(model), "engine_port": args.engine_port,
        "arch": arch, "vocab_size": tokenizer["vocab_size"], "reuse_prefix": args.reuse_prefix,
        "eos_ids": eos_ids, "generation_timeout": args.generation_timeout,
        "max_completion_tokens": args.max_completion_tokens, "trace": True,
    })
    cfg = {
        "exe": str(launcher),
        "cwd": str(out), "tokenizer": str(out / "tokenizer"),
        "args": ["--bridge-config", str(out / "bridge.json"), "--max-ctx", str(args.context)],
        "arch": "qwen4exp_q4_lite",
        "model_name": model.name.removesuffix(".gguf"), "backend": "cpu", "parallel": 1,
        "host": "127.0.0.1", "port": args.api_port, "open_browser": False,
        "log": str(out / "bridge.log"), "engine_silence_s": args.generation_timeout + 30, "reasoning_effort": "off",
    }
    if args.max_queue >= 0:
        cfg["max_queue"] = args.max_queue
    write_json(out / "run.json", cfg)
    print(out / "run.json")


if __name__ == "__main__":
    main()
