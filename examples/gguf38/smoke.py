# SPDX-License-Identifier: Apache-2.0
"""Run a complete GGUF through the upstream Kunlun llama.cpp smoke executable."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fields(line):
    values = [item.split("=", 1) for item in line.split()]
    require(all(len(item) == 2 and all(item) for item in values), "malformed diagnostic fields")
    result = dict(values)
    require(len(result) == len(values), "duplicate diagnostic field")
    return result


def one(lines, marker):
    matches = [line.removeprefix(marker) for line in lines if line.startswith(marker)]
    require(len(matches) == 1, f"expected one {marker.strip()} record")
    return matches[0]


def rate(count, ms):
    return 1000.0 * count / ms if count and ms > 0 else None


def native_result(lines, mode, positions, context, batch, ubatch):
    prompt = [int(word) for word in one(lines, "K200INPUT ").split()]
    token_line = one(lines, "TOKENS mode=").split()
    require(token_line[0] == mode, "child returned the wrong execution mode")
    generated = [int(word) for word in token_line[1:]]
    init = fields(one(lines, "K200INIT "))
    perf = fields(one(lines, "K200PERF "))
    require(0 < len(prompt) and 0 < len(generated) <= positions, "invalid token count")
    require(all(token >= 0 for token in prompt + generated), "negative token ID")
    expected = dict(ctx=context, batch=batch, ubatch=ubatch, positions=positions,
                    prompt_tokens=len(prompt), teacher_forced=0)
    require(all(int(init[key]) == value for key, value in expected.items()), "child context or sampling mismatch")
    pp_tokens, tg_steps = int(perf["pp_tokens"]), int(perf["tg_steps"])
    require(int(perf["trial"]) == 0 and pp_tokens == len(prompt) and tg_steps == len(generated) - 1,
            "child timing denominators do not match token IDs")
    pp_ms, tg_ms = float(perf["pp_ms"]), float(perf["tg_ms"])
    first_ms = float(perf["first_process_ms"])
    startup = {key: float(init[key]) for key in ("backend_ms", "model_ms", "context_ms")}
    require(all(math.isfinite(value) and value >= 0 for value in [pp_ms, tg_ms, first_ms, *startup.values()]),
            "nonfinite or negative timing")
    require(pp_ms >= first_ms and bool(tg_ms) == bool(tg_steps), "inconsistent timing intervals")
    return {"prompt_ids": prompt, "generated_ids": generated, "startup": startup,
            "performance": {"pp_tokens": pp_tokens, "pp_ms": pp_ms, "pp_tps": rate(pp_tokens, pp_ms),
                            "tg_steps": tg_steps, "tg_ms": tg_ms, "tg_tps": rate(tg_steps, tg_ms),
                            "first_process_ms": first_ms}}


def backend(name):
    if name.startswith("CPU"):
        return "cpu"
    if name in {"KUNLUN0", "KUNLUN1", "KUNLUN_Split0", "KUNLUN_Split1"}:
        return "k200"
    return "other"


def placement(lines, bridge):
    records = Counter()
    dispatch = []
    for line in lines:
        if line.startswith("K2RT38_REJECT"):
            raise EvidenceError("bridge rejected the requested placement")
        if line.startswith("K2RT38_DISPATCH "):
            row = fields(line.removeprefix("K2RT38_DISPATCH "))
            for key in ("pd", "m", "k", "n", "count"):
                row[key] = int(row[key])
            require(row["pd"] in (0, 1) and all(row[key] > 0 for key in ("m", "k", "n", "count")),
                    "invalid bridge dispatch record")
            dispatch.append(row)
        if bridge != "off" and line.startswith("K2RT38_GRAPH "):
            row = fields(line.removeprefix("K2RT38_GRAPH "))
            if row["phase"] in {"pp", "tg"}:
                shape = tuple(int(row[key]) for key in ("m", "k", "n"))
                key = row["phase"], row["device"], row["op"], row["src0"], shape
                count = int(row["count"])
                require(count > 0 and key[1] and key[2], "invalid bridge observation")
                records[key] += count
        if bridge == "off" and line.startswith("K200OP "):
            row = fields(line.removeprefix("K200OP "))
            phase, operation, buffer, weight_type, dimensions = row["key"].split("|")
            if phase in {"pp", "tg"}:
                count = int(row["calls"])
                require(count > 0 and buffer and operation, "invalid callback observation")
                records[phase, buffer, operation, weight_type, tuple(map(int, dimensions.split("x")))] += count
    require(records, "no prefill/decode placement evidence in the selected source")
    phases = {}
    for (phase, name, operation, weight_type, shape), count in sorted(records.items()):
        phases.setdefault(phase, []).append({"name": name, "backend_class": backend(name),
                                              "operation": operation, "src0_type": weight_type.lower(),
                                              "shape": shape, "count": count})
    source = "upstream_node_output_buffer" if bridge == "off" else "bridge_scheduler_backend"
    return {"source": source, "phases": phases, "bridge_dispatch": dispatch}


def check_placement(evidence, mode, expected_q6, strict_q4, tg_steps, pd=0, bridge="off"):
    phases = ["pp", "tg"] if tg_steps else ["pp"]
    for phase in phases:
        rows = evidence["phases"].get(phase, [])
        counts = Counter()
        for row in rows:
            if row["operation"] == "MUL_MAT":
                counts[row["backend_class"], row["src0_type"]] += row["count"]
        if mode == "cpu":
            require(any(row["backend_class"] == "cpu" for row in rows)
                    and not any(row["backend_class"] == "k200" for row in rows)
                    and counts["cpu", "q4_0"] > 0 and not counts["other", "q4_0"],
                    f"CPU-only placement was not established at {phase}")
        else:
            require(counts["k200", "q4_0"] > 0, f"no observed K200 Q4_0 matmul at {phase}")
            if mode == "mixed":
                require(not any(row["name"] in {f"KUNLUN{1-pd}", f"KUNLUN_Split{1-pd}"} for row in rows),
                        f"single-PD audit observed operations on the other PD at {phase}")
            if strict_q4:
                require(not (counts["cpu", "q4_0"] or counts["other", "q4_0"]),
                        f"strict Q4_0 placement rejected CPU or unattributed matmul at {phase}")
        if expected_q6 != "report":
            require(counts[expected_q6, "q6_k"] > 0
                    and not any(counts[kind, "q6_k"] for kind in {"cpu", "k200", "other"} - {expected_q6}),
                    f"Q6_K placement {expected_q6} was not established at {phase}")
        if bridge == "route":
            require(any(row["phase"] == phase and row["pd"] == pd for row in evidence["bridge_dispatch"]),
                    f"no completed bridge dispatch on the requested PD at {phase}")


# These controls affect the smoke harness, including the diagnostic timing path.
HARNESS_ENV = {
    "K200_BATCH", "K200_CAPTURE_GLU", "K200_CAPTURE_LAYER", "K200_CHECK_KV_MUTATIONS",
    "K200_CHECK_STATE", "K200_CTX", "K200_FLASH", "K200_IGNORE_EOS", "K200_INPUT_IDS",
    "K200_NO_DUMP", "K200_PP_LENGTHS", "K200_PROFILE_PHASE", "K200_PROMPT_FILE",
    "K200_REPEATS", "K200_ROW_MAIN_ONLY", "K200_TASK_MANIFEST", "K200_TEACHER_DIR",
    "K200_TEACHER_FILE", "K200_TRACE_LAYOUT", "K200_TRACE_OPS", "K200_UBATCH",
    "K200_WARMUP", "GGML_KUNLUN_DIAGNOSTICS", "GGML_KUNLUN_TEACHER_TOKENS", "GGML_SCHED_DEBUG", "K2RT_BRIDGE38",
    "KUNLUN_Q6_K_SDNN",
}


def run_native(args, out, stem, environment):
    mode = {"cpu": "cpu", "mixed": "none", "layer": "layer", "row": "row"}[args.mode]
    argv = [str(args.smoke), str(args.model), mode, str(args.positions), str(out / f"{stem}.logits.f32"),
            str(args.pd)]
    start = time.monotonic()
    with (out / f"{stem}.stdout").open("xb") as stdout, (out / f"{stem}.stderr").open("xb") as stderr:
        completed = subprocess.run(argv, env=environment, stdout=stdout, stderr=stderr,
                                   timeout=args.timeout_s, check=False)
    wall_ms = (time.monotonic() - start) * 1000
    require(completed.returncode == 0, f"{stem} exited with status {completed.returncode}")
    lines = (out / f"{stem}.stderr").read_text(encoding="utf-8", errors="replace").splitlines()
    result = native_result(lines, mode, args.positions, args.ctx, args.batch, args.ubatch)
    result.update(argv=argv, subprocess_wall_ms=wall_ms)
    return lines, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--smoke-sha256")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for raw evidence and JSON")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path)
    prompt.add_argument("--prompt-ids", type=Path, help="previously recorded IDs, including any required BOS")
    parser.add_argument("--mode", choices=("cpu", "mixed", "layer", "row"), required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), default=0)
    parser.add_argument("--bridge", choices=("off", "observe", "route"), default="off")
    parser.add_argument("--strict-q4", action="store_true", help="require observed Q4_0 MUL_MAT on K200")
    parser.add_argument("--q6", choices=("report", "cpu", "k200"), default="report")
    parser.add_argument("--positions", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--ubatch", type=int, default=8)
    parser.add_argument("--flash", choices=("on", "off"), default="off")
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--save-logits", action="store_true", help="dump logits in a separate evidence run")
    args = parser.parse_args()

    require(args.mode == "mixed" or args.pd == 0, "only single-PD mixed mode accepts --pd 1")
    require(args.mode != "cpu" or (args.q6 != "k200" and not args.strict_q4), "incompatible CPU placement options")
    require(args.bridge != "route" or args.mode == "mixed", "bridge routing requires single-PD mixed mode")
    require(1 <= args.ubatch <= args.batch <= args.ctx <= 1048576 and 1 <= args.positions <= min(args.ctx, 8192),
            "invalid context, batch, ubatch or positions")
    require(math.isfinite(args.timeout_s) and 0 < args.timeout_s <= 3600, "invalid timeout")
    args.smoke = args.smoke.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    with args.model.open("rb") as model:
        require(model.read(4) == b"GGUF", "not a GGUF model")
    model_digest = sha256(args.model)
    smoke_digest = sha256(args.smoke)
    require(model_digest == args.model_sha256, "model SHA-256 mismatch")
    require(not args.smoke_sha256 or smoke_digest == args.smoke_sha256, "smoke SHA-256 mismatch")
    if args.prompt_ids:
        raw_prompt = args.prompt_ids.read_bytes()
        require(re.fullmatch(rb"[ \r\n\t]*[0-9]+(?:[ \r\n\t]+[0-9]+)*[ \r\n\t]*", raw_prompt),
                "expected decimal token IDs separated by whitespace")
    elif args.prompt_file:
        raw_prompt = args.prompt_file.read_bytes()
    else:
        raw_prompt = args.prompt.encode("utf-8")
    require(0 < len(raw_prompt) <= 1024 * 1024 and b"\0" not in raw_prompt, "empty or invalid prompt")
    raw_prompt.decode("utf-8")
    out = args.output.resolve()
    out.mkdir(exist_ok=False)

    environment = {name: value for name, value in os.environ.items() if name not in HARNESS_ENV}
    original_prompt = out / ("request.ids" if args.prompt_ids else "prompt.txt")
    original_prompt.write_bytes(raw_prompt)
    prompt_var = "K200_INPUT_IDS" if args.prompt_ids else "K200_PROMPT_FILE"
    selected_env = {prompt_var: str(original_prompt), "K200_BATCH": str(args.batch), "K200_CTX": str(args.ctx),
                    "K200_UBATCH": str(args.ubatch), "K200_FLASH": str(int(args.flash == "on")),
                    "K200_REPEATS": "1", "K200_NO_DUMP": "1"}
    if args.bridge != "off":
        selected_env["K2RT_BRIDGE38"] = args.bridge
    if args.q6 != "report":
        selected_env["KUNLUN_Q6_K_SDNN"] = str(int(args.q6 == "k200"))
    environment.update(selected_env)
    report = {"schema": "k2rt.community-llama-smoke.v1", "mode": args.mode, "pd": args.pd,
              "bridge": args.bridge, "model_bytes": args.model.stat().st_size, "model_sha256": model_digest,
              "smoke_sha256": smoke_digest, "prompt_sha256": sha256(original_prompt), "settings": selected_env,
              "placement_requirements": {"strict_q4": args.strict_q4 or args.bridge == "route", "q6": args.q6}}
    try:
        native_log, normal = run_native(args, out, "normal", environment)
        report["normal"] = normal
        ids_path = out / "prompt.ids"
        ids_path.write_bytes((" ".join(map(str, normal["prompt_ids"])) + "\n").encode("ascii"))
        if args.prompt_ids:
            require(normal["prompt_ids"] == [int(value) for value in raw_prompt.split()], "input token IDs changed")
        if args.bridge == "off" or args.save_logits:
            audit_env = dict(environment)
            audit_env.pop("K200_PROMPT_FILE", None)
            audit_env["K200_INPUT_IDS"] = str(ids_path)
            audit_env["GGML_KUNLUN_DIAGNOSTICS"] = "1"
            if args.bridge == "off":
                audit_env["K200_TRACE_OPS"] = "1"
            if args.save_logits:
                audit_env.pop("K200_NO_DUMP")
            audit_log, audit_result = run_native(args, out, "audit", audit_env)
            require(all(normal[key] == audit_result[key] for key in ("prompt_ids", "generated_ids")),
                    "same-request diagnostic changed token IDs")
            require((out / "normal.stdout").read_bytes() == (out / "audit.stdout").read_bytes(),
                    "same-request diagnostic changed output text")
            audit_result.pop("performance")
            report["audit"] = audit_result
            if args.save_logits:
                logits = out / "audit.logits.f32"
                size = logits.stat().st_size
                require(size > 0 and size % (4 * len(normal["generated_ids"])) == 0, "invalid audit logits extent")
                report["audit"]["logits"] = {"bytes": size, "sha256": sha256(logits)}
            if args.bridge == "off":
                native_log = audit_log
        report["placement"] = placement(native_log, args.bridge)
        check_placement(report["placement"], args.mode, args.q6, report["placement_requirements"]["strict_q4"],
                        normal["performance"]["tg_steps"], args.pd, args.bridge)
        if args.bridge == "route":
            path = Path(__file__).resolve().parent / "kvguard/verify_route.py"
            spec = importlib.util.spec_from_file_location("verify_completed_route", path)
            verifier = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(verifier)
            for name in (["normal", "audit"] if args.save_logits else ["normal"]):
                report[name]["route"] = verifier.inspect(
                    (out / f"{name}.stderr").read_bytes(), args.pd,
                    require_tg=bool(normal["performance"]["tg_steps"]))
        text = (out / "normal.stdout").read_bytes()
        report["text"] = text.decode("utf-8", errors="replace")
        report["passed"] = True
    except (ValueError, KeyError, IndexError, OSError, subprocess.TimeoutExpired) as exc:
        report.update(passed=False, error=str(exc))
    (out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    if not report["passed"]:
        raise EvidenceError(report["error"])
    sys.stdout.buffer.write(text)
    print(json.dumps(normal["performance"], allow_nan=False), file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"smoke: {error}", file=sys.stderr)
        sys.exit(1)
