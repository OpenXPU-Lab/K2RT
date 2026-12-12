"""One CPU-only Qwen4 observation under the caller's verified exclusive window.

Caller pins the two model files and the llama/ggml set. No accelerator variables
are inherited. The local output directory must be fresh for each observation.
"""
import os
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(os.environ["K2RT_QWEN_ROOT"])
BIN = ROOT / "build-cpu-01/bin"
EXE = ROOT / "adapter-01/greedy-common"
FIRST = Path(os.environ["K2RT_QWEN_MODEL"])
PROMPT = "def add(a, b):\n    return a + b\n"
TOKENS = [727, 884, 2784, 11, 292, 1590, 198, 262, 460, 264, 478, 292, 198]
EXPECTED = [727, 1146, 2784, 11, 292, 1590, 198, 262, 460, 264, 471, 292, 198, 727, 15144, 2784]
GOLD = [
    "0ef36577882797b33766fc144e6b9d3f332de51f80591e01ba3f9972e9b22064",
    "885eb5bb8123b6445b85afaa8f268abbf03577e979da31b184bb5dff4391944b",
    "3fc1feca126d9da0370033116f0f6c4541f8fcc322feb85ddc1eab53405239a3",
    "185288130782303277a8e5b81af17518ed01d476bdb61d94151c65ff83a9c1da",
]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def parse(out, err, cap, capture):
    lines = out.splitlines()
    require([l for l in lines if l.startswith("PROMPT_IDS")] ==
            ["PROMPT_IDS " + " ".join(map(str, TOKENS))], "unexpected input tokens")
    require("912 tensors" in err and "qwen4exp" in err and "CPU_REPACK" in err, "model layout")
    setup, = (l for l in lines if l.startswith("SETUP "))
    fields = dict(x.split("=") for x in setup.split()[1:])
    require(int(fields["capture"]) == capture, "capture mode")
    runs = []
    for idx, line in enumerate(lines):
        if not line.startswith("RUN "):
            continue
        stats = dict(x.split("=") for x in line.split()[1:])
        row = {k: float(v) if k.endswith("_ms") else (v if k == "arm" else int(v))
               for k, v in stats.items()}
        require(lines[idx+1].startswith("IDS ") and lines[idx+2].startswith("DECODE_STEPS_MS "), "steps")
        ids = list(map(int, lines[idx+1].split()[1:]))
        times = list(map(float, lines[idx+2].split()[1:]))
        require(row["prompt"] == len(TOKENS) and row["prefill_outputs"] == 1 and row["eos"] == 0
                and row["emitted"] == cap and ids == EXPECTED[:cap]
                and len(times) == row["decode_calls"] == cap-1, "generated IDs or stop")
        require(all(0 < t < math.inf for t in times) and abs(sum(times)-row["decode_ms"]) < 0.0001
                and 0 < row["prefill_ms"] <= row["first_logits_ms"] <= row["first_emit_ms"]
                <= row["total_ms"] - row["decode_ms"] + 0.0001 < math.inf, "timing boundaries")
        row.update(ids=ids, steps_ms=times)
        if not capture:
            row.update(content_per_s=cap*1000/row["total_ms"],
                       decode_calls_per_s=len(times)*1000/row["decode_ms"])
        runs.append(row)
    require([r["arm"] for r in runs] == ["first", "hot"], "first and hot requests")
    return dict(setup=fields, prompt_ids=TOKENS, runs=runs)


def run(arm):
    require(arm in ("A", "B", "AT", "BT"), "use A or B for diagnostics, AT or BT for timing")
    diag = len(arm) == 1
    pair = arm.startswith("B")
    cap = 4 if diag else 16
    env = dict(PATH="/usr/bin:/bin", LC_ALL="C", HOME=str(Path.cwd()), LD_LIBRARY_PATH=str(BIN))
    if pair:
        env["QW_IQ_PAIR"] = "iq12"
        if diag:
            env.update(QW_IQ_PAIR_AUDIT="1", QW_IQ_HIST="1")
    require(hashlib.sha256(EXE.read_bytes()).hexdigest() ==
            "26398ec53e28048c0aa8924b9d5398a69287faffd27f279066a30228f600391c", "runner")
    cmd = [str(EXE), str(FIRST), PROMPT, str(cap), "1", "1", "row" if diag else "-"]
    base = Path("qwen")
    base.mkdir()
    with (base/"args.json").open("x") as f:
        json.dump(dict(cmd=cmd, env=env, arm=arm), f)
    with (base/"stdout").open("xb") as out, (base/"stderr").open("xb") as err:
        result = subprocess.run(cmd, env=env, cwd=base, stdout=out, stderr=err, timeout=240)
    require(result.returncode == 0, f"runner failed {result.returncode}")
    err = (base/"stderr").read_text(errors="replace")
    summary = parse((base/"stdout").read_text(), err, cap, diag)
    require("QSYS_" not in err and "QSYS " not in err, "unexpected accelerator route")
    hits = re.findall(r"^QW_IQ_PAIR_HIT (\S+) rows=(\d+)$", err, re.M)
    require(bool(hits) == (pair and diag), "native pair diagnostic")
    if hits:
        require(all(any(kind in name for name, rows in hits if int(rows) >= 2)
                    for kind in ("gate", "up", "down")), "missing IQ stage")
    digests = []
    if diag:
        for i, gold in enumerate(GOLD):
            data = (base/f"row.hot0.{i}.f32").read_bytes()
            require(len(data) == 4*248320 and hashlib.sha256(data).hexdigest() == gold,
                    f"full logits position {i}")
            digests.append(gold)
    summary.update(arm=arm, capture=diag, cpu_iq12=pair, cpu_pair_audit_hits=len(hits),
                   hot_sha256=digests, mode="CPU only")
    with (base/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    run(*sys.argv[1:])
