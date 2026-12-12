"""Fixed legacy QSYS baseline, a single PD0 process. Requires the exclusive window."""
import os
from collections import defaultdict
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from cpu import BIN, EXE, FIRST, GOLD, PROMPT, ROOT, parse, require

DSO = EXE.parent/"libqwen_k200_common.so"
CORE = ROOT.parent/"build-core-v1/libk200_runtime.so.1"
SECOND = FIRST.with_name(FIRST.name.replace("00001-of", "00002-of"))
SDK = Path(os.environ["K2RT_SDK_ROOT"])


def trace(err):
    device, cpu = defaultdict(list), defaultdict(list)
    for line in err.splitlines():
        if line.startswith(("QSYS_CPU ", "QSYS_PD ")):
            kind, name, _ = line.split(" ", 2)
            x = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
            if kind == "QSYS_PD":
                require(x["pd"] == 0 and x["blocks"] == 8, "unexpected PD or blocks")
                require(0 < x["begin_ns"] <= x["fc_begin_ns"] < x["fc_end_ns"] <= x["end_ns"], "batch time")
                device[name].append(x)
            else:
                cpu[name, x["thread"]].append(x)
    qkv = [f"blk.{i}.attn_qkv_gate.weight" for i in range(40) if i % 4 != 3]
    targets = {"output.weight": (248320, 8), **{name: (12288, 6) for name in qkv}}
    require(device.keys() == targets.keys() and set(cpu) == {(n,t) for n in targets for t in range(4)}, "routes")
    result = {}
    for name, (rows, count) in targets.items():
        parts = [cpu[name,t] for t in range(4)]
        require(all(len(p) == count for p in [*parts, device[name]]), "route count")
        records = []
        for i, d in enumerate(device[name]):
            host = [p[i] for p in parts]
            spans = sorted((z["first"],z["last"]) for z in host)
            require(spans[0][0] == 0 and spans[-1][1] == d["first"] == rows//2 and d["last"] == rows and
                    all(a[1] == b[0] for a,b in zip(spans,spans[1:])) and
                    all(z["first"] < z["last"] and z["begin_us"] <= z["end_us"] for z in host), "row partition")
            overlap = max(max(0, min(d["fc_end_ns"],z["end_us"]*1000) -
                               max(d["fc_begin_ns"],z["begin_us"]*1000)) for z in host)
            records.append(dict(batch_ns=d["end_ns"]-d["begin_ns"], fc_ns=d["fc_end_ns"]-d["fc_begin_ns"],
                                longest_worker_overlap_ns=overlap))
        result[name] = dict(cpu_rows=rows//2, pd0_rows=rows//2, calls=count, records=records)
    return result


def run(arm):
    require(arm in ("C", "CT"), "C for diagnostics or CT for timing")
    diag = arm == "C"
    cap = 4 if diag else 16
    for path, pin in ((EXE,"26398ec53e28048c0aa8924b9d5398a69287faffd27f279066a30228f600391c"),
                      (DSO,"0f45a76c0c47939b9c0d7dc167667c9d872b8377270581b33cb60da9e8300797"),
                      (CORE,"5f3ed59cb186967c8fa2046943bcb88c1c164c79fd82a45ce5edcbeb95093ea4")):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == pin, "binary identity " + str(path))
    env = dict(PATH="/usr/bin:/bin", HOME=str(Path.cwd()), LC_ALL="C",
               LD_LIBRARY_PATH=":".join(map(str, (BIN,CORE.parent,SDK/"xre/so",SDK/"xdnn/so"))),
               QW_IQ_PAIR="iq12", QW_SYS_CPU_HEAD_PCT="50", QW_SYS_CPU_QKV_PCT="50",
               QW_SYS_MODEL0=str(FIRST), QW_SYS_MODEL1=str(SECOND), QW_SYS_FAMILIES="3",
               QW_SYS_PD_MASK="1", QW_SYS_DSO=str(DSO))
    if diag:
        env.update(QW_SYS_TRACE="1", QW_IQ_PAIR_AUDIT="1", QW_IQ_HIST="1")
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
    require([l for l in err.splitlines() if l.startswith("QSYS_CORE ")] ==
            [f"QSYS_CORE path={CORE} abi=00010000 flags=00000007 mask=1"], "physical PD0 admission")
    require(("QW_IQ_PAIR_HIT " in err) == diag and ("QSYS_PD " in err) == diag, "trace mode")
    digests = []
    if diag:
        for i, gold in enumerate(GOLD):
            data = (base/f"row.hot0.{i}.f32").read_bytes()
            require(len(data) == 4*248320 and hashlib.sha256(data).hexdigest() == gold,
                    f"full logits position {i}")
            digests.append(gold)
        summary["projections"] = trace(err)
    summary.update(arm=arm, capture=diag, cpu_iq12=True, hot_sha256=digests, mode="legacy QSYS PD0")
    with (base/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    run(*sys.argv[1:])
