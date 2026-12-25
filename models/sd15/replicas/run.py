"""Cold SD1.5 requests on logical K200 card 0 inside an admitted exclusive window."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
if not (ROOT / "process_queue.py").is_file():
    sys.path.insert(0,str(ROOT.parents[2] / "runtime/scheduler"))
from process_queue import dispatch_processes
SEEDS = (20261109, 20261110)
CLOCK = time.monotonic_ns


def request(folder, seed, domain, python):
    scratch = folder / "tmp"
    scratch.mkdir(parents=True)
    cache = folder / "cache"
    cache.mkdir()
    env = dict(os.environ, K2RT_SD_DOMAIN=str(domain), TMPDIR=str(scratch),
               XDG_CACHE_HOME=str(cache), SD15_WEIGHT16="1", SD15_DEFER_WAIT="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    cmd = [python, "-B", ROOT / "pipeline.py", folder, ROOT / "k2rt-sd-unet", "--seed", str(seed)]
    with (folder / "worker.log").open("xb") as log:
        start = CLOCK()
        env["SD15_REQUEST_START_NS"] = str(start)
        child = subprocess.Popen(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
    row = dict(seed=seed, pd=domain, pid=child.pid, start_ns=start, folder=folder.name)
    return child, row


def dispatch(out, control, python, spawn=request):
    """Each slot owns one child and all its descendants through process exit."""
    if control not in ("serial", "secondary", "auto"):
        raise ValueError("unknown placement policy")
    if any(k.startswith("SD15_") or k in ("K2RT_SD_DOMAIN", "LD_PRELOAD") for k in os.environ):
        raise ValueError("unexpected dispatch override")
    out.mkdir(mode=0o700, exist_ok=False)
    queued = list(SEEDS[1:] if control == "secondary" else SEEDS)
    available = {"auto": [0, 1], "secondary": [1], "serial": [0]}[control]
    rows = []
    batch = dict(requests=rows, logical_device=0, policy=control, ok=False, enqueue_ns=CLOCK())
    def start(seed,pd):
        child,row=spawn(out / str(seed),seed,pd,python)
        rows.append(row)
        return child,row

    def drained(child,row,status):
        row.update(end_ns=CLOCK(),rc=status)

    def completed(child,row,status):
        drained(child,row,status)
        if status:
            return
        pipeline=json.loads((out / row["folder"] / "pipeline.json").read_bytes())
        if pipeline["pid"] != child.pid or not row["start_ns"] <= pipeline["png_ns"] <= row["end_ns"]:
            raise ValueError("child receipt mismatch")
        row["png_ns"]=pipeline["png_ns"]

    try:
        dispatch_processes(queued,available,start,completed,drained)
        batch["ok"] = True
    finally:
        batch["end_ns"] = CLOCK()
        with (out / "batch.json").open("x") as f:
            json.dump(batch, f, indent=2)
        print(json.dumps(batch), flush=True)
    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", type=int, choices=[0], default=0)
    parser.add_argument("--control", choices=("serial", "secondary"), default="auto",
                        help="diagnostic control only, omit for automatic dispatch")
    opts = parser.parse_args()
    dispatch(opts.out.resolve(), opts.control, Path.home() / "ComfyUI/venv/bin/python")
