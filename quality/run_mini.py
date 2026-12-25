#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Explicitly bounded Mini CPU runs, separate from the read-only quality CLI."""
import argparse
from pathlib import Path
import signal
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from k2rt_quality.capture import batch, schedule
from k2rt_quality.integrity import canon


def absolute(value):
    return Path(value).absolute()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    plan = sub.add_parser("plan")
    run = sub.add_parser("run")
    for command in (plan,run):
        command.add_argument("--first",required=True,type=int,nargs="+")
    for key in ("history","q4","f16","corpus","kit","capture","reducer","output"):
        run.add_argument("--"+key,type=absolute,required=True)
    run.add_argument("--sdk",type=absolute,nargs="+",required=True)
    run.add_argument("--timeout",type=int,default=900)
    args = parser.parse_args()
    if args.action=="plan":
        return schedule(args.first)

    def interrupted(signum, frame):
        raise InterruptedError("controller termination")
    handler = signal.signal(signal.SIGTERM,interrupted)
    try:
        return batch(args)
    finally:
        signal.signal(signal.SIGTERM,handler)


if __name__=="__main__":
    try:
        print(canon(main()))
    except (ValueError, OSError, KeyError, TypeError, OverflowError, subprocess.SubprocessError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(2)
