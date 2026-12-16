# SPDX-License-Identifier: Apache-2.0
"""Prepare only a derived public measure41.py and its prompt module."""
import argparse
import json
from pathlib import Path

from gate import verify_source
from stage import render

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measure",type=Path)
    parser.add_argument("style",choices=("control","explicit"))
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    verify_source(a.measure)
    result=render({"measure41.py":a.measure,"task.json":b'{"pins":{}}'},a.style)
    a.output.mkdir()
    for name in ("measure41.py","strict_suite.py"):
        (a.output/name).write_bytes(result[name])
    task=json.loads(result["task.json"])
    (a.output/"manifest.json").write_text(json.dumps(task,indent=2),encoding="utf8")
