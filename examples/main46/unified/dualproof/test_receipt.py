# SPDX-License-Identifier: Apache-2.0
"""Test normalized public timings with a mock and reject injected metadata."""

from copy import deepcopy
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from account import analyze
from convert import FIXTURE_STUB, SCHEMA, sanitized_report, verify


def main(log, output):
    head=sanitized_report(analyze(log.read_text(encoding="utf-8"),FIXTURE_STUB))
    receipt={"schema":SCHEMA,"kind":"synthetic","accounting":{
        "delta":[[48]+[0]*7,[48]+[0]*7],"launches":96,"waits":48},"head":head}
    assert len(verify(receipt)["matched"])==8
    bad=deepcopy(receipt)
    bad["head"]["rows"][0]["token"]=123
    altered=deepcopy(receipt)
    altered["head"]["matched"][0]["serial_ns"]+=1
    dropped=deepcopy(receipt)
    del dropped["head"]["rows"][8]
    broken=deepcopy(receipt)
    broken["accounting"]["delta"][0][0]-=1
    for invalid in (bad,altered,dropped,broken):
        try:
            verify(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid redaction or incomplete ABBA accepted")
    with output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(receipt,f,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
