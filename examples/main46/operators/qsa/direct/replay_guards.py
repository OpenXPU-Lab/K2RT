#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the direct-path score and probability checks against a qualified archive."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
import zlib


def body(root,event,name,words):
    rows=[json.loads(line) for line in (root/event/"reads.jsonl").read_bytes().splitlines()]
    receipt,=[row for row in rows if row["phase"]=="post" and row["name"]==name]
    digest=receipt["body"]
    raw=zlib.decompress((root/"readback"/f"{digest}.z").read_bytes())
    assert len(raw)==4*words and sha256(raw).hexdigest()==digest
    return struct.unpack(f"<{words}f",raw)


def check(prob,mask):
    max_error=0
    for h in range(16):
        for r in range(8):
            row=prob[(h*8+r)*32:(h*8+r+1)*32]
            allowed=mask[r*32:(r+1)*32]
            if not all(math.isfinite(p) and p>=0 and (m==0 or p==0) for p,m in zip(row,allowed,strict=True)):
                raise ValueError("probability or mask")
            error=abs(sum(row)-1)
            if error>2e-5:
                raise ValueError("probability mass")
            max_error=max(max_error,error)
    return max_error


def main(root):
    errors=[]
    for event in ("event-000","event-001"):
        prob=body(root,event,"prob",4096)
        mask=body(root,event,"mask",256)
        assert all(math.isfinite(x) for x in body(root,event,"scores",4096)+body(root,event,"y",32768))
        errors.append(check(prob,mask))
        masked=next(i for i,x in enumerate(mask[:32]) if not math.isfinite(x))
        for bad in (prob[:masked]+(0.1,)+prob[masked+1:],(0.0,)*len(prob)):
            try:
                check(bad,mask)
            except ValueError:
                continue
            raise AssertionError("corrupt probability accepted")
    print(json.dumps(dict(passed=True,max_row_mass_error=max(errors),events=len(errors),negative=4)))


if __name__=="__main__":
    main(Path(sys.argv[1]))
