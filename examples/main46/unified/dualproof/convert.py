# SPDX-License-Identifier: Apache-2.0
"""Export a path-free, token-free timing receipt and independently replay it."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from account import analyze, require, score

SCHEMA="k2rt.q6.dualproof.v1"
FIXTURE="6417e5439b4fd966803ce48947e7078a94e003f1777e004b32c6827d625b7956"
FIXTURE_STUB={"prompt":[0]*128,"continuation":list(range(7))}
ROW_KEYS=("seq","request","decode","arm","pd0","pd1","total_ns","submit_to_last_wait_ns","native_head_ns")


def sanitized_report(report):
    out={}
    for key,value in report.items():
        if key in ("matched","rows"):
            out[key]=[{k:v for k,v in item.items() if k!="token"} for item in value]
        elif key in ("medians_ns","unscored","warmup_heads"):
            out[key]=value
    return out


def physical_delta(root, log):
    def read(name):
        return json.loads((root/name).read_bytes())
    start,exit=read("start.json"),read("exit.json")
    counts=[]
    for pd in range(2):
        args=[snap["devices"][str(pd)]["issued_by_queue"] for snap in (start,exit)]
        require(all(len(row)==8 and all(type(v) is int and v>=0 for v in row) for row in args),
                "malformed physical queues")
        for snapshot, stamp in ((start,"start"),(exit,"exit")):
            tqinfo=root/stamp/f"pd{pd}.tqinfo"
            require(sha256(tqinfo.read_bytes()).hexdigest()==snapshot["devices"][str(pd)]["tqinfo_sha256"],
                    "original physical queue source drift")
        counts.append([b-a for a,b in zip(*args,strict=True)])
    require(min(value for pd in counts for value in pd)>=0 and counts==read("delta.json"),"physical queue mismatch")
    end=re.findall(r"^K41 closed=1 rc=0 pd0=\d+ pd1=\d+ launches=(\d+) waits=(\d+)$",log,re.M)
    require(len(end)==1,"missing original full owner close")
    launches,waits=map(int,end[0])
    require(launches==sum(map(sum,counts)) and waits>=48 and min(map(sum,counts))>=48,
            "original close versus physical queues")
    return {"delta":counts,"launches":launches,"waits":waits}


def export(root):
    fixture=(root/"fixture.json").read_bytes()
    require(sha256(fixture).hexdigest()==FIXTURE,"unreviewed fixed replay")
    require((root/"ok.json").is_file() and not (root/"failure.json").exists(),"terminal experiment receipt")
    retired=json.loads((root/"run/closed.json").read_bytes())["retired"]
    require(len(retired)==2 and all(x["signal_kill"] is False and x["exit_code"]==0 for x in retired),
            "process retirement")
    report=score(root)
    require(report==json.loads((root/"dualproof-verified.json").read_bytes()),"independent raw replay mismatch")
    log=(root/"run/service/llama-server.log").read_text(encoding="utf-8",errors="replace")
    sanitized={"schema":SCHEMA,"kind":"device","accounting":physical_delta(root,log),
               "head":sanitized_report(report)}
    verify(sanitized)
    return sanitized


def verify(data):
    require(data.keys()=={"schema","kind","accounting","head"} and data["schema"]==SCHEMA and
            data["kind"] in ("device","synthetic"),"public receipt keys")
    ledger=data["accounting"]
    queues=ledger["delta"]
    require(ledger.keys()=={"delta","launches","waits"} and len(queues)==2 and
            all(len(pd)==8 and all(type(v) is int and 0<=v<=2**48 for v in pd) for pd in queues) and
            ledger["launches"]==sum(map(sum,queues)) and min(map(sum,queues))>=48 and
            type(ledger["waits"]) is int and 48<=ledger["waits"]<=ledger["launches"],"public queue ledger")
    head=data["head"]
    require(type(head["warmup_heads"]) is int and 0<=head["warmup_heads"]<=64,"warmup count")
    default="K44 head ns=1 launch_ns=0 wait_ns=0 upload_ns=0 download_ns=0"
    lines=[default]*head["warmup_heads"]
    for row in head["rows"]:
        require(row.keys()==set(ROW_KEYS),"public row contains unknown keys")
        require(all(type(row[k]) is int and 0<=row[k]<=2**62 for k in ROW_KEYS if k not in ("arm","pd0","pd1")),
                "expected relative integer timing")
        require(row["arm"] in ("A","B") and all(
            len(row[p])==4 and all(type(t) is int and 0<=t<=2**62 for t in row[p]) for p in ("pd0","pd1")),
            "public PD ranges")
        if row["decode"]==1:
            lines.extend((f"K44 dualproof prefill request={row['request']}",default))
        pd0,pd1=(",".join(map(str,row[p])) for p in ("pd0","pd1"))
        lines.extend((
            f"K44 dualproof seq={row['seq']} request={row['request']} decode={row['decode']} arm={row['arm']} "
            f"pd0={pd0} pd1={pd1} total_ns={row['total_ns']}",
            default.replace("ns=1 ",f"ns={row['native_head_ns']} ",1),
        ))
    expected=sanitized_report(analyze("\n".join(lines),FIXTURE_STUB))
    require(head==expected,"public matched replay differs")
    return expected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    e=sub.add_parser("export",help="run locally on private originals")
    e.add_argument("evidence",type=Path)
    e.add_argument("new_receipt",type=Path)
    v=sub.add_parser("verify",help="use only the redacted receipt")
    v.add_argument("receipt",type=Path)
    a=p.parse_args()
    if a.mode=="export":
        data=export(a.evidence)
        with a.new_receipt.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(data,f,sort_keys=True,indent=2)
            f.write("\n")
    else:
        head=verify(json.loads(a.receipt.read_bytes()))
        print(json.dumps({"matched":len(head["matched"]),"medians_ns":head["medians_ns"]},sort_keys=True))


if __name__=="__main__":
    main()
