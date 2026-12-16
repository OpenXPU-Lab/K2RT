# SPDX-License-Identifier: Apache-2.0
"""Reconcile fixed positions and report only complete matched ABBA quartets."""

from pathlib import Path
import hashlib
import json
import re
from statistics import median

PREFILL=re.compile(r"^K44 dualproof prefill request=(\d+)$")
DECODE=re.compile(r"^K44 dualproof seq=(\d+) request=(\d+) decode=(\d+) arm=([AB]) "
                  r"pd0=(\d+),(\d+),(\d+),(\d+) pd1=(\d+),(\d+),(\d+),(\d+) total_ns=(\d+)$")
HEAD=re.compile(r"^K44 head ns=(\d+) launch_ns=\d+ wait_ns=\d+ upload_ns=\d+ download_ns=\d+$")


def require(value,reason):
    if not value:
        raise ValueError(reason)


def raw(run,fixture):
    root=Path(run)
    results=json.loads((root/"measurements.json").read_bytes())
    keys={f"cold-{i}" for i in range(1,5)}
    require(results.get("diagnostic")=="dualproof" and results.get("arm")=="hybrid" and
            results["cases"].keys()==keys,"wrong diagnostic receipt")
    digest={}
    for name in sorted(keys):
        case=root/"cases"/name
        req,reply=(case/n for n in ("request.json","response.raw.json"))
        request,response=map(lambda p:json.loads(p.read_bytes()),(req,reply))
        require(request==dict(prompt=fixture["prompt"],n_predict=7,cache_prompt=False,stream=False,
                              return_tokens=True,temperature=0,seed=42),"changed raw request")
        require(response["tokens_evaluated"]==128 and response["timings"]["prompt_n"]==128 and
                response["tokens_predicted"]==7 and response["tokens"]==fixture["continuation"] and
                results["cases"][name]["sampled_ids"]==fixture["continuation"],"historical raw IDs changed")
        for f in (req,reply):
            digest[f.relative_to(root).as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
    return digest


def analyze(log,fixture):
    require(len(fixture["prompt"])==128 and len(fixture["continuation"])==7,"fixture sizes")
    ordered_log=[]
    requests=[]
    pending=None
    warmup=0
    for line in log.splitlines():
        if line.startswith("K44 dualproof "):
            require(pending is None,"two markers for one head")
            p=PREFILL.fullmatch(line)
            if p:
                n=int(p[1])
                require(n==len(requests)+1 and len(ordered_log)==(n-1)*6,"prefill sequence")
                requests.append(n)
                pending={}
                continue
            row=DECODE.fullmatch(line)
            require(row is not None,"malformed diagnostic stamp")
            seq,req,idx=map(int,row.groups()[:3])
            arm=row[4]
            v=list(map(int,row.groups()[4:]))
            a,b,total=v[:4],v[4:8],v[-1]
            require(seq==len(ordered_log) and req==len(requests) and idx==seq%6+1 and
                    req==seq//6+1 and arm=="ABBA"[seq%4],"head ordinal, request or arm")
            require(a==sorted(a) and b==sorted(b) and max(a[-1],b[-1])<=total,"nonmonotone PD stamps")
            if arm=="A":
                require(a[-1]<=b[0],"serial schedule")
            else:
                require(a[1]<=b[0]<=b[1]<=a[2]<=a[3]<=b[2],"overlap schedule")
            pending=dict(seq=seq,request=req,decode=idx,arm=arm,token=fixture["continuation"][idx-1],
                         pd0=a,pd1=b,total_ns=total,submit_to_last_wait_ns=b[-1]-a[0])
            ordered_log.append(pending)
        elif line.startswith("K44 head ns="):
            match=HEAD.fullmatch(line)
            require(match is not None,"malformed original K44 head")
            if pending is None:
                require(not requests,"unmarked head during fixed replay")
                warmup+=1
            else:
                if pending:
                    pending["native_head_ns"]=int(match[1])
                    require(pending["total_ns"]<=pending["native_head_ns"],"probe interval outside original head")
                pending=None
    require(pending is None and requests==[1,2,3,4] and len(ordered_log)==24,
            "incomplete fixed-ID head sequence")
    matched=[]
    for prior,repeat in ((1,2),(3,4)):
        a,b=([row for row in ordered_log if row["request"]==n][:4] for n in (prior,repeat))
        require("".join(v["arm"] for v in a)=="ABBA" and "".join(v["arm"] for v in b)=="BAAB",
                "incomplete full quartet")
        for first,second in zip(a,b,strict=True):
            require(first["token"]==second["token"] and first["decode"]==second["decode"],"unmatched decode position")
            x,y=(first,second) if first["arm"]=="A" else (second,first)
            matched.append(dict(request_pair=[prior,repeat],decode=x["decode"],token=x["token"],
                                serial_ns=x["total_ns"],dual_submit_ns=y["total_ns"],
                                serial_submit_to_last_wait_ns=x["submit_to_last_wait_ns"],
                                dual_submit_to_last_wait_ns=y["submit_to_last_wait_ns"],
                                saved_ns=x["total_ns"]-y["total_ns"]))
    return dict(rows=ordered_log,matched=matched,unscored=8,warmup_heads=warmup,
                medians_ns={k:median(row[k] for row in matched) for k in (
                    "serial_ns","dual_submit_ns","serial_submit_to_last_wait_ns",
                    "dual_submit_to_last_wait_ns","saved_ns")})


def score(root):
    root=Path(root)
    fixture=json.loads((root/"fixture.json").read_bytes())
    run=root/"run"
    log=(run/"service/llama-server.log").read_text(encoding="utf-8",errors="replace")
    return dict(analyze(log,fixture),raw_sha256=raw(run,fixture))
