"""Panel512 accounting for a cold 512 prefill at ubatch 32, or one callback."""

import re

LAYERS=tuple(range(3,40,4))
COUNT=re.compile(r"^K46 qsa_direct_multi layer=(\d+) rows=(\d+) physical_keys=(\d+) visible_peak=(\d+) panels=(\d+) launches=(\d+) waits=(\d+)$")
TILE=re.compile(r"^K46 qsa_tile layer=(\d+) rows=(\d+) panels=(\d+) retained=(\d+)$")
TX,RX,SAVED=427776,163840,131840


def events(log, stream):
    pending=None
    result=[]
    for line in log.splitlines():
        if line.startswith("K46 qsa_tile "):
            match=TILE.fullmatch(line)
            if not stream or not match or pending is not None:
                raise ValueError("invalid tile record")
            pending=tuple(map(int,match.groups()))
        elif line.startswith("K46 qsa_direct_multi "):
            match=COUNT.fullmatch(line)
            if not match:
                raise ValueError("invalid direct QSA record")
            layer,rows,extent,peak,panels,launches,waits=map(int,match.groups())
            groups=(rows+7)//8
            chunks=(peak+31)//32
            if not (layer in LAYERS and 1<=rows<=32 and 1<=extent<=262144 and 1<=peak<=512 and
                    max(groups,chunks)<=panels<=groups*chunks and launches==waits==3*panels):
                raise ValueError("invalid direct QSA bounds")
            retained=panels-groups if stream else 0
            if (stream and pending!=(layer,rows,panels,retained)) or (not stream and pending is not None):
                raise ValueError("unbound tile record")
            pending=None
            result.append(dict(layer=layer,rows=rows,physical_keys=extent,visible_peak=peak,panels=panels,
                               launches=launches,waits=waits,h2d=TX*panels-SAVED*retained,d2h=RX*panels,
                               retained=retained))
    if pending is not None or not result:
        raise ValueError("incomplete panel records")
    return result


def dense_ladder(rows):
    """Qualify an explicitly dense, monotone, no-reuse 512-token request only."""
    expected=[(layer,peak,4*(peak//32)) for peak in range(32,513,32) for layer in LAYERS]
    found=[(r["layer"],r["visible_peak"],r["panels"]) for r in rows if r["rows"]==32]
    if found!=expected:
        raise ValueError("not the expected dense cold prefill ladder")


def totals(rows):
    return {key:sum(r[key] for r in rows) for key in ("panels","launches","waits","h2d","d2h","retained")}


def reconcile(base, log, delta, layers, stream, require_dense=False):
    """Subtract independently audited QSA traffic before the existing joint audit."""
    rows=events(log,stream)
    if require_dense:
        dense_ladder(rows)
    cost=totals(rows)
    if len(delta)!=2 or any(len(d)!=8 or min(d)<0 for d in delta) or sum(delta[0])<cost["launches"]:
        raise ValueError("QSA physical queue delta")

    def edit(pattern,keys,source):
        def replace(m):
            out=[]
            for key,value in zip(keys,m.groups()[1:],strict=True):
                token="launches" if key=="attempts" else key
                amount=int(value)-cost[token]
                if amount<0:
                    raise ValueError("QSA owner counter underflow")
                out.append(f"{key}={amount}")
            return m[1]+" "+" ".join(out)
        text,n=re.subn(pattern,replace,source,flags=re.MULTILINE)
        if n!=1:
            raise ValueError("missing or duplicate QSA owner counters")
        return text

    reduced=edit(r"^(K41 closed=1 rc=0 pd0=\d+ pd1=\d+) launches=(\d+) waits=(\d+)$",
                 ("launches","waits"),log)
    reduced=edit(r"^(K41 before_close report_rc=0) attempts=(\d+) h2d=(\d+) d2h=(\d+)(?= pending=0 ambiguous=0 pinned=3 failed=0 status=0 sdk=0$)",
                 ("attempts","h2d","d2h"),reduced)
    audited=base(reduced,[[sum(delta[0])-cost["launches"]]+[0]*7,list(delta[1])],layers)
    return dict(audited,queues=delta,submissions=audited["submissions"]+cost["launches"],
                waits=audited["waits"]+cost["waits"],hot_h2d=audited["hot_h2d"]+cost["h2d"],
                hot_d2h=audited["hot_d2h"]+cost["d2h"],qsa_panel512={"events":rows,"totals":cost})


def request_proof(plan, measurement):
    cases=plan["cases"]
    name="ctx512-cold"
    if plan.get("suite")!="ladder" or set(cases)!={name} or set(measurement["cases"])!={name}:
        raise ValueError("expected one cold512 request")
    goal=cases[name]["goal"]
    row=measurement["cases"][name]
    quality=row.get("acceptance")
    if (len(cases[name]["rendered_ids"])!=512 or goal.get("role")!="cold" or
            goal.get("prompt_target")!=512 or goal.get("prefix_reuse_enabled") is not False or
            row.get("prompt_tokens")!=512 or row.get("computed_prompt_tokens")!=512 or
            row.get("reused_prompt_tokens")!=0 or quality not in ("passed","boundary_answer_mismatch") or
            not 2<=row.get("sampled_tokens",0)<=8 or measurement.get("accepted") is not (quality=="passed")):
        raise ValueError("invalid cold512 request evidence")
    return dict(prompt_tokens=512,computed_prompt_tokens=512,reused_prompt_tokens=0,
                sampled_tokens=row["sampled_tokens"],device_request_valid=True,
                strict_acceptance=quality,strict_accepted=measurement["accepted"])


def account(base,log,delta,layers,mode,pds,stream):
    from account40 import FIXED_PDS,joint as hc_account
    if pds!=FIXED_PDS or mode!="candidate" or type(stream) is not bool:
        raise ValueError("unexpected panel512 owner variant")
    bindings=re.findall(r"^K46 QSA unified bindings pd0_base=(\d+) pd0_final=(\d+) pd1=(\d+) cap=(\d+)$",log,re.M)
    arena=re.findall(r"^K46 QSA unified arena pd=([01]) bytes=(\d+)$",log,re.M)
    ready=re.findall(r"^K41 ready allocations=\d+ bindings=(\d+) ",log,re.M)
    if bindings!=[("40","42","40","56")] or arena!=[("0","427776")] or ready!=["82"]:
        raise ValueError("panel512 owner binding and arena identity")

    def hc(reduced,remaining,layer_ids):
        return hc_account(base,reduced,remaining,layer_ids,mode,pds,is_joint=True)

    out=reconcile(hc,log,delta,layers,stream)
    rows=out["qsa_panel512"]["events"]
    groups=[]
    if len(rows)%len(LAYERS):
        raise ValueError("incomplete panel512 graph group")
    for start in range(0,len(rows),len(LAYERS)):
        group=rows[start:start+len(LAYERS)]
        if tuple(r["layer"] for r in group)!=LAYERS or len({r["rows"] for r in group})!=1:
            raise ValueError("panel512 graph layer order")
        groups.append(group)
    if groups[0][0]["rows"]!=2 or any(r["visible_peak"]!=2 for r in groups[0]):
        raise ValueError("missing independent warmup")
    prefill=groups[1:]
    shapes=[group[0]["rows"] for group in prefill]
    if sum(shapes)!=512 or max(r["visible_peak"] for group in prefill for r in group)<=128:
        raise ValueError("expected a full direct cold512 prefill exercising more than 128 keys")
    out["qsa_panel512"]["prefill_rows"]=shapes
    out["qsa_panel512"]["observed_peaks"]=[max(r["visible_peak"] for r in group) for group in prefill]
    return out


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log",type=Path)
    parser.add_argument("--stream",action="store_true")
    parser.add_argument("--dense-ladder",action="store_true")
    args=parser.parse_args()
    received=events(args.log.read_text(encoding="utf-8"),args.stream)
    if args.dense_ladder:
        dense_ladder(received)
    print(json.dumps({"events":received, "totals":totals(received)}, sort_keys=True))
