# SPDX-License-Identifier: Apache-2.0
"""Four line 2 positions.capture outputs held privately in the same controller."""
from pathlib import Path
import struct
import sys

from .position import FOCUS,MINI,digest,distribution,edge,require,row,sha,subset


def check(chunk,i,raw,runs,*,source,contract,input_sha):
    require(type(chunk) is type(i) is int and i in FOCUS[chunk],"diagnostic point")
    for pin in (source,contract,input_sha):
        digest(pin)
    require(len(raw)==2048 and sha(raw)==input_sha,"chunk slice")
    ids=struct.unpack("<512i",raw)
    v=MINI["vocab"]
    require(all(0<=x<v for x in ids),"vocabulary")
    target=ids[i+1]
    profiles=dict(decode=(i,"LAST"),last=(i+1,"LAST"),end_all=(i+1,"ALL"),wide=(506,"ALL"))
    require(set(runs)==set(profiles),"missing control")
    rows={}
    seen=set()
    meter=set()
    for name,(p,mode) in profiles.items():
        report,selected=runs[name]
        route=report["route"]
        subset(route,dict(prefix=p,selection=mode,dirty=0,capacity=512,vocab=v,
            source=source,contract=contract,input=sha(raw[:4*(p+6)])))
        meter.add(report["stats"]["samples"] is not None)
        for k in ("identity","receipt","plan"):
            pin=route[k]
            digest(pin)
            require((k,pin) not in seen,"duplicate capture")
            seen.add((k,pin))
        start=p-1 if mode=="LAST" else 0
        index=report["index"]
        require(len(index)==p+6-start,"primary length")
        for j in range(i,i+6):
            q=index[j-start]
            subset(q,dict(position=j,source=j,returned=j-start,visible_rows=j+1,
                visible=sha(raw[:4*(j+1)]),target_index=j+1 if j+1<p+6 else None))
        q=index[i-start]
        at=i if name=="decode" else i//64*64
        subset(q,dict(stage="teacher" if name=="decode" else "prefill",pick=mode,
             start=at,local=i-at,m=1 if name=="decode" else min(p-at,64),padded_keys=512))
        h,z=selected[i]
        require(len(h)==8192 and len(z)==4*v and sha(h)==q["hidden"] and sha(z)==q["scores"],
                "selected vector")
        row(h)
        _,nll,_=distribution(row(z),target)
        require(type(q["target_nll"]) is float and q["target_nll"]==nll,"target NLL")
        rows[name]=h,z
    require(len(meter)==1,"mixed instrumentation")
    pairs={}
    for left,right in (("decode","last"),("last","end_all"),("end_all","wide"),
                       ("last","wide"),("decode","wide")):
        h,z=rows[left]
        a,b=rows[right]
        metrics,_=edge(z,b,target)
        pairs[left+"_to_"+right]=dict(metrics,hidden_equal=h==a)
    return dict(chunk=chunk,position=i,global_target=chunk*512+i+1,pairs=pairs,
        selection_exact=rows["last"]==rows["end_all"],metered=meter.pop(),
        implementation_isolated=False,price=None,deploy=False)


def standard_schedule(model,receipt):
    """Validate ordered application calls only. Backend execution is checked separately."""
    from .contracts import MODELS
    from .integrity import canon

    tag = next((k for k in MODELS if model == MODELS[k][1]), None)
    require(tag is not None, "unregistered Q4 model")
    _,_,_,_,vocab,_,layers,_ = MODELS[tag]
    request = receipt["request"]
    route,cap,batch,width,prefix,mode,layers_seen,d,v,model_stamp,ids_stamp = request
    require(all(type(i) is int for i in (cap,batch,width,prefix,layers_seen,d,v)) and
            route in ("cpu","plain","project","capture","duo") and
            (layers_seen,d,v) == (layers,4096 if tag=="l" else 2048,vocab), "GGML geometry")
    for stamp in (model_stamp,ids_stamp):
        require(type(stamp) is list and len(stamp)==7 and all(type(i) is int and i>=0 for i in stamp)
                and stamp[2]>0, "source stamp")
    tokens, rem = divmod(ids_stamp[2],4)
    require(not rem and cap in (256,512,768,1024) and 64<=batch<=cap and
            1<=width<=batch and 1<=prefix<=tokens<=cap and
            (mode in ("all","last") or (mode=="score" and prefix==512)), "invocation")
    first = {"all":0,"last":prefix-1,"score":256}[mode]
    rows = tokens-first
    calls = []
    at = emitted = 0
    while at < tokens:
        n = min(width,prefix-at) if at<prefix else 1
        skip = min(n,max(0,first-at))
        emitted += n-skip
        calls.append([at,n,skip,emitted])
        at += n
    require(canon(receipt)==canon(dict(request=request,calls=calls,closed=True,rows=rows)),
            "call schedule or closure")
    return tag,prefix,mode,vocab,range(first,tokens)


def standard_rows(data):
    """Read the standard CPU controller's row inventory, not a Stack or device proof."""
    from .integrity import canon

    require(set(data) == {"input","model","receipt","summary","hashes","sha256"}, "controller fields")
    for key in ("input","model","sha256"):
        digest(data[key])
    tag,prefix,mode,vocab,positions = standard_schedule(data["model"],data["receipt"])
    require(tag in ("m","t") and mode in ("all","last") and data["receipt"]["request"][0]=="cpu",
            "Mini or Tiny CPU control required")
    rows = len(positions)
    require(canon(data["summary"])==canon(dict(bytes=4*vocab*rows,rows=rows,
            head="ggml-scheduled-q6_k",provider_verified=False,price=None)), "CPU summary")
    hashes = data["hashes"]
    require(type(hashes) is list and len(hashes)==rows, "row inventory")
    for value in hashes:
        digest(value)
    return tag, prefix, mode, vocab, dict(zip(positions,hashes,strict=True))


def verify_inventory(record, data):
    """Call before discarding the standard CPU table. No copy of the immutable bytes."""
    _, _, _, vocab, hashes = standard_rows(record)
    stride = 4*vocab
    require(type(data) is bytes and len(data)==stride*len(hashes), "actual CPU table extent")
    require(sha(data)==record["sha256"], "actual CPU table digest")
    view = memoryview(data)
    for offset,(position,key) in enumerate(hashes.items()):
        require(sha(view[offset*stride:(offset+1)*stride])==key, f"stale hash at position {position}")
    return len(hashes)


def standard(left, right, files=None, *, text_ids_sha=None, decimal=False):
    """Align by input position. A digest-only comparison has no numerical metrics."""
    from .integrity import blob
    from .kernel import oracle

    tag, p, a, v, x = standard_rows(left)
    _, q, b, _, y = standard_rows(right)
    one, two = left["receipt"]["request"], right["receipt"]["request"]
    same_input_file = one[-1]==two[-1]
    require(left["model"]==right["model"] and left["input"]==right["input"] and
            one[:4]==two[:4] and one[6:-1]==two[6:-1] and one[-1][2]==two[-1][2],
            "different source, input or call geometry")
    require(same_input_file or files is not None, "recreated input requires actual ID bytes")
    if p==q:
        kind = "same_request" if a==b else "output_mask"
    else:
        require(abs(p-q)==1 and a==b, "mixed partition and mask")
        kind = "teacher_boundary"
    pos = max(p,q)-1
    common = sorted(x.keys() & y.keys())
    changed = [i for i in common if x[i]!=y[i]]
    if x.keys()==y.keys():
        require((left["sha256"]==right["sha256"]) == (not changed), "table and row hashes disagree")
    metrics = None
    require((text_ids_sha is None and not decimal) or files is not None, "missing row files")
    if files is not None:
        size = one[-1][2]
        if text_ids_sha is None:
            raw = blob(files[0], left["input"], size)
        else:
            n = files[0].stat().st_size
            require(0<n<=1<<20, "text token file size")
            prefix = blob(files[0], text_ids_sha, n).split()[:size//4]
            require(len(prefix)==size//4 and all(i.isdigit() and 0<=int(i)<v for i in prefix),
                    "text token range")
            raw = struct.pack("<%di"%len(prefix), *map(int,prefix))
            require(sha(raw)==left["input"], "text tokens do not match input")
        ids = struct.unpack("<%di"%(len(raw)//4),raw)
        require(all(0<=i<v for i in ids) and pos+1<len(ids), "missing or invalid next-token label")
        lhs, rhs = blob(files[1],x[pos],4*v), blob(files[2],y[pos],4*v)
        metrics = oracle(lhs,rhs,ids[pos+1])
        if decimal:
            from .metrics import decimal_check
            metrics["decimal"] = decimal_check(lhs,rhs,ids[pos+1],metrics)
    return dict(tag=tag, comparison=kind, prefixes=[p,q], masks=[a,b], position=pos,
                same_input_stamp=same_input_file, input_bytes_rechecked=files is not None,
                selected_rows_rechecked=files is not None,
                shared_rows=len(common), first_difference=changed[0] if changed else None,
                different_rows=len(changed), selected_equal=x[pos]==y[pos],
                teacher_rows=common[-1]-pos, teacher_differences=sum(i>pos for i in changed),
                metrics=metrics, implementation_isolated=False, physical_kv_verified=False,
                raw_tables_rechecked=False, price=None, deploy=False)
