# SPDX-License-Identifier: Apache-2.0
"""Check eight compact, closed CPU/Stack pairs. Never open score or hidden streams."""
import math
from pathlib import Path

from . import compact, wide
from .contracts import MODELS
from .integrity import blob, canon, digest, document, require, sha, subset
from .precision import close, exact_fields, integer, number

INDEX = "deeb2fdd828071cfed37331573add4b7d63a863cc043563b277ee81bf968e8d2"
PUBLIC = Path(__file__).with_name("wide-prefix.json")
PUBLIC_SHA = "1a17a6dbc834288aa9b8e5d5abcadcf797b35c651915b1e197ad78a7f159d23d"
TAGS = tuple(k+str(m)+s for k in "mt" for s in "sf" for m in (128,129))
SCOPE = dict(schema="wide-prefix.v1",comparison="cpu_to_stack",capacity=512,
             cpu_batch=512,selection="all",edition="short",manifest=INDEX,
             input_scope="fixed_prefix",scored_logits=[256,510],
             complete_corpus=False,raw_streams_rechecked=False,deploy=False,price=None,
             matched_prefix_rows=[128,129],controller_metrics=["mean_kl","rmse","linf"])
FIELDS = ("targets","nll","ppl","top1_agree","top1_hits","mean_kl","rmse","linf")


def small(path):
    size = path.stat().st_size
    require(path.suffix==".json" and 0<size<1<<20 and path.is_file()
            and not path.is_symlink(),"small receipt required")
    with path.open("rb") as f:
        data = f.read(size+1)
    require(len(data)==size,"receipt changed during read")
    return sha(data)


def shape(tag):
    width = int(tag[1:4])
    return width,512 if tag[-1]=="f" else width


def validate_values(values,n):
    exact_fields(values,FIELDS,"paired aggregate")
    integer(values["targets"],n,n)
    integer(values["top1_agree"],0,n)
    for key in ("nll","ppl","top1_hits"):
        require(type(values[key]) is list and len(values[key])==2,"two arms required")
    for loss,ppl,hits in zip(values["nll"],values["ppl"],values["top1_hits"],strict=True):
        close(ppl,math.exp(number(loss)/n),"PPL")
        integer(hits,0,n)
    x,y = values["top1_hits"]
    require(max(0,x+y-n)<=values["top1_agree"]<=n-abs(x-y),"Top1 counts")
    kl,rmse,linf = (number(values[k]) for k in ("mean_kl","rmse","linf"))
    require(rmse<=linf and kl<=min(2*linf,linf*linf/2)+1e-12,"error envelope")


def window(left,right,lo,hi,measured):
    """Recompute all metrics available without logits and bind controller-only fields."""
    pairs = [(left[i],right[i]) for i in range(lo,hi)]
    require(all(a["target"] is not None and a["target"]==b["target"] for a,b in pairs),"labels")
    n = len(pairs)
    losses = [math.fsum(pair[j]["nll"] for pair in pairs) for j in range(2)]
    result = dict(targets=n,nll=losses,ppl=[math.exp(s/n) for s in losses],
                  top1_agree=sum(a["top"]==b["top"] for a,b in pairs),
                  top1_hits=[sum(pair[j]["top"]==pair[j]["target"] for pair in pairs) for j in range(2)])
    subset(measured,result)
    close(measured["signed_nll"],(losses[1]-losses[0])/n,"mean signed loss")
    integer(measured["max_kl_position"],lo,hi-1)
    require(number(measured["max_kl"])>=number(measured["mean_kl"]),"maximum KL")
    result.update({k:measured[k] for k in ("mean_kl","rmse","linf")})
    validate_values(result,n)
    return result


def receipt(arm,base,control):
    tag = arm["tag"]
    require(tag in TAGS,"wide tag")
    m,n = shape(tag)
    d = base/("n55wide_"+tag+"_wide")
    plan_dir = control/"wide-inspection"/tag
    cpu_dir = control/"wide-cpu"/tag
    group = control/"wide-pairs"/tag
    exit_doc = document(d/"exit.json",arm["receipt"])
    report = document(d/"out",arm["report"])
    subset(exit_doc,dict(rc=0,label=d.name,launches=arm["launches"]))
    queues = exit_doc["by_queue"]
    require(type(queues) is list and len(queues)==8 and all(type(v) is int and v>=0 for v in queues)
            and sum(queues)==arm["launches"]>0,"physical counts")
    exact_fields(arm["outputs"],("scores.f32","hidden.f32"),"output names")
    subset(exit_doc["files"],dict(arm["outputs"],out=arm["report"]))
    plan = report["plan"]
    src = plan["source"]
    subset(plan,dict(edition="short",prefix=n,capacity=512))
    subset(src,dict(m=m,layers=MODELS[tag[0]][6],vocab=MODELS[tag[0]][4]))
    require(report["model"]==MODELS[tag[0]][1],"model")
    expected = dict(plan=dict(plan,source=dict(src,input=src["input"][2],model=src["model"][2])),
                    input=report["input"],model=report["model"])
    path = plan_dir/"plan.json"
    require(canon(document(path,small(path)))==canon(expected),"requested plan")
    ids = plan_dir/"input.i32"
    raw = blob(ids,report["input"],4*n)
    proof_file = cpu_dir/"proof.json"
    hashes = {k:small(group/(k+".json")) for k in ("standard","wide","pair")}
    hashes["cpu_proof"] = small(proof_file)
    proof = document(proof_file,hashes["cpu_proof"])
    cpu = compact.replay(group/"standard.json",hashes["standard"],cpu_dir/"out",ids)
    device = compact.replay(group/"wide.json",hashes["wide"],d/"out",ids)
    summary = compact.compare(cpu,device)
    contract = sha(canon(["q4-0-dense-ordered-prefill",512,"all","prefix",n,"no-teacher"]).encode())
    require(summary["routes"]==[["cpu",512,512,m,n,"all"],["wide",512,m,n,"all","short"]]
            and cpu[0]["contract"]==contract and cpu[0]["identity"]!=device[0]["identity"],"route")
    subset(device[0],dict(receipt=arm["report"],hidden=arm["outputs"]["hidden.f32"],
                          scores=arm["outputs"]["scores.f32"]))
    require(canon(proof)==canon(dict(input=report["input"],model=report["model"],
            request=cpu[0]["receipt"],scores=cpu[0]["scores"],rows=[r["scores"] for r in cpu[2].values()])),
            "CPU proof")
    stats = wide.owner_review(report,{k:v for k,v in device[0].items() if k!="kind"})
    subset(arm,dict(stats=stats,flash=report["flash"],heads=report["heads"],live=report["arena"],
                    cuts=0,submitted=report["submissions"],events=len(report["events"])))
    measured = document(group/"pair.json",hashes["pair"])
    subset(measured,dict(comparison="standard_cpu_to_wide",scored_range=[0,n-1],
                         complete_corpus=False,physical_kv_verified=False,provider_verified=False))
    changes = summary["score_changes"]
    first = measured["first_score_word"]
    if changes:
        require(type(first) is list and len(first)==2,"first changed score")
        integer(first[0],changes[0],changes[0])
        integer(first[1],0,src["vocab"]-1)
    else:
        require(first is None,"unexpected score change")
    diag = window(cpu[2],device[2],0,n-1,measured["diagnostic"])
    standard = None
    if n==512:
        standard = window(cpu[2],device[2],256,511,measured["standard"])
    else:
        require(measured["standard"] is None,"short prefix labelled standard")
    public = dict(width=m,prefix=n,common_slices=stats["common_slices"],
                  score_rows_changed=len(changes),diagnostic=diag,standard=standard)
    return public,(raw,cpu,device),hashes


def match_prefix(full,short):
    raw,cpu,stack = full
    prefix,reference,device = short
    require(raw[:len(prefix)]==prefix,"prefix drift")
    n = len(prefix)//4
    for a,b in ((cpu,reference),(stack,device)):
        require(len(b[2])==n,"partial prefix")
        for i in range(n):
            lhs,rhs = a[2][i],b[2][i]
            fields = ("scores","hidden","top") if i==n-1 else ("scores","hidden","top","target","nll")
            require(all(lhs[f]==rhs[f] for f in fields),"prefix row mismatch")


def collect(index,control):
    manifest = document(index,INDEX)
    arms = {a["tag"]:a for a in manifest["arms"]}
    require(len(manifest["arms"])==8 and set(arms)==set(TAGS),"missing or duplicated pair")
    subset(manifest,dict(physical=[sum(a["launches"] for a in arms.values()),0,0],deploy=False))
    public,records,hashes = {},{},{}
    for tag in TAGS:
        public[tag],records[tag],hashes[tag] = receipt(arms[tag],index.parent,control)
    for k in "mt":
        full,x,y = records[k+"128f"]
        for tag in (k+"128s",k+"129s"):
            match_prefix(records[k+"128f"],records[tag])
        raw,u,v = records[k+"129f"]
        require(raw==full,"full input drift")
        for left,right in ((x,u),(y,v)):
            require(left[0]["scores"]==right[0]["scores"] and canon(left[2])==canon(right[2]),
                    "cross-width inventory mismatch")
        require(y[0]["hidden"]==v[0]["hidden"],"cross-width hidden commitment")
    result = dict(**SCOPE,compact_inputs_sha256=sha(canon(hashes).encode()),pairs=public,
                  equal_full_stream_digests=["cpu_scores","stack_hidden","stack_scores"])
    validate(result)
    return result


def validate(data):
    exact_fields(data,(*SCOPE,"compact_inputs_sha256","pairs","equal_full_stream_digests"),"wide summary")
    subset(data,dict(**SCOPE,equal_full_stream_digests=["cpu_scores","stack_hidden","stack_scores"]))
    digest(data["compact_inputs_sha256"])
    exact_fields(data["pairs"],TAGS,"eight pairs")
    for tag,item in data["pairs"].items():
        m,n = shape(tag)
        exact_fields(item,("width","prefix","common_slices","score_rows_changed","diagnostic","standard"),"pair")
        slices = sum(1+int(min(m,n-i)>128) for i in range(0,n,m))*MODELS[tag[0]][6]
        subset(item,dict(width=m,prefix=n,common_slices=slices))
        integer(item["score_rows_changed"],0,n)
        validate_values(item["diagnostic"],n-1)
        if n==512:
            validate_values(item["standard"],255)
            full,standard = item["diagnostic"],item["standard"]
            for i in (0,1):
                require(full["nll"][i]>=standard["nll"][i]
                        and 0<=full["top1_hits"][i]-standard["top1_hits"][i]<=256,"window inclusion")
            require(0<=full["top1_agree"]-standard["top1_agree"]<=256 and
                    full["linf"]>=standard["linf"] and
                    full["mean_kl"]*511>=standard["mean_kl"]*255 and
                    full["rmse"]**2*511>=standard["rmse"]**2*255,"window totals")
        else:
            require(item["standard"] is None,"no short standard window")
    for k in "mt":
        a,b = (data["pairs"][k+s] for s in ("128f","129f"))
        for field in ("score_rows_changed","standard","diagnostic"):
            require(canon(a[field])==canon(b[field]),"full width metrics disagree")
    return data


def summary(private=None):
    data = validate(document(PUBLIC,PUBLIC_SHA))
    if private is not None:
        require(canon(collect(*private))==canon(data),"compact wide evidence changed")
    return dict(data,summary_sha256=PUBLIC_SHA,private_receipts_rechecked=private is not None)
