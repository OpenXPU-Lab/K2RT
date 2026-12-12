"""Validate VMFB execution receipts and all values using only the standard library."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

PLAN="78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9"
VMFB="44ea93850f26ed0bcbfa80a76289bef32d6832952d27ad3721b18e11b93a0417"
TABLE="46a80d1464ced09e6c108c0676d33b23d0e6cd83698ec84cce4526d91e885299"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def artifact(base):
    vm=(base/"ffn.vmfb").read_bytes()
    table=(base/"table.bin").read_bytes()
    dso=base/"libk2rt_iree_ffn.so"
    require(sha256(vm).hexdigest()==VMFB and sha256(table).hexdigest()==TABLE and
            vm.count(table)==1 and dso.read_bytes().count(vm)==1,"embedded executable")
    return digest(dso)


def verify(out,mode,base=None):
    read=lambda f:json.loads((out/f).read_bytes())
    inputs=read("inputs.json")
    require(mode in ("mock","sdk") and mode==inputs["backend"],"backend")
    require(digest(out/"plan.json")==PLAN and inputs["model_sha256"]==
            "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe" and
            inputs["module_sha256"]=="a549ca727c6e9230c7947b96156cf6591db6341c0cf1e535e253fb89ca161250","identity")
    prior=("8f48ed253b9744090925244b47eb5d0802261e99afebc09944eb9f5c864bb812",
           "78d719068442b21371d7937edf8f68f53730b95519c6dcae3a94a000a0ec8698")
    current=("20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b",
             "a74ece8f7902041966e3477c4cca4be7e6c3b1ec0786f97c98a5335b914d0a10",
             "954430f1478d3ec1d369c702919cb511e7b6a39d524d6586c8fff5a5878afb76")
    allowed=([prior+("299ad70b94598c2f89a0e0176f2b579d833738ad40cf8fc09a7b76b0f25a1e05",)] if mode=="mock" else
             [prior+("9614746f1c7bf4b54035b9e3ed305f5f14f5b16a22b620f05be0a262c9bcb56c",),current])
    owner=tuple(inputs["files"][name] for name in ("libk2rt.so","libk2rt_tensor.so","k2rt-tensor-worker"))
    require(owner in allowed,"owner/worker tuple")
    if base:
        require(inputs["files"]["libk2rt_iree_ffn.so"]==artifact(base),"HAL binary")
    for name in ("input","reference"):
        require(inputs[name]==digest(out/(name+".f32")),"reference")
    r=read("receipt.json")
    require(r["close"]==0 and r["hal"]==dict(views=8,releases=8,loaded=1,dispatches=5,barriers=4,
                                              queues=3,completed=3),"HAL resources")
    require(r["uploaded"]==r["recorded"] and r["open_hal_ns"]>0,"recording changed tensor state")
    pd=r["uploaded"]["pd"][0]
    def counters(s,n,reads,empty=False):
        require(len(s["pd"])==2 and not s["failed"] and s["handles"]==s["storages"]==(0 if empty else 8)
                and s["nodes"]==n*5 and s["graphs"]==n,"tensor accounting")
        d,off=s["pd"]
        require(d["pd"]==0 and d["status"]==d["sdk"]==0 and all(
            d[k]==pd[k]!=0 for k in ("generation","pid","stream")),"owner")
        require(off["pd"]==1 and not any(v for k,v in off.items() if k!="pd"),"PD1 active")
        require(d["launches"]==5*n and d["waits"]==n and d["capacity"]==67108864 and
                d["peak_bytes"]==54394880 and d["granted"]==8,"resource accounting")
        require(d["d2h_calls"]==reads and d["d2h_bytes"]==114688*reads and
                d["h2d_calls"]==16 and d["h2d_bytes"]==52412416,"transfer")
        if empty:
            require(d["capacity"]==d["free_bytes"]==d["largest_free"],"leak")
    counters(r["uploaded"],0,0)
    require([row["mode"] for row in r["runs"]]==["native","hal","native","hal","hal","native"],"order")
    prev=r["begin_ns"]
    times=[]
    hashes=set()
    ref=struct.unpack("<28672f",(out/"reference.f32").read_bytes())
    for i,row in enumerate(r["runs"]):
        require(row["index"]==i and row["pair"]==i//2 and prev<row["begin"]<row["end"]<r["end_ns"],"time")
        prev=row["end"]
        times.append(prev-row["begin"])
        counters(row["calculated"],i+1,i)
        counters(row["downloaded"],i+1,i+1)
        raw=(out/f"output{i}.f32").read_bytes()
        require(sha256(raw).hexdigest()==row["digest"],"output hash")
        hashes.add(row["digest"])
        err=[abs(a-b) for a,b in zip(struct.unpack("<28672f",raw),ref)]
        require(all(math.isfinite(e) and e<=1e-4+1e-4*abs(b) for e,b in zip(err,ref)), "numerics")
    require(len(hashes)==1 and r["after_hal"]==r["runs"][-1]["downloaded"],"native and HAL replay")
    counters(r["released"],6,6,True)
    if mode=="mock":
        require(r["negative"]==dict(duplicate=-105,invalid=-105,shape=-105,image=-101,foreign=-108),"negative")
        faults=read("controls.json")
        for case,sdk in (("stale",0),("second",83),("wait",85)):
            c=faults[case]
            require(c["status"]==(-6 if sdk else -101) and c["retry"]==-108 and
                    c["hal"]["views"]==c["hal"]["releases"]==8 and c["hal"]["completed"]==0 and
                    c["hal"]["queues"]==int(bool(sdk)) and c["close"]==(-7 if sdk else 0) and
                    c["after"]["failed"]==int(bool(sdk)) and c["after"]["pd"][0]["sdk"]==sdk and
                    c["after"]["pd"][0]["d2h_bytes"]==0 and c["after"]["graphs"]==0,case)
    return dict(backend=mode,hal=r["hal"],vmfb=VMFB,words_checked=6*28672,max_abs=max(err),
                relative_l2=math.hypot(*err)/math.hypot(*ref),output=hashes.pop(),setup_ns=r["open_hal_ns"],
                cold_native_hal_ns=times[:2],hot_native_hal_hal_native_ns=times[2:],
                h2d_bytes=52412416,d2h_bytes=688128,xdnn_calls=30,explicit_waits=6)


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None),indent=2))
