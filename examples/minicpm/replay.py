"""Replay only frozen, verified W8A16 boundary samples. One DSO per process."""
import argparse
import csv
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

SHAPES = {(2560,2048): "qkv", (2048,2048): "o", (12288,2048): "gate_up",
          (2048,6144): "down", (130560,2048): "head"}
NAMES = "seq phase op id second m n k rc keep x_sha256 y_sha256 saved_bytes".split()
P, I = c.c_void_p, c.c_int


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(v):
    view=memoryview(v)
    if not view.c_contiguous:
        view=memoryview(np.ascontiguousarray(v))
    return hashlib.sha256(view.cast("B")).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_events(path):
    with path.open(encoding="ascii") as f:
        reader = csv.DictReader(f, delimiter="\t")
        require(reader.fieldnames == NAMES, "invalid trace header")
        rows, seen = [], {}
        for i, record in enumerate(reader, 1):
            require(len(record)==len(NAMES), "incomplete record")
            r = {k:v if k in ("op","x_sha256","y_sha256") else int(v)
                 for k,v in record.items()}
            require(r["seq"]==i and 0<=r["phase"]<=6 and r["rc"]==0 and
                    r["keep"] in (0,1) and r["saved_bytes"]<=430<<20, "trace failure")
            m,n,k,uid,b = (r[z] for z in ("m","n","k","id","second"))
            require(uid>0 and (r["op"]=="G" or b==0), "invalid id")
            if r["op"]=="W":
                require(uid not in seen and (n,k) in SHAPES and m==0,"invalid weight")
                seen[uid] = (n,k)
            elif r["op"]=="F":
                require(1<=m<=512 and seen.get(uid)==(n,k),"invalid linear")
            else:
                require(r["op"]=="G" and 1<=m<=64 and seen.get(uid)==(2*n,k) and
                        seen.get(b)==(k,n),"invalid MLP")
            rows.append(r)
    return rows


def raw(root, r, suffix, dtype, shape):
    p = root/f"{r['seq']}.{suffix}"
    require(not p.is_symlink() and p.is_file() and
            p.stat().st_size == int(np.prod(shape))*np.dtype(dtype).itemsize, "bad extent")
    arr = np.memmap(p, mode="r", dtype=dtype, shape=shape)
    require(digest(arr) == r["x_sha256" if suffix in ("x","w") else "y_sha256"],
            f"changed bytes in {p.name}")
    return arr


def samples(root, r):
    m,n,k = r["m"],r["n"],r["k"]
    if r["op"]=="W":
        return raw(root,r,"w","i1",(n,k)), raw(root,r,"mx","<f4",(n,))
    return (raw(root,r,"x","<f2",(m,k)),
            raw(root,r,"y","<f2",(m,n if r["op"]=="F" else k)))


def inspect(root, rows, mock=False):
    chosen = [r for r in rows if r["keep"]]
    weights = {r["id"] for r in chosen if r["op"]=="W"}
    require(len(weights)==5 and {(r["n"],r["k"]) for r in chosen if r["op"]=="W"}==set(SHAPES),
            "missing a weight family")
    count = 0
    for r in chosen:
        require(r["id"] in weights and (not r["second"] or r["second"] in weights), "missing weight")
        x,y = samples(root,r)
        if r["op"]!="W":
            require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite sample")
        else:
            require(np.isfinite(y).all() and np.min(y)>=0 and x.min()>=-127, "invalid weight")
        count += x.nbytes+y.nbytes
        require(count==r["saved_bytes"], "capture accounting")
        del x,y
    if not mock:
        registered=[r for r in rows if r["op"]=="W"]
        used={i for r in rows if r["op"]!="W" for i in (r["id"],r["second"]) if i}
        require([r["id"] for r in registered]==list(range(1,171)) and
                used==set(range(2,171)) and weights=={2,3,4,5,170},"unexpected weight layout")
        require([r["id"] for r in registered if r["n"]==130560]==[1,170] and
                registered[-1]["x_sha256"]=="eb137684041964e2f763062f8340f7f5e7e4bb32bd1d3ab4ecdbf198e476d94a" and
                registered[-1]["y_sha256"]=="79e378868d971a2100911f04fe3224f633474130684b8f11b287e7098ddaa2d9",
                "effective head changed")
        for phase in range(1,7):
            group = [r for r in rows if r["phase"]==phase and r["op"]!="W"]
            require(any(r["n"]==130560 for r in group), "missing logits")
            require(any(r["op"]=="G" for r in group), "missing pure decode")
        for m in (1,8):
            for shape in ((2560,2048),(2048,2048),(130560,2048)):
                require(any(r["m"]==m and (r["n"],r["k"])==shape for r in chosen), "missing M")
        require(any(r["phase"] in (4,5) and r["m"]>8 for r in chosen),"missing mixed batch")
    return chosen


def report(**kw):
    print(json.dumps(kw,allow_nan=False,separators=(",",":")), flush=True)


def invoke(a, selected):
    require(file_sha(a.lib)==a.lib_sha, "provider changed")
    lib = c.CDLL(str(a.lib.resolve(strict=True)))
    require(a.mock == hasattr(lib,"k2rt_mock_only"), "mock mismatch")
    if a.arm=="control":
        require(a.lib_sha=="bb481d8bd9b58d1a0fd431bf66375266e3640161f3a6543e2813c6388e3c2196",
                "unrecognized baseline")
    if not a.mock:
        require(hasattr(lib, "k2rt_w8_linear_v1")== (a.arm=="k2rt"), "wrong provider")
    def bind(name, ret, *args):
        f=getattr(lib,"k200_w8a16_"+name)
        f.argtypes, f.restype = list(args), ret
        return f
    init=bind("init",I,c.POINTER(P),I)
    info=bind("ctx_info",I,P,c.POINTER(I),c.POINTER(I),c.POINTER(I))
    put=bind("upload_weight",I,P,I,P,P,I,I)
    linear=bind("fc",I,P,I,P,P,I,I,I)
    gate=bind("mlp_chain",I,P,I,I,P,P,I,I,I)
    close=bind("shutdown",None,P)
    if a.arm=="k2rt":
        closer=lib.k2rt_w8_close_v1
        closer.argtypes, closer.restype = [c.POINTER(P)],I
    sid=P()
    def check(rc):
        if rc: raise RuntimeError(f"provider error {rc}")
    check(init(c.byref(sid),1))
    calls=0
    try:
        vals=[I(),I(),I()]
        check(info(sid,*(c.byref(v) for v in vals)))
        require([v.value for v in vals]==[4,1,4],"context configuration")
        report(kind="session",arm=a.arm,provider=a.lib_sha,events=a.events_sha,
               pd=1,context=[v.value for v in vals],mock=a.mock)
        for r in selected:
            if r["op"]!="W": continue
            w,mx=samples(a.capture_dir,r)
            check(put(sid,r["id"],w.ctypes.data,mx.ctypes.data,r["n"],r["k"]))
            report(kind="weight",id=r["id"],n=r["n"],k=r["k"],sha=r["x_sha256"],max_sha=r["y_sha256"])
            del w,mx
        def issue(r,x,expected,label):
            nonlocal calls
            m,n,k,uid,b=len(x),r["n"],r["k"],r["id"],r["second"]
            require(x.flags.c_contiguous and x.shape==(m,k), "bad input stride")
            out=np.full(expected.shape,np.nan,dtype=np.float16)
            if r["op"]=="F":
                check(linear(sid,uid,x.ctypes.data,out.ctypes.data,m,n,k))
            else:
                check(gate(sid,uid,b,x.ctypes.data,out.ctypes.data,m,k,n))
            calls+=1
            require(np.isfinite(out).all(), "nonfinite output")
            diff=(out.view("<u2")!=expected.view("<u2"))
            i=int(np.argmax(diff)) if np.any(diff) else None
            report(kind="call",seq=r["seq"],phase=r["phase"],op=r["op"],
                   label=label,m=m,n=n,k=k,weight=uid,second=b,x=digest(x),
                   y=digest(out),expected=digest(expected),word_diff=int(diff.sum()),
                   row_sha=[digest(t) for t in out],first=i,
                   first_bits=None if i is None else [int(z.view("<u2").flat[i]) for z in (out,expected)],
                   max_abs=float(np.max(np.abs(out.astype(np.float32)-expected))),
                   row_diff=diff.sum(axis=1).tolist())
        for r in selected:
            if r["op"]=="W":continue
            x,expected=samples(a.capture_dir,r)
            issue(r,x,expected,"original")
            issue(r,x,expected,"repeat")
            if len(x)>1 and r["phase"] in (3,4,5):
                # Preserve the exact same last row. Only its companions change.
                issue(r,x[-1:],expected[-1:],"last-alone")
                if r["op"]=="F" and r["n"] in (2560,12288,130560):
                    issue(r,np.ascontiguousarray(x[::-1]),expected[::-1],"reverse")
    finally:
        if a.arm=="k2rt":
            check(closer(c.byref(sid)))
            require(not sid.value,"owner retained")
        else:
            close(sid)
    report(kind="closed",calls=calls,arm=a.arm)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--capture-dir",type=Path,required=True)
    p.add_argument("--events-sha",required=True)
    p.add_argument("--lib",type=Path,required=True)
    p.add_argument("--lib-sha",required=True)
    p.add_argument("--arm",choices=["control","k2rt"],required=True)
    p.add_argument("--mock",action="store_true")
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    path=a.capture_dir/"events.tsv"
    require(not path.is_symlink() and file_sha(path)==a.events_sha,"trace changed")
    selected=inspect(a.capture_dir,read_events(path),a.mock)
    report(kind="validated",artifacts=len(selected),events=a.events_sha)
    if not a.check_only:
        invoke(a,selected)


if __name__=="__main__":
    main()
