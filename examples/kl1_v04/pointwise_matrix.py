"""Shared KL1 lowering on non-language matrices and channels-last 1x1 outputs.

Compare every word with an independent fixed-order F32 computation. Rotating
warm orders, explicit image pins, guard and provider counters; no device calls
during planning. All weight transformations outside timed intervals.
"""
from argparse import ArgumentParser
from dataclasses import replace
from io import BytesIO
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
from compiler.v04 import q8_lanes, q8_simd_v2
from compiler.v04.commands import Operation, View, lower
from compiler.v04.q8_panel import PanelShape, packed_q8_chunks
from .harness import checked, parse_grants, require, GUARD, plan_counts, byte_delta
from .native import Native, counter_delta
from .simd_plan import load_images


def fixture(n,k,t,inputs=None):
    import numpy as np
    rng = np.random.default_rng(7093+n*17+k+t)
    scale = rng.uniform(-.05,.05,(n,k//32)).astype("<f2")
    q = rng.integers(-128,128,(n,k//32,32),dtype=np.int8)
    raw = np.empty((n,k//32,34),dtype="u1")
    raw[:,:,:2] = scale.view("u1").reshape(n,-1,2)
    raw[:,:,2:] = q.view("u1")
    x = rng.uniform(-1,1,(t,k)).astype("<f4")
    if inputs:
        w_path,x_path = inputs
        raw = np.frombuffer(w_path.read_bytes(),dtype="u1").reshape(n,k//32,34)
        scale = raw[:,:,:2].copy().view("<f2").reshape(n,k//32)
        q = raw[:,:,2:].view("i1")
        x = np.frombuffer(x_path.read_bytes(),dtype="<f4").reshape(t,k)
        require(np.isfinite(x).all() and np.isfinite(scale).all(),"nonfinite matrix fixture")
    # Separate FP32 multiply and add, advancing the reduction index in order.
    expected = np.zeros((t,n),dtype="<f4")
    for col in range(k):
        w = scale[:,col//32].astype("<f4") * q[:,col//32,col%32]
        expected += x[:,col,None]*w
    return raw.tobytes(), x.tobytes(), expected.tobytes()


def one(native, catalog, n,k,t,rounds,inputs=None):
    shape = PanelShape(n,k)
    raw, x, ref = fixture(n,k,t,inputs)
    panel = b"".join(d for _,d in packed_q8_chunks(BytesIO(raw),0,shape,1<<20))
    def slot(idx,size):
        return View(0,idx,64,size)
    xv = slot(0,len(x))
    out = slot(1,len(ref))
    weights, calls = {}, {}
    for index,(name,impl) in enumerate(catalog.items()):
        if name=="base":
            q8_simd_v2.validate_panel_scales(panel)
            data = panel
        else:
            data = impl.pack(panel,shape)
        weights[name] = (slot(index+2,len(data)),data)
    caps = {(0,v.allocation):v.size+128 for v in [xv,out]+[v for v,d in weights.values()]}
    for name,impl in catalog.items():
        op = Operation(0,impl.PANEL,(weights[name][0],xv,out,n,k,t))
        calls[name] = lower(impl.specialize_projection(op,1<<29),impl.KERNELS,caps,{0:impl.FEATURES})
        require(len(calls[name])==2,"expected one launch and its fence")
    for (_,idx),length in caps.items():
        native.allocate(0,idx,length)
    def padded(v):
        return replace(v,offset=0,size=v.size+128)
    for v,data in [(xv,x),*weights.values()]:
        native.upload(padded(v),GUARD+data+GUARD)
    for commands in calls.values():
        native.prevalidate(commands)
    poison = GUARD+b"\xff"*len(ref)+GUARD
    samples = []
    for i in range(rounds+1):
        names = list(calls)
        names = names[i%len(names):]+names[:i%len(names)]
        if i%2:
            names.reverse()
        for label in names:
            native.upload(padded(out),poison)
            before = native.report()
            start = clock()
            native.execute(calls[label])
            end = clock()
            delta = counter_delta(before,native.report())
            byte_delta(delta,plan_counts(calls[label]),h2d=0,d2h=0)
            actual = native.download(padded(out))
            require(actual==GUARD+ref+GUARD, "numerical or guard mismatch: "+label)
            samples.append(dict(label=label,round=i,elapsed_ns=end-start,counters=delta))
    for v,data in [(xv,x),*weights.values()]:
        require(native.download(padded(v))==GUARD+data+GUARD,"immutable buffer mismatch")
    print(json.dumps(dict(event="word_check",n=n,k=k,t=t,fp32_words=len(ref)//4,
        sha256=[sha256(a).hexdigest() for a in (raw,x,ref)],
        payload_bytes={k:v.size for k,(v,d) in weights.items()},samples=samples)),flush=True)


def main():
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("native_sha")
    p.add_argument("n",type=int)
    p.add_argument("k",type=int)
    p.add_argument("t",type=int)
    p.add_argument("rounds",type=int)
    p.add_argument("profiles",nargs="+")
    p.add_argument("--inputs",nargs=2,type=Path,metavar=("Q8","FP32"))
    a = p.parse_args()
    require(0<a.t<=32 and 0<a.n<=8192 and 0<a.k<=8192 and a.n%32==a.k%128==0 and
            a.n*a.k*a.t<=1<<29 and 0<a.rounds<=20, "work bounds")
    library = a.root/"lib/libk2rt-v04-native.so"
    checked(library,a.native_sha)
    grants,_ = parse_grants(a.root/"grants.json",{0})
    implementations, images = {}, {}
    for item in a.profiles:
        name,pin = item.split("=")
        require(name not in implementations,"duplicate route")
        impl = q8_simd_v2 if name=="base" else q8_lanes.Projection(name)
        candidates = {k.symbol.rsplit("_",1)[1]: k for k in impl.KERNELS}
        loaded = load_images(a.root/name,pin,candidates,contract=None if name=="base" else impl)
        require(not images.keys() & loaded.keys(),"duplicate symbols")
        images.update(loaded)
        implementations[name] = impl
    native = Native(library)
    try:
        native.open(grants)
        for impl in implementations.values():
            kernel = impl.KERNELS[a.t!=1]
            native.bind(0,kernel,*images[kernel.symbol])
        one(native,implementations,a.n,a.k,a.t,a.rounds,a.inputs)
    finally:
        if native.session:
            before = native.report()
            status = native.close()
            print(json.dumps(dict(event="close",before=before,status=status)))
            require(status==0 or (status==-3 and before["pinned_mask"] and not
                    (before["pending_mask"] or before["ambiguous_mask"])), "unexpected close")
    print("matrix_pass")


if __name__=="__main__":
    main()
