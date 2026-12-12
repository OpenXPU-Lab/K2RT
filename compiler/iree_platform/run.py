"""Pinned torchtune FFN. Native graph and VMFB share one PD0 owner and tensor set."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import types

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"platform"))
from lower import allocate, lower, require, stablehlo, CODES
from resident import API, H, I, Node, U, P, Stats, unpack
from run_graph import MODULE, LICENSE, check, fixture, save, write_data, check_program

DSO="libk2rt_iree_ffn.so"


class Report(C.Structure):
    _fields_=[(s,H) for s in ("views","releases","loaded","dispatches","barriers","queues","completed")]


class Options(C.Structure):
    _fields_=[("arena_bytes",H*2),("placement",U),("reserved",U)]


def load(path):
    lib=C.CDLL(str(path.resolve()))
    for name,sig in (("ffn_open",(P,P,P)),("ffn_submit",(P,)),("ffn_close",(P,P))):
        f=getattr(lib,name)
        f.argtypes=sig
        f.restype=I
    return lib


def negotiate(folder):
    lib=C.CDLL(str((folder/"libk2rt_tensor.so").resolve()))
    api,size=API(),U()
    q=(U*5)(1,0,0,0,C.sizeof(api))
    require(lib.k2rt_tensor_get_api(q,C.byref(api),C.byref(size))==0 and
            size.value==api.bytes==C.sizeof(api)==112 and api.major==1 and api.minor==0,"ABI")
    return api,lib


def session(api,dso,plan,tensors,ref,out,offline,case=None):
    ctx,vm,receipt=P(),P(),Report()
    handles=[]
    record=dict(runs=[],negative={})
    outputs=[]
    clock=time.monotonic_ns

    def stats():
        s=Stats()
        require(api.stats(ctx,C.byref(s))==0,"stats")
        return unpack(s)

    def ok(status):
        if status:
            raise RuntimeError((status,stats() if ctx else None))

    def release_vm():
        status=dso.ffn_close(C.byref(vm),C.byref(receipt))
        require(not vm and status==0,"HAL release")
        record["hal"]=unpack(receipt)

    compiled=plan["allocation"]
    def slot(i):
        return 0 if i is None else handles[compiled["slots"][i]].value

    opts=Options((H*2)(0,0),1,0)
    record["begin_ns"]=clock()
    ok(api.open(0,C.byref(opts),C.byref(ctx)))
    try:
        for i,(m,k) in enumerate(compiled["shapes"]):
            h=H()
            ok(api.alloc(ctx,m,k,1,C.byref(h)))
            handles.append(h)
            if i<len(tensors):
                ok(api.upload(ctx,h,tensors[i].data_ptr(),tensors[i].nbytes))
        ids=(H*8)(*(h.value for h in handles))
        nodes=(Node*5)(*(Node(CODES[n["op"]],0,slot(n["x"]),slot(n["w"]),slot(n["y"]),0,0)
                        for n in plan["ir"]["nodes"]))
        record["uploaded"]=stats()
        if offline and case is None:
            neg=record["negative"]
            for name,update in (("duplicate",{4:ids[5]}),("invalid",{0:0}),("shape",{0:ids[1],1:ids[0]})):
                changed=(H*8)(*ids)
                for i,v in update.items():
                    changed[i]=v
                neg[name]=dso.ffn_open(ctx,changed,C.byref(vm))
                require(neg[name]==-105 and not vm,"invalid token set")
            # Flip only the embedded VMFB executable bytes. The driver's trusted
            # table is unchanged. Do this in a distinct offline-only library.
            vmfb=(out/"ffn.vmfb").read_bytes()
            raw=bytearray((out/DSO).read_bytes())
            offset=json.loads((out/"build.json").read_bytes())["table_offset"]
            require(raw.count(vmfb)==1,"VMFB location")
            raw[raw.index(vmfb)+offset+72]^=1
            tmp=Path("/tmp/changed.so")
            tmp.write_bytes(raw)
            changed=load(tmp)
            neg["image"]=changed.ffn_open(ctx,ids,C.byref(vm))
            require(neg["image"]==-101 and not vm,"invalid executable")
        start=clock()
        ok(dso.ffn_open(ctx,ids,C.byref(vm)))
        record["open_hal_ns"]=clock()-start
        record["recorded"]=stats()
        if offline and case is None:
            with ThreadPoolExecutor(max_workers=1) as pool:
                neg["foreign"]=pool.submit(dso.ffn_submit,vm).result()
                require(neg["foreign"]==-108,"foreign thread")
        if case is not None:
            if case=="stale":
                ok(api.release(ctx,C.byref(handles[6])))
            rc=dso.ffn_submit(vm)
            record.update(status=rc,after=stats(),retry=dso.ffn_submit(vm))
            require(rc==(-101 if case=="stale" else -6) and record["retry"]==-108,"failed submit")
            release_vm()
            if case=="stale":
                for h in handles:
                    if h.value:
                        ok(api.release(ctx,C.byref(h)))
            return record
        modes=("native","hal","native","hal","hal","native")
        for i,mode in enumerate(modes):
            result=torch.empty_like(ref)
            start=clock()
            status=dso.ffn_submit(vm) if mode=="hal" else api.graph(ctx,nodes,len(nodes))
            end=clock()
            ok(status)
            calculated=stats()
            ok(api.download(ctx,handles[7],result.data_ptr(),result.nbytes))
            outputs.append(result)
            record["runs"].append(dict(mode=mode,index=i,pair=i//2,begin=start,end=end,
                                       calculated=calculated,downloaded=stats()))
        release_vm()
        record["after_hal"]=stats()
        for h in reversed(handles):
            ok(api.release(ctx,C.byref(h)))
            require(not h.value,"handle")
        record["released"]=stats()
    finally:
        try:
            if vm:
                release_vm()
        finally:
            rc=api.close(C.byref(ctx))
            record.update(close=rc,end_ns=clock())
            require(not ctx and rc==(-7 if case in ("second","wait") else 0),"owner close")
    for i,y in enumerate(outputs):
        record["runs"][i]["digest"]=write_data(out/f"output{i}.f32",y)
    save(out/"receipt.json",record)
    for y in outputs:
        torch.testing.assert_close(y,ref,atol=1e-4,rtol=1e-4)
        require(torch.equal(y.view(torch.int32),outputs[0].view(torch.int32)),"native vs HAL mismatch")
    return record


@torch.no_grad()
def main(folder,model,upstream,out,offline):
    worker=(folder/"k2rt-tensor-worker").read_bytes()
    require((b"MOCK free" in worker)==offline and (b"libxpurt.so" in worker)!=offline,"worker identity")
    require(str(torch.__version__)=="2.11.0+cpu","torch")
    torch.set_num_threads(1)
    source=upstream/"feed_forward.py"
    check(source,MODULE)
    check(upstream/"LICENSE",LICENSE)
    mod=types.ModuleType("torchtune_feed_forward")
    exec(compile(source.read_bytes(),str(source),"exec"),mod.__dict__)
    haldir=out if offline else folder
    files=[folder/name for name in ("libk2rt_tensor.so","libk2rt.so","k2rt-tensor-worker")]+[haldir/DSO]
    report=dict(backend="mock" if offline else "sdk",files={f.name:sha256(f.read_bytes()).hexdigest() for f in files})
    x,net=fixture(model/"model.safetensors",report,mod)
    ref=net(x)
    report["input"]=write_data(out/"input.f32",x)
    report["reference"]=write_data(out/"reference.f32",ref)
    ir,tensors=lower(torch.export.export(net,(x,),strict=False),x)
    plan=dict(ir=ir,allocation=allocate(ir))
    save(out/"plan.json",plan)
    (out/"model.mlir").write_text(stablehlo(ir))
    check_program(out)
    save(out/"inputs.json",report)
    api,keep=negotiate(folder)
    dso=load(haldir/DSO)
    record=session(api,dso,plan,tensors,ref,out,offline)
    print("PASS",record["hal"])
    if offline:
        controls={}
        for case in ("stale","second","wait"):
            if case!="stale":
                os.environ["K2RT_MOCK_FAIL"]=case
            try:
                controls[case]=session(api,dso,plan,tensors,ref,out,True,case)
            finally:
                os.environ.pop("K2RT_MOCK_FAIL",None)
        save(out/"controls.json",controls)
        print("PASS",record["negative"],"stale owner, partial submit and wait faults")


if __name__=="__main__":
    require(len(sys.argv)==5 or sys.argv[5:]==["--offline"],"LIB MODEL UPSTREAM OUT [--offline]")
    main(*map(Path,sys.argv[1:5]),len(sys.argv)==6)
