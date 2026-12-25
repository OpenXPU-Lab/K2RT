"""Compare one and two resident replicas with identical real Qwen FFN requests."""
import argparse
import ctypes as C
from pathlib import Path
import sys
import time
import types
import torch
from run_routes import Options, platform
from replica_calibration import replica_sources
from lower import allocate,lower,CODES,require
from resident import API,P,H,U,Stats,Node,unpack
from run_graph import save, MODULE, LICENSE, check, fixture, write_data
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"runtime/scheduler"))
from resident_queue import ReplicaQueue


class Lane:
    def __init__(self,dll,pd,params,ir,plan):
        self.api=API();self.ctx=P();self.handles=[]
        self.pd=pd;written=U()
        req=(U*5)(1,0,0,0,C.sizeof(API))
        require(dll.k2rt_tensor_get_api(req,C.byref(self.api),C.byref(written))==0 and
                written.value==C.sizeof(API),"tensor ABI")
        opts=Options((H*2)(64<<20,64<<20),pd+1,0)
        self.ok(self.api.open(0,C.byref(opts),C.byref(self.ctx)))
        try:
            for i,shape in enumerate(plan["shapes"]):
                m,k=(1,*shape) if len(shape)==1 else shape
                handle=H()
                self.ok(self.api.alloc(self.ctx,m,k,pd+1,C.byref(handle)))
                self.handles.append(handle)
                if i<len(params):self.ok(self.api.upload(self.ctx,handle,params[i].data_ptr(),params[i].nbytes))
            def bind(key):return self.handles[plan["slots"][key]].value if key is not None else 0
            self.nodes=(Node*len(ir["nodes"]))(*(Node(CODES[z["op"]],0,bind(z["x"]),bind(z["w"]),
                    bind(z["y"]),0,0) for z in ir["nodes"]))
            self.input=self.handles[len(params)].value
            self.output=bind(ir["result"])
        except BaseException:
            self.close();raise

    def ok(self,rc):
        if rc:raise RuntimeError(("K2RT lane",self.pd,rc))

    def stats(self):
        s=Stats();self.ok(self.api.stats(self.ctx,C.byref(s)));return unpack(s)

    def run(self,x,dst):
        start=time.monotonic_ns()
        self.ok(self.api.upload(self.ctx,self.input,x.data_ptr(),x.nbytes))
        go=time.monotonic_ns()
        self.ok(self.api.graph(self.ctx,self.nodes,len(self.nodes)))
        done=time.monotonic_ns()
        self.ok(self.api.download(self.ctx,self.output,dst.data_ptr(),dst.nbytes))
        return dict(begin=start,graph_begin=go,graph_end=done,end=time.monotonic_ns())

    def close(self):
        if self.ctx:
            state=self.stats()
            if not state["failed"]:
                for h in reversed(self.handles):self.ok(self.api.release(self.ctx,C.byref(h)))
                s=self.stats()
                require(not s["handles"] and not s["storages"] and
                        all(p["free_bytes"]==p["capacity"] for p in s["pd"]),"release")
            self.ok(self.api.close(C.byref(self.ctx)))


@torch.no_grad()
def main(args):
    torch.set_num_threads(1)
    require(str(torch.__version__)=="2.11.0+cpu","PyTorch wheel")
    out=args.out;out.mkdir(exist_ok=True)
    info={"platform":platform(args.lib,args.mock),"replica_sources":replica_sources()}
    source=args.upstream/"feed_forward.py"
    check(source,MODULE);check(args.upstream/"LICENSE",LICENSE)
    module=types.ModuleType("torchtune_feed_forward")
    exec(compile(source.read_bytes(),str(source),"exec"),module.__dict__)
    x,net=fixture(args.model/"model.safetensors",info,module)
    samples=[torch.roll(x,shifts=j,dims=0).contiguous() for j in range(8)]
    refs=[net(v) for v in samples]
    ir,tensors=lower(torch.export.export(net,(x,),strict=False),x)
    plan=allocate(ir);save(out/"plan.json",dict(ir=ir,allocation=plan))
    info["input"]=[write_data(out/f"x{j}.f32",value) for j,value in enumerate(samples)]
    for j,t in enumerate(refs):write_data(out/f"ref{j}.f32",t)
    dll=C.CDLL(str((args.lib/"libk2rt_tensor.so").resolve()))
    arms=[]
    for arm,domains in enumerate(((0,),(0,1),(0,1),(0,))):
        init=time.monotonic_ns()
        queue=ReplicaQueue(domains,lambda pd:Lane(dll,pd,tensors[:-1],ir,plan))
        try:
            loaded=queue.stats()
            # Warm every lane once. Numerical checks and warmup are outside timing.
            scratch=[torch.empty_like(x) for _ in domains]
            queue.run([(samples[j],buf) for j,buf in enumerate(scratch)])
            require(all(torch.allclose(buf,refs[j],rtol=1e-4,atol=1e-4) for j,buf in enumerate(scratch)),
                    "warmup precision")
            before=queue.stats()
            results=[torch.empty_like(x) for _ in range(32)]
            batch=queue.run([(samples[i%8],buf) for i,buf in enumerate(results)])
            after=queue.stats()
            for j,p in enumerate(domains):
                count=sum(r["pd"]==p for r in batch["requests"])
                u,v=before[j]["pd"][p],after[j]["pd"][p]
                require(count and v["d2h_bytes"]-u["d2h_bytes"]==count*x.nbytes and
                        v["h2d_bytes"]-u["h2d_bytes"]==count*x.nbytes and
                        v["launches"]-u["launches"]==count*len(ir["nodes"]) and
                        v["waits"]-u["waits"]==count,"compute or transport accounting")
            diffs=[]
            for i,buf in enumerate(results):
                diff=(buf.double()-refs[i%8].double()).abs()
                require(bool(torch.all(diff<=1e-4+1e-4*refs[i%8].double().abs())),"real program mismatch")
                diffs.append(float(diff.max()))
                write_data(out/f"a{arm}r{i}.f32",buf)
            arms.append(dict(domains=list(domains),init=init,loaded=loaded,before=before,after=after,
                             batch=batch,max_abs=max(diffs)))
        finally:queue.close()
    save(out/"replicas.json",dict(profile=info,backend="mock" if args.mock else "sdk",arms=arms))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("lib","model","upstream","out"):p.add_argument(key,type=Path)
    p.add_argument("--mock",action="store_true")
    main(p.parse_args())
