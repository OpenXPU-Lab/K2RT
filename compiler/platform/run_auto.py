"""Execute a real exported FFN through the logical-card replica policy in a new window."""
import argparse
import ctypes as C
from pathlib import Path
import types
import torch
from run_graph import save,fixture,MODULE,LICENSE,check,write_data
from run_replicas import Lane,platform
from lower import allocate,lower,require
from replica_calibration import key_for,replica_sources
from auto_queue import load_profile,open_queue

@torch.no_grad()
def execute(args):
    torch.set_num_threads(1)
    source=args.upstream/"feed_forward.py";check(source,MODULE);check(args.upstream/"LICENSE",LICENSE)
    module=types.ModuleType("torchtune_feed_forward")
    exec(compile(source.read_bytes(),str(source),"exec"),module.__dict__)
    report={"platform":platform(args.lib,False),"replica_sources":replica_sources()}
    x,net=fixture(args.model/"model.safetensors",report,module)
    samples=[torch.roll(x,shifts=i,dims=0).contiguous() for i in range(8)]
    references=[net(s) for s in samples]
    ir,tensors=lower(torch.export.export(net,(x,),strict=False),x)
    plan=allocate(ir)
    save(args.out/"plan.json",dict(ir=ir,allocation=plan))
    key=key_for(report,args.out/"plan.json")
    profile=load_profile(args.profile,args.sha256,plan=args.out/"plan.json")
    dll=C.CDLL(str((args.lib/"libk2rt_tensor.so").resolve()))
    reservation=64<<20
    queue,decision=open_queue(lambda d:Lane(dll,d,tensors[:-1],ir,plan),
                              [reservation]*2,reservation,args.requests,key,profile,True)
    try:
        warm=[torch.empty_like(x) for _ in queue.owners]
        queue.run([(samples[i],y) for i,y in enumerate(warm)])
        for i,y in enumerate(warm):torch.testing.assert_close(y,references[i],rtol=1e-4,atol=1e-4)
        start=queue.stats()
        outputs=[torch.empty_like(x) for _ in range(args.requests)]
        batch=queue.run([(samples[i%8],y) for i,y in enumerate(outputs)])
        end=queue.stats()
        for j,pd in enumerate(decision["domains"]):
            count=sum(r["pd"]==pd for r in batch["requests"])
            a,b=start[j]["pd"][pd],end[j]["pd"][pd]
            for name,per in (("h2d_bytes",x.nbytes),("d2h_bytes",x.nbytes),("launches",5),("waits",1)):
                require(b[name]-a[name]==count*per,name)
    finally:queue.close()
    for i,y in enumerate(outputs):
        torch.testing.assert_close(y,references[i%8],rtol=1e-4,atol=1e-4)
        write_data(args.out/f"y{i}.f32",y)
    for i,ref in enumerate(references):write_data(args.out/f"reference{i}.f32",ref)
    save(args.out/"execution.json",dict(key=key,decision=decision,profile=args.sha256,
                                       batch=batch,before=start,after=end,backend="sdk"))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("lib","model","upstream","out","profile"):parser.add_argument(field,type=Path)
    parser.add_argument("sha256");parser.add_argument("--requests",type=int,choices=(1,32),default=32)
    execute(parser.parse_args())
