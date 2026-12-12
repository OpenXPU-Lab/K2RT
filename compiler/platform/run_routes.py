"""Warm-weight request benchmark or profile-guided execution of one fixed export."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import time
import types

import torch

from lower import allocate, lower, CODES
from resident import API, P, H, U, Stats, Info, Node, unpack, ROWS, REPLICATE
from routes import budget, digest, audit, choose, replay, require, MODES, REQUESTS
from run_graph import save, MODULE, LICENSE, check, fixture, write_data


class Options(C.Structure):
    _fields_ = [("arena_bytes", H*2), ("placement", U), ("reserved", U)]


def platform(lib, mock):
    worker = lib/"k2rt-tensor-worker"
    raw = worker.read_bytes()
    require((b"MOCK free" in raw)==mock and (b"libxpurt.so" in raw)!=mock, "worker profile")
    files = {name:digest((lib/name).read_bytes()) for name in ("k2rt-tensor-worker","libk2rt_tensor.so","libk2rt.so")}
    data = dict(files=files, torch=str(torch.__version__),
                compiler={name:digest(Path(__file__).with_name(name).read_bytes()) for name in
                          ("lower.py","routes.py","run_routes.py","resident.py")})
    if mock:
        return data
    require(not any(k.startswith(("LD_PRELOAD","K2RT_MOCK","K2RT_TEST_")) for k in os.environ), "loader")
    pci = Path("/sys/bus/pci/devices/0000:01:00.0")
    read = lambda f:f.read_text().strip()
    data.update(host=list(os.uname()), boot=read(Path("/proc/sys/kernel/random/boot_id")), pci=str(pci),
                driver=read(Path("/sys/module/kunlun/srcversion")),
                hardware={k:read(pci/k) for k in ("device","vendor","class","current_link_speed","current_link_width")})
    links = subprocess.check_output(["ldd",worker],text=True).splitlines()
    for name in ("libxpurt.so.1","libxpuapi.so","libk2rt.so"):
        candidates = [line.split()[2] for line in links if line.split()[:2]==[name,"=>"]]
        require(len(candidates)==1 and Path(candidates[0]).is_absolute(), "SDK dependency "+name)
        path = Path(candidates[0]).resolve()
        if name=="libk2rt.so":
            require(path==(lib/name).resolve(), "Rust DSO")
            continue
        data[name]=dict(path=str(path),sha256=digest(path.read_bytes()))
    return data


def execute(api, key, ir, plan, params, samples, refs, route, index, folder):
    policy = 1 if route=="pd0" else ROWS
    opts = Options((H*2)(key["arena"],key["arena"]),policy,0)
    ctx, handles = P(), []
    def status():
        s = Stats()
        require(api.stats(ctx,C.byref(s))==0,"stats")
        return unpack(s)
    def ok(rc):
        if rc:
            raise RuntimeError((rc,status() if ctx else None))
    clock = time.monotonic_ns
    user = len(params)
    def bind(i):
        return handles[plan["slots"][i]].value if i is not None else 0
    schedule = key["budget"][route]
    require(schedule["fits"], "insufficient budget")
    result = dict(route=route,index=index,pair=index//2,requests=[])
    outputs = [torch.empty_like(ref) for ref in refs]
    result["begin"] = clock()
    ok(api.open(0,C.byref(opts),C.byref(ctx)))
    try:
        for s, shape in enumerate(plan["shapes"]):
            m,k = (1,*shape) if len(shape)==1 else shape
            h = H()
            if s<=user:
                where = REPLICATE if s<user and policy==ROWS else policy
                ok(api.alloc(ctx,m,k,where,C.byref(h)))
                if s<user:
                    ok(api.upload(ctx,h,params[s].data_ptr(),params[s].nbytes))
            else:
                ok(api.like(ctx,handles[user],k,C.byref(h)))
            handles.append(h)
            info = Info()
            ok(api.info(ctx,h,C.byref(info)))
            require(list(info.local_rows)==(schedule["rows"] if s>=user else [m,m if policy==ROWS else 0]),
                    "non-planned placement")
        nodes = (Node*len(ir["nodes"]))(*(Node(CODES[n["op"]],0,bind(n["x"]),bind(n["w"]),bind(n["y"]),0,0)
                                          for n in ir["nodes"]))
        result["loaded"] = status()
        for x,y in zip(samples,outputs):
            r = dict(begin=clock())
            ok(api.upload(ctx,handles[user],x.data_ptr(),x.nbytes))
            r["graph_begin"] = clock()
            ok(api.graph(ctx,nodes,len(nodes)))
            r["graph_end"] = clock()
            ok(api.download(ctx,bind(ir["result"]),y.data_ptr(),y.nbytes))
            r.update(end=clock(),after=status())
            result["requests"].append(r)
        for h in reversed(handles):
            ok(api.release(ctx,C.byref(h)))
            require(not h.value,"release")
        result["released"] = status()
    finally:
        rc = api.close(C.byref(ctx))
        require(not ctx and rc==0,f"close {rc}")
    result.update(end=clock(),closed=True)
    for i,(row,y,ref) in enumerate(zip(result["requests"],outputs,refs)):
        diff = (y.double()-ref.double()).abs()
        ratio = diff/(1e-4+1e-4*ref.double().abs())
        row.update(elements=y.numel(),reference=key["reference"][i],max_abs=diff.max().item(),
                   max_normalized_error=ratio.max().item(),output=write_data(folder/f"a{index}r{i}.f32",y))
    audit(result,key,route)
    return result


@torch.no_grad()
def main(args):
    require(str(torch.__version__)=="2.11.0+cpu", "PyTorch")
    torch.set_num_threads(1)
    folder = args.out
    folder.mkdir(exist_ok=True)
    source = args.upstream/"feed_forward.py"
    check(source,MODULE)
    check(args.upstream/"LICENSE",LICENSE)
    mod = types.ModuleType("torchtune_feed_forward")
    exec(compile(source.read_bytes(),str(source),"exec"),mod.__dict__)
    report = {}
    x,net = fixture(args.model/"model.safetensors",report,mod)
    samples = [torch.roll(x,shifts=i,dims=0).contiguous() for i in range(REQUESTS)]
    refs = [net(t) for t in samples]
    ir,tensors = lower(torch.export.export(net,(x,),strict=False),x)
    plan = allocate(ir)
    save(folder/"plan.json", dict(ir=ir,allocation=plan))
    require(digest((folder/"plan.json").read_bytes())=="78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9",
            "fixture program")
    key = dict(backend="mock" if args.offline else "sdk", platform=platform(args.lib,args.offline),
               program=digest((folder/"plan.json").read_bytes()),fixture=report,
               shape=list(refs[0].shape), handles=len(plan["shapes"]), nodes=len(ir["nodes"]),
               arena=args.arena,budget=budget(ir,plan,args.arena),
               inputs=[write_data(folder/f"x{i}.f32",a) for i,a in enumerate(samples)],
               reference=[write_data(folder/f"ref{i}.f32",a) for i,a in enumerate(refs)])
    save(folder/"key.json",key)
    if args.collect:
        require(all(v["fits"] for v in key["budget"].values()), "both arms must fit")
        selected = MODES
    else:
        choice = (choose(key,None,args.objective) if args.profile is None
                  else replay(key,args.profile,args.sha256,args.objective))
        save(folder/"selection.json",choice)
        selected = [choice["route"]]
    api, size, dll = API(), U(), C.CDLL(str((args.lib/"libk2rt_tensor.so").resolve()))
    req = (U*5)(1,0,0,0,C.sizeof(api))
    require(dll.k2rt_tensor_get_api(req,C.byref(api),C.byref(size))==0 and
            size.value==api.bytes==C.sizeof(api)==112 and api.major==1 and api.minor==0, "ABI")
    profile = dict(version=1,key=key,arms=[])
    for i,route in enumerate(selected):
        arm = execute(api,key,ir,plan,tensors[:-1],samples,refs,route,i,folder)
        save(folder/f"arm{i}.json",arm)
        profile["arms"].append(arm)
    if args.collect:
        scores = {o:choose(key,profile,o) for o in ("batch","cold","warm")}
        save(folder/"profile.json",profile)
        save(folder/"decisions.json",scores)
        print(json.dumps(scores))
        if args.offline:
            from test_routes import tests
            save(folder/"tests.json",tests(profile,ir,plan))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lib","model","upstream","out"):
        parser.add_argument(name,type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--profile",type=Path)
    group.add_argument("--collect",action="store_true")
    parser.add_argument("--sha256")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--objective",choices=("cold","warm","batch"),default="batch")
    parser.add_argument("--arena",type=int,default=64<<20)
    main(parser.parse_args())
