"""Host execution of compiled graph launch streams with the exact kernel sources."""
from argparse import ArgumentParser
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from compiler.v03.lower import check
from examples.model_v02.gguf import sha256_file


def view(banks, pd, descriptor):
    bank, offset, size = descriptor
    data = banks[pd,bank]
    check(offset >= 0 and size > 0 and offset+size <= data.size and offset % 64 == 0, "invalid span")
    return data[offset:offset+size]


def coefficients(t,p):
    frequency = np.power(np.float32(5000000), -np.arange(0,128,2,dtype=np.float32)/128)
    angle = np.arange(p,p+t,dtype=np.float32)[:,None]*frequency
    return np.concatenate((np.cos(angle),np.sin(angle)),axis=1).reshape(-1).view(np.uint8)


def allocate(plan, path, panel_shapes=None):
    banks = {}
    for pd,sizes in enumerate(plan["arenas"]):
        for k,n in enumerate(sizes):
            if n:
                backing = np.empty(n+64,np.uint8)
                shift = -backing.ctypes.data % 64
                banks[pd,k] = backing[shift:shift+n]
                if k:
                    banks[pd,k].fill(255)
    with path.open("rb") as stream:
        for spec in plan["weights"].values():
            for pd,dst in spec["destinations"]:
                stream.seek(spec["file_offset"])
                target = view(banks,pd,dst)
                check(len(target)==spec["nbytes"]==stream.readinto(target), "short GGUF")
                shape = (panel_shapes or {}).get((pd,dst[1]))
                if shape:
                    n,k = shape
                    blocks = target.reshape(n//32,32,k//128,4,34)
                    target[:] = blocks.transpose(0,2,1,3,4).copy().reshape(-1)
    return banks


def difference(a,b):
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite or shape")
    delta = a.astype(np.float64)-b
    return dict(values=a.size,max_abs=float(np.abs(delta).max()),
                rel_l2=float(np.linalg.norm(delta.ravel()) / max(1e-30,np.linalg.norm(b.ravel()))))


def verify_binding(backend, data, digest):
    decode = backend.k2rt_v03_plan_decode
    decode.argtypes = (ct.c_char_p,ct.c_size_t,ct.c_char_p,ct.POINTER(ct.c_void_p))
    ptr = ct.c_void_p()
    status = decode(data,len(data),digest.encode("ascii"),ct.byref(ptr))
    check(status==0 and ptr.value, f"native plan decoder rejected step, status {status}")
    backend.k2rt_v03_plan_free(ptr)


def run_stream(banks, data, layers, t, library, full, panel_ledger=None):
    captured = {}
    launches = [0,0]
    cross = 0
    index = -1
    for row in data.decode("ascii").splitlines()[1:]:
        kind,pd,*args = row.split("\t")
        pd = int(pd)
        if kind=="A":
            check(len(banks[pd,int(args[0])])==int(args[1]), "arena mismatch")
            continue
        index += 1
        if kind=="C":
            k,offset,dst,out,where,size = map(int,args)
            scratch = view(banks,pd,(k,offset,size)).copy()
            view(banks,dst,(out,where,size))[:] = scratch
            cross += size
            continue
        check(kind=="K","unexpected command")
        entry = args[0]
        if full and entry in ("k2rt_v03_gemv_q8","k2rt_v03_gemm_q8"):
            entry += "_full"
        f = getattr(library,entry)
        argv = []
        for arg in args[1:]:
            tag,*parts = arg.split(":")
            if tag=="P":
                result = view(banks,pd,list(map(int,parts)))
                argv.append(ct.c_void_p(result.ctypes.data))
            else:
                check(tag=="U" and len(parts)==1,"expected u32")
                argv.append(ct.c_uint32(int(parts[0])))
        if panel_ledger is not None and entry in ("k2rt_v03_gemm_q8","k2rt_v03_gemv_q8"):
            n,k,width = [v.value for v in argv[-3:]]
            ledger = (ct.c_uint64*3)()
            panel = library.k2rt_v03_panel
            panel.restype = None
            panel(*argv,ledger)
            readers = min(n//32,16) if width==1 and k<=2048 else n//32
            check(list(ledger)==[readers*k*4*width,n*(k//32)*34,width*n*4],"unexpected panel traffic")
            panel_ledger.append([n,k,width,*ledger])
        else:
            f.restype = None
            f(*argv)
        launches[pd] += 1
        if str(index) in layers:
            captured[layers[str(index)]] = result.view("<f4").reshape(t,2048).copy()
    check(set(captured)==set(range(42)), "missing layer captures")
    return np.stack([captured[i] for i in range(42)]),launches,cross


def replay(args):
    plan = json.loads((args.graph/"plan.json").read_bytes())
    cpu = json.loads((args.reference/"run.json").read_bytes())
    check(plan["device_enabled"] is False and plan["weights_sha256"]==cpu["weights_sha256"]==
          sha256_file(args.weights), "unverified model identity")
    lib = ct.CDLL(str(args.library.resolve()))
    rows = []
    for step in plan["steps"]:
        path = args.graph/step["file"]
        check(path.parent==args.graph, "unexpected plan path")
        data = path.read_bytes()
        verify_binding(lib,data,step["sha256"])
        rows.append(data)
    check(len(cpu["calls"])==len(rows), "reference trajectory length")
    shapes = {}
    if args.panel:
        check(not args.full,"select one diagnostic projection route")
        for data in rows:
            for row in data.decode().splitlines():
                if not row.startswith("K\t"):
                    continue
                _,pd,entry,weight,*rest = row.split("\t")
                if entry in ("k2rt_v03_gemm_q8","k2rt_v03_gemv_q8"):
                    key = int(pd),int(weight.split(":")[2])
                    shape = tuple(int(v[2:]) for v in rest[-3:-1])
                    check(shapes.setdefault(key,shape)==shape and shape[0]%32==0,"inconsistent panel storage")
        check(len(shapes)==295,"incomplete projection repack")
    banks = allocate(plan,args.weights,shapes)
    result = dict(backend="CPU compiled .xpu bodies, no device execution",physical_submissions=0,
                  checkpoint=plan["weights_sha256"],library_sha256=sha256_file(args.library),
                  plan_sha256=sha256_file(args.graph/"plan.json"),full_workers=args.full,calls=[])
    tokens = cpu["prompt"]
    for i,(step,data,ref) in enumerate(zip(plan["steps"],rows,cpu["calls"],strict=True)):
        t,p = step["symbols"]["T"],step["symbols"]["P"]
        check(tokens==ref["inputs"] and t==len(tokens) and p==ref["past"], "greedy trajectory diverged")
        inputs = np.array(tokens,dtype="<i4").view("u1")
        check(all(type(v) is int and 0<=v<130560 for v in tokens), "token outside vocabulary")
        for pd,io in enumerate(step["io"]):
            if "@rope" in io:
                view(banks,pd,io["@rope"])[:] = coefficients(t,p)
            if "token_ids" in io:
                ids = view(banks,pd,io["token_ids"])
                ids.fill(0)
                ids[:len(inputs)] = inputs
        begin = perf_counter_ns()
        ledger = [] if args.panel else None
        layers,runs,traffic = run_stream(banks,data,step["layers"],t,lib,args.full,ledger)
        elapsed = perf_counter_ns()-begin
        def public(name):
            pd,desc = [(pd,io[name]) for pd,io in enumerate(step["io"]) if name in io][0]
            return view(banks,pd,desc).view("<f4")
        output_rows = 1 if plan["placement"].get("last_logits_only") else t
        logits = public("logits").reshape(output_rows,130560)
        k0,v0 = [public("layer0."+name+"_cache").reshape(t+p,2,128) for name in ("k","v")]
        next_id = int(logits[-1].argmax())
        with np.load(args.reference/ref["archive"]) as oracle:
            original = oracle["logits"][-output_rows:]
            order = np.argsort(-logits,axis=1)[:,:5]
            other = np.argsort(-original,axis=1)[:,:5]
            layer_diff = [difference(x,y) for x,y in zip(layers,oracle["layers"],strict=True)]
            record = dict(tokens=t,past=p,next_token=next_id,launches=runs,copy_bytes=traffic,
                          host_execution_ns=elapsed,logits=difference(logits,original),
                          top1=int(np.sum(order[:,0]==other[:,0])),
                          ordered_top5=int(np.all(order==other,axis=1).sum()),
                          layer_errors=layer_diff,k0=difference(k0,oracle["k0"]),v0=difference(v0,oracle["v0"]))
        if ledger is not None:
            record["panel_dma_N_K_T_X_W_Y"] = ledger
        result["calls"].append(record)
        np.savez_compressed(args.out/f"call-{i:02d}.npz",logits=logits,layers=layers,k0=k0,v0=v0)
        print(i,next_id,record["logits"],"worst layer",max(x["rel_l2"] for x in layer_diff),
              "top1",record["top1"],"top5",record["ordered_top5"],flush=True)
        tokens = [next_id]
    result["greedy_match"] = [r["next_token"] for r in result["calls"]]==cpu["greedy"]
    result["pass"] = result["greedy_match"] and all(
        r["top1"]==r["logits"]["values"]//130560 and r["logits"]["rel_l2"]<=0.001 and
        max(x["rel_l2"] for x in r["layer_errors"])<=0.002 for r in result["calls"])
    (args.out/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    check(result["pass"],"host numerical comparison failed")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("weights","graph","library","reference","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--full",action="store_true",help="Compare the alternative 64-worker projection bodies on CPU")
    parser.add_argument("--panel",action="store_true",help="Reorder Q8 weights and compare the packed-panel sources on CPU")
    replay(parser.parse_args())
