"""Build WASM controls with --build, or replay the saved corpus using only Python."""
import argparse
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from frontend import HERE, ROOT, bridge, compile_source, driver, images_at, lower, options
from negative import SAMPLE, negative
from lower import arithmetic

DENSE = (ROOT/"frameworks/opencl/mm.cl").read_bytes()
TRANSPOSE = SAMPLE.replace(b"item*(K+5) + i",b"item + (M+5)*i").replace(
    b"item*(N+3) + feature", b"item + feature*(M+3)").replace(b"project(",b"transpose_out(")
CASES = [("dense",DENSE,(2,5,7)), ("padded",SAMPLE,(3,7,35)),
         ("transpose",TRANSPOSE,(2,64,33)), ("tiny",SAMPLE,(1,1,1))]
SOURCES = [HERE/n for n in ("frontend.py","control.c","wasm_libc.c","wasm_check.js",
                            "negative.py","check.py","bridge.c.in","projection.cl")]
SOURCES += [ROOT/n for n in ("tools/kl1/lower.py","tools/kl1/pack.py","tensor/matmul_integer.c",
                             "tensor/matmul_integer.h","include/k2rt.h","backends/kl1/kl1.h",
                             "frameworks/opencl/mm.cl")]


def identities(out):
    return {**{p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in SOURCES},
            **{f"{name}/{f}":digest((out/name/f).read_bytes()) for name,_,_ in CASES
               for f in ("manifest.json","host-wasm.bin","oracle.ll")}}


def digest(data):
    return sha256(data).hexdigest()


def fixture(name, shape):
    m,k,n = shape
    # Independent of the affine AST analysis and generated bridge.
    if name=="dense":
        a,b,y = (0,k,1),(0,n,1),(0,n,1)
    elif name=="transpose":
        a,b,y = (3,1,m+5),(7,1,k+2),(4,1,m+3)
    else:
        a,b,y = (3,k+5,1),(7,1,k+2),(4,n+3,1)
    def at(v,i,j):
        return v[0]+v[1]*i+v[2]*j
    la,lb,ly = at(a,m-1,k-1)+1,at(b,k-1,n-1)+1,at(y,m-1,n-1)+1
    left = (C.c_int8*la)(*[(i*73)%256-128 for i in range(la)])
    right = (C.c_int8*lb)(*[127-(i*29)%256 for i in range(lb)])
    result = (C.c_int32*(ly+4))(*([0x52525252]*(ly+4)))
    ref = type(result).from_buffer_copy(result)
    for i in range(m):
        for j in range(n):
            ref[at(y,i,j)] = sum(left[at(a,i,p)]*right[at(b,p,j)] for p in range(k))
    return left,right,result,ref,[la,lb,4*ly]


def build(out, images, clang):
    out.mkdir(parents=True,exist_ok=False)
    for i in (1,2):
        (out/f"q{i}.bin").write_bytes((images/f"q{i}.bin").read_bytes())
    pins = images_at(out)
    errors = negative(lambda src,shape: compile_source(src, shape, clang))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in (1,2):
            file = tmp/f"q{i}.bin"
            file.write_bytes((out/file.name).read_bytes())
        for i in (1,2):
            file = tmp/f"q{i}.bin"
            data = file.read_bytes()
            file.write_bytes(bytes([data[0]^1])+data[1:])
            try:
                images_at(tmp)
            except ValueError as err:
                errors.append(str(err))
            else:
                raise AssertionError("modified image accepted")
            file.write_bytes(data)
        def run(*args, src=None):
            subprocess.run(args,input=src,check=True,cwd=tmp,timeout=120)
        zig = Path(clang).resolve()
        assert zig.stem.lower()=="zig", "supply the full path to Zig 0.13.0"
        include = zig.parent/"lib/libc/include"
        base = [*driver(clang),"-target","wasm32-unknown-unknown","-O2","-c"]
        cc = [*base,"-std=c11","-ffreestanding","-Wall","-Wextra","-Werror",
              "-I",ROOT/"include","-I",ROOT/"tensor","-I",ROOT/"backends/kl1"]
        for kind in ["wasm-wasi-musl","generic-musl","wasm32-wasi-musl"]:
            cc.extend(["-isystem",include/kind])
        for i in (1,2):
            ll = arithmetic(i).replace("internal void @qproject",f"void @q{i}").encode()
            run(*base,"-Wno-override-module","-x","ir","-","-o",f"q{i}.o",src=ll)
        run(*cc,ROOT/"tensor/matmul_integer.c","-o","mm.o")
        run(*cc,HERE/"wasm_libc.c","-o","libc.o")
        for name,src,shape in CASES:
            d = out/name
            plan = lower(src,shape,images,d,clang)
            # WASM only supports the C calling convention. The work item
            # is unchanged, and get_global_id is supplied by control.c.
            oracle = subprocess.check_output([*base[:-1],*options(shape),"-S","-emit-llvm",
                                              "-","-o","-"],input=src,timeout=20)
            assert oracle.count(b"spir_kernel void @")==1
            oracle = oracle.replace(b"spir_kernel void @",b"void @")
            (d/"oracle.ll").write_bytes(oracle)
            run(*base,"-x","ir","-","-o","oracle.o",src=oracle)
            run(*cc,f"-DM={shape[0]}",f"-DN={shape[2]}","-DENTRY="+plan["entry"],
                HERE/"control.c","-o","control.o")
            run(*cc,"-Dwchar_t=__WCHAR_TYPE__",d/"bridge.c","-o","bridge.o")
            run(zig,"wasm-ld","--no-entry","--initial-memory=1048576","--export=oracle",
                "--export=reset","--export=count","--export=k2rt_opencl_affine",
                "oracle.o","q1.o","q2.o","mm.o","bridge.o","libc.o","control.o","-o",d/"host-wasm.bin")
            left,right,_,_,_ = fixture(name,shape)
            (d/"a.bin").write_bytes(bytes(left))
            (d/"b.bin").write_bytes(bytes(right))
            run("node",HERE/"wasm_check.js",d,"build")
            print("PASS",name,plan["graphs"],"graphs per route",flush=True)
    report = dict(mode="host only", images=pins, negative=errors, files=identities(out))
    (out/"controls.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())


def replay(out):
    report = json.loads((out/"controls.json").read_bytes())
    assert report["images"]==images_at(out) and len(report["negative"])==26
    assert report["files"]==identities(out)
    results = []
    for name,src,shape in CASES:
        d = out/name
        p = json.loads((d/"manifest.json").read_bytes())
        m,k,n = shape
        left,right,_,ref,lens = fixture(name,shape)
        assert (d/"a.bin").read_bytes()==bytes(left) and (d/"b.bin").read_bytes()==bytes(right)
        assert p["shape_mkn"]==list(shape) and p["source_sha256"]==digest(src)
        assert p["image_sha256"]==report["images"] and p["graphs"]==m*((n+31)//32)
        assert p["global_size"]==[n,m] and p["global_offset"]==[0,0]
        assert p["matmul_sha256"]==digest((ROOT/"tensor/matmul_integer.c").read_bytes())
        assert p["bridge_sha256"]==digest(bridge(p)) and p["spir64_sha256"]==digest((d/"kernel.ll").read_bytes())
        assert [p["layouts"][key]["min_bytes"] for key in "aby"]==lens
        for item in ("oracle","route0","route1"):
            assert (d/f"{item}.bin").read_bytes()==bytes(ref)
        results.append(dict(name=name,shape=shape,outputs=m*n,graphs_per_route=p["graphs"],
                            full_buffer_sha256=digest(bytes(ref))))
    return dict(mode="WASM host LLVM controls, no device",cases=results,source_shape_image_rejections=26,
                runtime_rejections=11*2*len(CASES),injected_failures=2*len(CASES))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--build",type=Path,metavar="KL1_IMAGES")
    ap.add_argument("--execute",action="store_true",help="rerun every saved WASM control with Node")
    ap.add_argument("--clang",default="clang")
    args=ap.parse_args()
    out=args.out.resolve()
    if args.build:
        build(out,args.build.resolve(),args.clang)
    summary=replay(out)
    if args.execute:
        for name,_,_ in CASES:
            subprocess.run(["node",HERE/"wasm_check.js",out/name],check=True,timeout=20)
    if args.build:
        (out/"replay.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
    else:
        assert json.loads((out/"replay.json").read_bytes())==json.loads(json.dumps(summary))
    print(json.dumps(summary))
