"""Compile a trusted Triton JIT function to TTIR and specialize a checked KL1 binding."""
import argparse
from hashlib import sha256
import json
import linecache
from pathlib import Path
import re
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton._C.libtriton import ir

# The exemplar is also a common user input. Changing it in place must not
# turn that input into its own semantic reference. Never import by module
# name, trust a pre-existing sys.modules entry or execute cached bytecode.
REFERENCE_SHA256 = "e44a2dcf8f0d436a21cee6378fd437b76189b76f8304f8c603ea833fbafc1d53"


def load_source(path, source, module, name):
    # Triton's JIT inspects source via linecache. Seed it with the checked
    # bytes so inspect and exec see the same function even with a stale cache.
    lines = source.decode("utf-8").splitlines(keepends=True)
    linecache.cache[str(path)] = (len(source), None, lines, str(path))
    namespace = {"__name__": module, "__file__": str(path)}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[name]


def load_reference():
    path = Path(__file__).resolve().with_name("projection.py")
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != REFERENCE_SHA256:
        raise ValueError("untrusted Triton projection reference")
    return load_source(path, source, "_k2rt_checked_projection", "projection")


projection = load_reference()


def ttir(fn,k,n):
    # This target only supplies the Python frontend's options and builtins.
    # No target code or GPU driver is created.
    backend=make_backend(GPUTarget("cuda",80,32))
    opts=backend.parse_options({})
    context=ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    src=ASTSource(fn,signature={name:t for name,t in zip(fn.arg_names,("*i8","*i8","*i32","constexpr","constexpr"))},
                  constexprs={(3,):k,(4,):n})
    module=src.make_ir(opts,backend.get_codegen_implementation(opts),backend.get_module_map(),context)
    module=backend.make_ttir(module,{},opts)
    if not module.verify(): raise ValueError("invalid TTIR")
    return str(module)


def canonical(text, symbol):
    # Only compiler-produced debug location aliases and the exported symbol
    # are immaterial. Everything else, including every load/reduce/store,
    # address calculation, attribute and type participates in the comparison.
    lines=[line for line in text.splitlines() if not re.fullmatch(r'#loc\w* = loc\(.+\)',line)]
    body="\n".join(lines)
    body=re.sub(r" loc\(#loc\w*\)", "",body)
    body=re.sub(r' loc\("(?:[^"\\]|\\.)*":\d+:\d+\)',"",body)
    body=re.sub(r" loc\(callsite\(#loc\w* at #loc\w*\)\)","",body)
    name_pattern=r"(tt\.func public @)"+re.escape(symbol)+r"(?=\()"
    body, count=re.subn(name_pattern,r"\1projection",body)
    if count != 1: raise ValueError("one public entry required")
    return body.strip()


def compile_kernel(fn,m,k,n):
    if triton.__version__!="3.3.1": raise ValueError("supported Triton version is 3.3.1")
    if not (all(type(x) is int for x in (m,k,n)) and
            1<=m and k in (1,2,4,8,16,32,64) and 1<=n and m*k<2**31 and
            k*n<2**31 and m*n<2**31 and m*((n+31)//32)<=2**32-1):
        raise ValueError("unsupported static shape or i32 offset")
    if len(fn.arg_names)!=5: raise ValueError("signature requires 3 pointers and 2 constexprs")
    trusted=load_reference()
    ref=canonical(ttir(trusted,k,n),trusted.__name__)
    actual=ttir(fn,k,n)
    if canonical(actual,fn.__name__)!=ref: raise ValueError("unrecognized TTIR computation")
    c=f'''#include "matmul_integer.h"
int32_t k2rt_triton_run(int32_t route, const int8_t *a, uint64_t an,
    const int8_t *b, uint64_t bn, int32_t *y, uint64_t yn, uint32_t *completed) {{
    return k2rt_matmul_integer(route,{m},{k},{n},K2RT_I8,a,an,0,K2RT_I8,b,bn,0,y,yn,completed);
}}
'''
    return actual,c,{"grid":[m,n,1],"k":k,"signed_i8":True,"output":"int32",
                      "canonical_ttir_sha256":sha256(ref.encode()).hexdigest()}


def load_fn(file,name):
    path=Path(file).resolve(strict=True)
    return load_source(path,path.read_bytes(),"k2rt_input_program",name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("entry")
    for dim in "mkn": p.add_argument(dim,type=int)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    text,source,manifest=compile_kernel(load_fn(args.source,args.entry),args.m,args.k,args.n)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,data in [("kernel.ttir",text),("entry.c",source),("binding.json",json.dumps(manifest,indent=2))]:
        (args.out/name).write_text(data+"\n",encoding="utf-8")
