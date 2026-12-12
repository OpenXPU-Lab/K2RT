"""Clang OpenCL C 1.2 AST to an affine signed-byte GEMM and a KL1 C bridge."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/kl1"))
from pack import EXPECTED


def require(test, msg):
    if not test:
        raise ValueError(msg)


def child(n, kind, count, opcode=None):
    nodes = n.get("inner", [])
    require(n.get("kind") == kind and len(nodes) == count and
            (opcode is None or n.get("opcode") == opcode), "expected " + kind + " " + (opcode or ""))
    return nodes


def strip(n):
    while n.get("kind") in ("ImplicitCastExpr", "ParenExpr"):
        if "castKind" in n:
            require(n["castKind"] in ("LValueToRValue", "IntegralCast", "FunctionToPointerDecay"),
                    "unsupported implicit conversion")
        n, = child(n, n["kind"], 1)
    return n


def ref(n):
    n = strip(n)
    child(n, "DeclRefExpr", 0)
    return n["referencedDecl"]


def integer(n):
    n = strip(n)
    child(n, "IntegerLiteral", 0)
    require(n["type"]["qualType"] == "int", "expected signed int literal")
    return int(n["value"])


def local(n, typ):
    v, = child(n, "DeclStmt", 1)
    init, = child(v, "VarDecl", 1)
    require(v["type"]["qualType"] == "__private " + typ and not v.get("storageClass"),
            "invalid local type or storage")
    return v["id"], strip(init)


def affine(n, axes, limits):
    """Coefficients are [constant, row, reduction, column]. All terms are nonnegative."""
    n = strip(n)
    if n["kind"] == "IntegerLiteral":
        v = [integer(n), 0, 0, 0]
    elif n["kind"] == "DeclRefExpr":
        key = ref(n)["id"]
        require(key in axes, "index must refer to a work item or loop variable")
        v = [0] * 4
        v[axes[key]] = 1
    else:
        a, b = child(n, "BinaryOperator", 2)
        a, b = affine(a, axes, limits), affine(b, axes, limits)
        if n["opcode"] == "+":
            v = [x + y for x, y in zip(a, b)]
        else:
            require(n["opcode"] == "*" and not (any(a[1:]) and any(b[1:])),
                    "only addition and multiplication by constants are allowed")
            if any(b[1:]):
                a, b = b, a
            v = [x * b[0] for x in a]
    # Conservative even for size_t. Check every subtree including int products.
    require(max(v) <= 2147483647 and sum(x*y for x,y in zip(v,limits)) <= 2147483647,
            "index overflow")
    return v


def analyze(ast, shape):
    m, k, n = shape
    decls = [d for d in ast["inner"] if "offset" in d.get("loc", {})
             and "includedFrom" not in d["loc"] and not d.get("isImplicit")]
    require(len(decls) == 1, "one kernel required")
    fn = decls[0]
    a, b, c, body, attr = child(fn, "FunctionDecl", 5)
    child(attr, "OpenCLKernelAttr", 0)
    for v, t in zip((a, b, c), ["const __global char *__private"]*2 + ["__global int *__private"]):
        child(v, "ParmVarDecl", 0)
        require(v["type"]["qualType"] == t, "kernel parameter type or address space")
    id0, id1, acc, loop, store = child(body, "CompoundStmt", 5)
    axes = {}
    for decl in (id0, id1):
        key, call = local(decl, "size_t")
        f, dim = child(call, "CallExpr", 2)
        d = integer(dim)
        require(ref(f)["name"] == "get_global_id" and d in (0, 1), "global ID")
        axes[key] = (3, 1)[d]
    require(set(axes.values()) == {1, 3}, "duplicate dimension")
    total, start = local(acc, "int")
    init, empty, bound, step, update = child(loop, "ForStmt", 5)
    idx, begin = local(init, "int")
    axes[idx] = 2
    test, limit = child(bound, "BinaryOperator", 2, "<")
    inc, = child(step, "UnaryOperator", 1, "++")
    require(not empty and integer(start) == integer(begin) == 0 and
            ref(test)["id"] == ref(inc)["id"] == idx and integer(limit) == k, "loop or accumulator")
    if update["kind"] == "CompoundStmt":
        update, = child(update, "CompoundStmt", 1)
    dest, product = child(update, "CompoundAssignOperator", 2, "+=")
    factors = child(strip(product), "BinaryOperator", 2, "*")
    output, result = child(store, "BinaryOperator", 2, "=")
    require(ref(dest)["id"] == ref(result)["id"] == total, "accumulator identity")
    maps = {}
    for v in [*factors, output]:
        buf, sub = child(strip(v), "ArraySubscriptExpr", 2)
        maps[ref(buf)["id"]] = affine(sub, axes, (1,m-1,k-1,n-1))
    require(set(maps) == {a["id"], b["id"], c["id"]}, "one binding per buffer")
    require(ref(strip(output)["inner"][0])["id"] == c["id"], "destination binding")
    layouts = {}
    for key, arg, row, col, unused, width in (
            ("a",a,1,2,3,1), ("b",b,2,3,1,1), ("y",c,1,3,2,4)):
        v = maps[arg["id"]]
        r, s = v[row], v[col]
        rows, cols = shape[row-1], shape[col-1]
        require(v[unused] == 0 and ((s == 1 and r >= cols) or (r == 1 and s >= rows)),
                "layout must have one contiguous axis and disjoint rows or columns")
        layouts[key] = dict(offset=v[0], strides=[r,s],
                            min_bytes=width*(v[0]+(rows-1)*r+(cols-1)*s+1))
    return fn["name"], layouts


def driver(clang):
    if Path(clang).stem.lower() == "zig":
        return [clang, "clang", "-resource-dir", str(Path(clang).resolve().parent / "lib")]
    return [clang]


def options(shape):
    return ["-x","cl","-cl-std=CL1.2","-Werror"] + [f"-D{key}={v}" for key,v in zip("MKN",shape)]


def compile_source(src, shape, clang="clang"):
    m,k,n = shape
    require(all(type(v) is int and 1 <= v <= 2147483647 for v in shape) and k <= 64 and
            m*((n+31)//32) <= 4294967295, "shape or graph count")
    require(0 < len(src) <= 16384 and re.fullmatch(rb"[\x09\x0a\x0d\x20-\x7e]+", src)
            and not any(t in src for t in (b"#",b"%",b"?",b"\\",b"_Pragma",b"__attribute",b'"',b"'")),
            "directives, escapes and attributes are disabled")
    flags = [*options(shape), "-target", "spir64", "-O0"]
    def run(*extra):
        p = subprocess.run([*driver(clang), *flags, *extra, "-"], input=src, capture_output=True, timeout=20)
        require(p.returncode == 0, "OpenCL compilation failed " + p.stderr.decode(errors="replace")[:512])
        return p.stdout
    ast = json.loads(run("-Xclang", "-ast-dump=json", "-fsyntax-only"))
    entry, layouts = analyze(ast, shape)
    ir = run("-S", "-emit-llvm", "-o", "-")
    require(b"spir_kernel void @" + entry.encode() + b"(" in ir, "missing SPIR64 kernel")
    return dict(schema=1, language="OpenCL C 1.2", entry=entry, shape_mkn=list(shape),
                global_size=[n,m], global_offset=[0,0], layouts=layouts, options=flags,
                backend="k2rt_matmul_integer", graphs=m*((n+31)//32),
                source_sha256=sha256(src).hexdigest(), spir64_sha256=sha256(ir).hexdigest()), ir


def images_at(images):
    images_sha = [sha256((images/f"q{i}.bin").read_bytes()).hexdigest() for i in (1,2)]
    require(tuple(images_sha) == EXPECTED, "KL1 q1/q2 image identity mismatch")
    return images_sha


def bridge(plan):
    defs = dict(zip("MKN",plan["shape_mkn"]))
    for key, v in plan["layouts"].items():
        for suffix, value in zip(("OFF","RS","CS","MIN"), [v["offset"], *v["strides"], v["min_bytes"]]):
            defs[key.upper()+"_"+suffix] = value
    return "".join(f"#define CL_{key} {value}ULL\n" for key,value in defs.items()).encode() + \
        (HERE/"bridge.c.in").read_bytes()


def lower(src, shape, images, out, clang="clang"):
    pins = images_at(images)
    plan, ir = compile_source(src, shape, clang)
    code = bridge(plan)
    version = subprocess.check_output([*driver(clang),"--version"],timeout=10).decode().splitlines()[0]
    plan.update(compiler=version, image_sha256=pins, bridge_sha256=sha256(code).hexdigest(),
                matmul_sha256=sha256((ROOT/"tensor/matmul_integer.c").read_bytes()).hexdigest())
    out.mkdir(parents=True,exist_ok=False)
    (out/"kernel.ll").write_bytes(ir)
    (out/"bridge.c").write_bytes(code)
    (out/"manifest.json").write_bytes((json.dumps(plan,indent=2)+"\n").encode())
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shape", type=int, nargs=3, metavar=("M","K","N"), required=True)
    p.add_argument("--clang", default="clang")
    args = p.parse_args()
    with args.source.open("rb") as f:
        print(json.dumps(lower(f.read(16385),args.shape,args.images,args.out,args.clang)))
