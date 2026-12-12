#!/usr/bin/env python3
"""Offline boundary checks for the v0.4 compiler, provider and device paths."""

import argparse
import ast
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import sys


SOURCE = Path(__file__).resolve().parents[2]
LEGACY = {
    "backends/kl1/v03/archived_owner.c": "2961457530a0a668ac9e7d4d9149ce05eff83118d38de3501becee609d2621c8",
    "backends/kl1/v03/archived_owner.h": "809dee272a90e7cf532ba78d280f106c8a77904145c3dc6857c80bab978ae207",
    "backends/kl1/v03/archived_xre.h": "47c254b8ff7ad33f970189e9146116fa5f468511228b49c8a1e08d8a4a873ff5",
    "backends/kl1/v03/v03.h": "ec560409a969d22c4e12cde7f140e35716356a3fb4793b900d3beb990c3e1dd5",
    "backends/kl1/v03/plan.c": "2e0d618c733bd01dfabb3baf56ef4902ba7542fa3f26b2ca846fb170818bfcd8",
    "backends/kl1/v03/images.h": "a89a30443bd7e45fc7ccc549136f75a0a0f2e4f7e550601361f45f9468689fab",
    "backends/kl1/v03/native.py": "8123075577b68fd8bdd6aa201084cff281bc01ad2d573554db3c1c48c02e87df",
    "compiler/v03/lower.py": "a53e27b440a2f7da5ff616c916b38fbab5e6da31044a569f14cea7d3ae821ec6",
    "compiler/v03/compile_model.py": "0a98392735d89ba84258307aad78b72ffe9c6de2338b018c5aabcd8f70866e0f",
    "tensor/kl1_quant/contract.h": "c90ce561a6eb15e98fee0fe4258c299a366d3331fcf2b708d224f80087f71d11",
}
ALLOWED_LEGACY_EDGES = {
    ("backends/kl1/v04/provider.c", "backends/kl1/v03/archived_owner.h"),
    ("backends/kl1/v04/check-sdk.sh", "backends/kl1/v03/archived_owner.c"),
    ("backends/kl1/v03/archived_owner.c", "backends/kl1/v03/archived_owner.h"),
    ("backends/kl1/v03/archived_owner.h", "backends/kl1/v03/archived_xre.h"),
    ("backends/kl1/v03/archived_xre.h", "backends/kl1/v03/v03.h"),
    ("tensor/kl1_projection_simd/projection.xpu", "tensor/kl1_quant/contract.h"),
    ("tensor/kl1_projection_simd/build.sh", "tensor/kl1_quant/contract.h"),
    ("tensor/kl1_projection_simd_v2/projection.xpu", "tensor/kl1_quant/contract.h"),
    ("tensor/kl1_projection_simd_v2/build.sh", "tensor/kl1_quant/contract.h"),
}
ROOTS = ("compiler/v04", "backends/kl1/v04", "runtime/transport/v04", "tensor/kl1_projection_simd",
         "tensor/kl1_projection_simd_v2")
APP_HELPERS = tuple(f"examples/kl1_v04/{name}.py" for name in ("native", "harness", "barrier"))
SOURCE_SUFFIXES = {".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".xpu", ".sh", ".rs", ".map", ".toml"}
HOST_FIXTURES = {"host_check.py", "host_xre.c", "host-check.sh", "host_peer.py", "review.py"}
NAMED = re.compile(r"minicpm|bonsai|qwen|stable[_./-]?diffusion|sd[_./-]?1[._-]?5|llama[_./-]|\.gguf\b", re.I)
PINNED_SHAPE = re.compile(r"\b(?:130560|130_560)\b|\b(?:hidden|layers?|vocab|heads?|max_tokens|max_rows|max_cols)\b"
                          r"[^\n;]{0,36}\b(?:6144|2048|42|28)\b", re.I)
FILE_REFERENCE = re.compile(r"(?:\.\./)+(?:v03|kl1_quant)/[a-z_0-9]+\.[a-z]+|\btensor/kl1_quant/contract\.h")
LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def python_imports(tree, name):
    package = name.rsplit("/", 1)[0].replace("/", ".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((item.name, node.lineno) for item in node.names)
        if isinstance(node, ast.ImportFrom):
            prefix = node.module or ""
            if node.level:
                prefix = importlib.util.resolve_name("."*node.level + prefix, package)
            yield from ((f"{prefix}.{item.name}", node.lineno) for item in node.names)


def python_policy(name, text):
    tree = ast.parse(text, filename=name)
    edges = list(python_imports(tree, name))
    errors = []
    for target, line in edges:
        root = target.split(".",1)[0]
        shared_helper = name in APP_HELPERS and target.startswith("examples.kl1_v04.native.")
        local = shared_helper or target.startswith(("compiler.v04.", "tensor.kl1_projection_simd."))
        numpy = root == "numpy" and name in ("compiler/v04/q8_panel.py", "compiler/v04/q8_simd_v2.py",
                                              "tensor/kl1_projection_simd/reference.py")
        if not (root in sys.stdlib_module_names or local or numpy):
            errors.append(f"{name}:{line} unexpected import {target}")
        if NAMED.search(target) or (not shared_helper and target.startswith(("examples.", "compiler.v03.", "backends.kl1.v03."))):
            errors.append(f"{name}:{line} workload or old model compiler import {target}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id in {"__import__","exec","eval"}) or (
                    isinstance(fn, ast.Attribute) and fn.attr in {"import_module", "spec_from_file_location"}):
                errors.append(f"{name}:{node.lineno} dynamic module or code load requires boundary review")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and NAMED.search(node.value):
            errors.append(f"{name}:{node.lineno} named workload literal")
    for lineno,line in enumerate(text.splitlines(),1):
        if not line.lstrip().startswith("#") and PINNED_SHAPE.search(line):
            errors.append(f"{name}:{lineno} known fixture dimensions in a shared module")
    return edges, errors


def native_policy(name, text):
    if PurePosixPath(name).suffix == ".sh":
        source = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    else:
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    if name in LEGACY:
        return []
    violations = [part for part, regex in (("named workload",NAMED), ("known fixture dimensions",PINNED_SHAPE),
                  ("application source path",re.compile(r"(?:^|[/\s\"])(?:examples|frameworks)/")),
                  ("legacy executor call",re.compile(r"\bk2rt_v03_(?:plan|submit|take_domain|bind|session_create)"))) if regex.search(source)]
    if name.startswith("tensor/kl1_projection_simd_v2/") and re.search(
            r"\b(?:max_rows|max_cols|max_tokens|valid_projection|valid_width)\b|\busing\s+namespace\s+k2rt_quant\b", source):
        violations.append("use of the legacy projection geometry instead of the format helpers")
    return [f"{name}: {what} in shared source/build" for what in violations]


def is_case(path):
    return path.name in HOST_FIXTURES or path.name.startswith("test_")


def static_boundary(source, baseline):
    pins, seen, exceptions, checked, issues = {}, set(), set(), {}, []
    for relative, pin in LEGACY.items():
        p = source / relative
        actual = sha256(p.read_bytes()).hexdigest()
        if actual != pin or (baseline and (baseline/relative).read_bytes() != p.read_bytes()):
            issues.append(f"{relative}: archived legacy bytes changed")
        pins[relative] = actual

    def edge(origin, relative):
        if relative in LEGACY:
            if (origin,relative) not in ALLOWED_LEGACY_EDGES:
                issues.append(f"{origin}: new legacy/model dependency {relative}")
            else:
                exceptions.add((origin,relative))
        if relative.startswith(("examples/","frameworks/","compiler/v03/")):
            issues.append(f"{origin}: forbidden workload/evaluator source {relative}")
        if relative.startswith("backends/kl1/v03/") and relative not in LEGACY:
            issues.append(f"{origin}: unreviewed legacy dependency {relative}")

    def visit(relative):
        if relative in seen:
            return
        seen.add(relative)
        p = source / relative
        payload = p.read_bytes()
        text = payload.decode("utf-8")
        checked[relative] = sha256(payload).hexdigest()
        if p.suffix == ".py":
            _, failures = python_policy(relative, text)
            issues.extend(failures)
            return
        issues.extend(native_policy(relative,text))
        for target in set(LOCAL_INCLUDE.findall(text) + FILE_REFERENCE.findall(text)):
            resolved = next((item.resolve() for item in (p.parent/target,source/target,source/"include"/target)
                             if item.is_file()), None)
            if resolved is None:
                if not target.startswith("xpu/") and (relative,target) != ("tensor/kl1_projection_simd/projection.xpu","host.h"):
                    issues.append(f"{relative}: unresolved local source {target}")
                continue
            if not resolved.is_relative_to(source):
                issues.append(f"{relative}: local source escapes tree {target}")
                continue
            dest = resolved.relative_to(source).as_posix()
            edge(relative,dest)
            if dest.startswith(("examples/","frameworks/","compiler/v03/")):
                continue
            visit(dest)

    for root in ROOTS:
        for p in sorted((source/root).rglob("*")):
            if p.is_file() and p.suffix in SOURCE_SUFFIXES and not is_case(p):
                visit(p.relative_to(source).as_posix())
    for relative in APP_HELPERS:
        visit(relative)
    return checked, pins, sorted(exceptions), issues


def controls(source):
    sys.path.insert(0,str(source))
    from compiler.v04.commands import BUFFER, U32, Copy, Kernel, Launch, Operation, Signature, View, Wait, lower
    from compiler.v04.q8_panel import PanelShape, rewrite
    from compiler.v04.tiling import tile_terminal
    from compiler.v04 import q8_simd_v2 as simd_v2

    sig = Signature("measure_span", ("f32", "u32"), ("dense", "scalar"))
    fast = Kernel(sig,"wide_isa",(BUFFER,U32),4,16,frozenset({"lanes8"}),lambda a:(a[0]*4,),cost=2)
    generic = replace(fast,symbol="baseline_isa",capabilities=frozenset(),cost=9)
    wrong_layout = replace(fast,signature=replace(sig,layout=("strided", "scalar")),cost=0)
    registry = [wrong_layout, fast, generic]
    cases = []
    for width in (17, 513, 3072, 4352, 8192, 131072):
        length = width*4
        a,b = View(0,0,64,length),View(1,0,0,length)
        caps = {(0,0):64+length,(1,0):length}
        one,two = Operation(0,sig,(a,width)), Operation(1,sig,(b,width))
        plan = lower((one,Copy(a,b),two),registry,caps,{0:frozenset(),1:frozenset({"lanes8"})})
        require(plan == (Launch(0,generic,one.arguments),Wait(0),Copy(a,b),Launch(1,fast,two.arguments),Wait(1)),
                f"opaque input size or capability altered lowering: {width}")
        for op in (replace(one,arguments=(a,width+1)),replace(one,arguments=(b,width))):
            try:
                lower((op,),registry,caps,{})
            except ValueError:
                pass
            else:
                raise ValueError("compiler accepted a changed span or foreign view")
        cases.append(width)

    projection = Signature("affine_project",("q8_0","f32","f32"),("row-block32","dense","dense"))
    panel = replace(projection,layout=("panel32x128","dense","dense"))
    nc,kc,t = 96,256,5
    weights = View(0,0,0,nc*kc//32*34)
    x,y = View(0,1,0,t*kc*4), View(0,2,0,t*nc*4)
    op = Operation(0,projection,(weights,x,y,nc,kc,t))
    capacities = {(v.owner,v.allocation):v.size for v in (weights,x,y)}
    operations,newcapacities,packings = rewrite(((op,), (op,)),capacities,projection,panel,
                                                lambda index:index == 0,lambda args:args[-2]%128==0)
    require(len(packings)==1 and packings[0].shape==PanelShape(nc,kc) and packings[0].source!=packings[0].destination and
            operations[0][0].signature==panel and operations[1][0]==op and len(newcapacities)==4,
            "opaque non-fixture panel geometry or raw representation changed")
    tiled,layout = tile_terminal((op,),y,max_outputs=64,group_outputs=32,block_columns=32,block_bytes=34,element_bytes=4)
    require([tile.columns for tile in layout]==[64,32] and sum(tile.size for tile in layout)==y.size and
            tiled[1].arguments[0].offset==64*kc//32*34 and tiled[1].arguments[2].offset==64*t*4,
            "opaque non-fixture output materialization changed")

    v2 = []
    for n,k,t,budget in ((131072,128,1,16384*128),(96,6272,49,64*13*6272),(96,6272,33,96*32*6272)):
        lengths = simd_v2.spans(n,k,t,n)
        w,x,y = (View(0,i,0,size) for i,size in enumerate(lengths))
        proj = Operation(0,simd_v2.PANEL,(w,x,y,n,k,t))
        ops = simd_v2.specialize_projection(proj,budget)
        plan = lower(ops,simd_v2.KERNELS,{(v.owner,v.allocation):v.size for v in (w,x,y)},
                     {0:simd_v2.FEATURES})
        require(len(plan)==len(ops)+1 and plan[-1]==Wait(0),"v2 launch or owner wait coverage")
        rows = [[] for _ in range(t)]
        for item in ops:
            ww,xx,yy,nn,kk,tt,pitch = item.arguments
            outrow, column = divmod(yy.offset//4,n)
            require(pitch==n and kk==k and 1<=tt<=32 and nn*kk*tt<=budget and xx.offset==outrow*k*4 and
                    ww.offset==column*(k//32)*34 and (ww.size,xx.size,yy.size)==simd_v2.spans(nn,kk,tt,pitch),
                    "v2 physical offsets, token tile or term budget changed")
            for row in rows[outrow:outrow+tt]:
                row.append((column,column+nn))
        for row in rows:
            row.sort()
            require(row[0][0]==0 and row[-1][1]==n and all(a[1]==b[0] for a,b in zip(row,row[1:])),
                    "v2 strided output has holes or overlapping stores")
        v2.append({"shape":[n,k,t],"selected_launches":len(ops),"max_terms":budget})
    for args in ((64,128,2,32),(64,130,2,64),(1<<30,128,2,1<<30)):
        try:
            simd_v2.spans(*args)
        except ValueError:
            pass
        else:
            raise ValueError("v2 accepted invalid layout or a pointer span beyond the aperture")

    negatives = {
        "direct_model_import": python_policy("compiler/v04/commands.py","from examples.minicpm.run import run\n")[1],
        "old_compiler_import": python_policy("compiler/v04/commands.py","from compiler.v03.lower import compile\n")[1],
        "dynamic_model_import": python_policy("compiler/v04/commands.py","module=__import__(scope)\n")[1],
        "vocabulary_shape_guard": python_policy("compiler/v04/commands.py","max_rows = 130560\n")[1],
        "native_model_branch": native_policy("backends/kl1/v04/provider.c",'if (!strcmp(id,"Bonsai")) run();'),
        "linked_legacy_executor": native_policy("backends/kl1/v04/provider.c","k2rt_v03_plan_check(...);"),
        "build_application_source": native_policy("backends/kl1/v04/build.sh",'cc "$root/examples/foo/app.c";'),
        "helper_back_edge_to_workload": python_policy("examples/kl1_v04/harness.py","from .archives import CATALOG\n")[1],
        "v2_reintroduces_legacy_shape": native_policy("tensor/kl1_projection_simd_v2/projection.xpu",
                                                       "if (!k2rt_quant::valid_projection(rows, columns)) return;"),
    }
    require(all(negatives.values()), "isolation checker accepted an injected dependency or fixture branch")
    require(not native_policy("backends/kl1/v04/provider.c","xpu_device_get_attr(&model, XPUATTR_MODEL, ordinal);"),
            "hardware model attribute is not an application model")
    return {"independent_arbitrary_buffer_widths":cases,"rejected_foreign_view_and_larger_span":len(cases)*2,
            "panel_shape":[nc,kc,t],"tiled_outputs":[64,32],"in_memory_mutation_rejections":list(negatives),
            "v2_shape_lowers_outside_old_profile":v2,"v2_bad_strides_or_extents_rejected":3,
            "runs_device_kernels":False,"numpy_panel_bytes_exercised":False}


def application_boundary(source):
    from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View

    relative = "examples/kl1_v04/native.py"
    spec = importlib.util.spec_from_file_location("isolation_native_fixture", source/relative)
    require(spec is not None and spec.loader is not None, "native wrapper source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mock = module.Native.__new__(module.Native)
    mock.session = module.Handle()
    mock.kernels, mock.buffers, mock.launches = {}, {}, {}
    registered, validates, failed = [], [], []

    def record(operation,*args):
        if operation == "open":
            args[-1]._obj.value = 500
        elif operation == "bind":
            image = args[2]._obj
            if image.symbol == b"retry_image" and not failed:
                failed.append(operation)
                raise module.NativeError(operation,-1)
            registered.append((args[1],image.symbol.decode(),image.sha256.decode()))
            args[-1]._obj.value = len(registered)
        else:
            require(operation=="validate_launch","offline registration probe")
            validates.append((args[1],args[2]))

    def rejects(fn, message):
        try:
            fn()
        except ValueError as exc:
            require(message in str(exc),"wrong bind or launch failure")
        else:
            raise ValueError("conflicting binding or launch was accepted")

    mock.call = record
    first = Kernel(Signature("synthetic",("f32",),("dense",)),"same_name",(BUFFER,),4,16,frozenset(),lambda a:(4,))
    a,b = (sha256(item).hexdigest() for item in (b"image-a",b"image-b"))
    original = {"sha256":a,"pc":0}
    mock.bind(0,first,original,b"image-a")
    mock.bind(0,replace(first),dict(original),b"image-a")
    require(registered == [(0,first.symbol,a)],"identical bind does not reuse the genuine registration")
    rejects(lambda:mock.bind(0,first,original,b"image-b"),"payload SHA-256")
    rejects(lambda:mock.bind(0,first,{"sha256":b,"pc":0},b"image-b"),"conflicting image binding")
    rejects(lambda:mock.bind(0,first,{"sha256":a,"pc":4},b"image-a"),"conflicting image binding")
    for difference in ({"cluster_count":2},{"core_count":8},{"kinds":(U32,)}):
        candidate = replace(first,**difference)
        rejects(lambda:mock.bind(0,candidate,original,b"image-a"),"conflicting image binding")
        rejects(lambda:mock.prevalidate((Launch(0,candidate,(View(0,1,0,4),)),)),"launch ABI differs")
    require(len(registered)==1 and not validates,"conflict reached the provider substitute")
    mock.bind(1,first,{"sha256":b,"pc":0},b"image-b")
    require(registered[-1]==(1,first.symbol,b),"same symbol in another PD needs a separate registration")
    mock.buffers[0,1] = 10
    good = Launch(0,first,(View(0,1,0,4),))
    mock.prevalidate((good,))
    mock.prevalidate((good,))
    require(validates==[(0,1)],"valid launch uses the original cached handle")
    retry = replace(first,symbol="retry_image")
    try:
        mock.bind(0,retry,original,b"image-a")
    except module.NativeError:
        pass
    else:
        raise ValueError("test provider failure did not occur")
    require((0,retry.symbol) not in mock.kernels,"failed registration entered the image map")
    mock.bind(0,retry,original,b"image-a")
    mock.open([{"pd":0,"ordinal":0,"generation":7,"pci":256,"model":0}])
    require(not (mock.kernels or mock.buffers or mock.launches),"successful fresh session inherited stale cache")
    mock.bind(0,first,{"sha256":b,"pc":0},b"image-b")
    require(registered[-1]==(0,first.symbol,b),"new session did not register the new identity")

    cross = {}
    for name in ("qwen_iq.py","projection_simd.py","run.py","native.py","harness.py"):
        rel = "examples/kl1_v04/"+name
        tree = ast.parse((source/rel).read_text(encoding="utf-8"),filename=rel)
        cross[rel] = {"sha256":sha256((source/rel).read_bytes()).hexdigest(),
                      "imports": [{"target":target,"line":line} for target,line in python_imports(tree,rel)]}
    qwen_edges = cross["examples/kl1_v04/qwen_iq.py"]["imports"]
    qwen_workload = [i for i in qwen_edges if i["target"].startswith(("examples.kl1_v04.run", "examples.kl1_v04.archives",
                                                                      "examples.kl1_v04.workers"))]
    require(not qwen_workload,"Qwen app depends on a different named workload instead of the audited harness")
    return {"application_imports":cross,"Qwen_direct_MiniCPM_imports":qwen_workload,"same_symbol_two_digests":{
        "first_digest":a,"second_digest":b,"mock_registrations":registered,
        "conflicting_bind_rejected":["changed payload","changed digest","entry PC","clusters","cores","argument kinds"],
        "conflicting_launch_abi_rejected":True,"identical_bind_idempotent":True,"different_owner_independent":True,
        "failed_bind_retry_passed":True,"fresh_session_owns_fresh_bindings":True,"SDK_or_device_calls":0}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--baseline-source",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    baseline = args.baseline_source.resolve() if args.baseline_source else None
    paths,pins,edges,issues = static_boundary(source,baseline)
    tests = applications = None
    if not issues:
        tests = controls(source)
        applications = application_boundary(source)
    result = {"classification":"static scoped dependency audit and CPU-only abstract lowering",
              "checked_files_sha256":paths,"preserved_legacy_files_sha256":pins,"explicit_inherited_edges":edges,
              "new_shared_boundary_violations":issues,"generic_regression_passed":not issues,
              "controls":tests,"application_boundary":applications,"runtime_equivalence_proven":False}
    text = json.dumps(result,indent=2,ensure_ascii=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf-8") as out:
            out.write(text)
        print(f"Checked {len(paths)} shared and transitive source files. Boundary violations: {len(issues)}.")
        for issue in issues:
            print(issue,file=sys.stderr)
    else:
        print(text,end="")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
