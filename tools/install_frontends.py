"""Attach prebuilt framework plugins to an installed native SDK, sharing its single Rust core."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from build_logical_card import digest,publish


def manifest(folder, file):
    entries={}
    for line in file.read_text(encoding="utf8").splitlines():
        expected,name=line.split("  ",1)
        rel=Path(name)
        if rel.is_absolute() or ".." in rel.parts or name in entries or len(expected)!=64:
            raise ValueError("invalid installation manifest")
        if digest(folder/rel)!=expected:raise ValueError("checksum mismatch in "+name)
        entries[name]=expected
    return entries


def install_graph_fixture(source,staged):
    if not all((staged/name).is_file() for name in
               ("k2rt_torch.so","frameworks/torch/check_resident.py")):
        raise ValueError("the graph tools require the matching PyTorch frontend")
    # Pre-migration Torch packages lack the shared input reader. Never
    # import an installed example or replace a different signed reader.
    fixture=Path("frameworks/torch/qwen_fixture.py")
    if (staged/fixture).exists():
        if digest(staged/fixture)!=digest(source/fixture):
            raise ValueError("mismatched graph fixture")
    else:
        shutil.copy2(source/fixture,staged/fixture)


def install_graph_tools(source,staged):
    """Install the actual selector, queue and source checks alongside the graph."""
    install_graph_fixture(source,staged)
    core=("auto_queue.py","resident_queue.py","chain.py","host_stream.py")
    graph=("run_auto.py","replica_calibration.py","run_replicas.py","verify_replicas.py","run_routes.py",
           "run_graph.py","verify_routes.py","verify.py","routes.py","resident.py","lower.py","account_graph.py",
           "portfolio_routes.py")
    for folder,files in (("runtime/scheduler",core),("compiler/platform",graph)):
        location=staged/folder;location.mkdir(parents=True)
        for name in files:shutil.copy2(source/folder/name,location/name)
    shutil.copy2(source/"compiler/portfolio.py",staged/"compiler/portfolio.py")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--torch",type=Path,help="verified PyTorch plugin directory containing SHA256SUMS")
    p.add_argument("--ort",type=Path,help="verified ORT release with adjacent release.sha256")
    p.add_argument("--ggml",type=Path,help="GGML bin directory with SHA256SUMS and its upstream license")
    p.add_argument("--graph-tools",action="store_true",help="install export, calibration and request-scheduling tools")
    p.add_argument("--packed-attention",type=Path,help="install an admitted packed Q8_0 application profile")
    p.add_argument("--sd-replicas",type=Path,help="install the matching XDNN-only two-request image example")
    p.add_argument("--iree-ffn",type=Path,help="install a VMFB and tensor HAL bound to this owner and worker")
    p.add_argument("--collectives",type=Path,help="install the explicitly selected, mock-tested FP32 SUM extension")
    a=p.parse_args()
    if not (a.torch or a.ort or a.ggml or a.graph_tools or a.packed_attention or a.sd_replicas or a.iree_ffn or a.collectives) or os.path.lexists(a.output):
        p.error("select an extension and a new destination")
    with tempfile.TemporaryDirectory(prefix="k2rt-frontends-") as tmp:
        staged=Path(tmp)/"install"
        original=manifest(a.native,a.native/"SHA256SUMS")
        staged.mkdir()
        for name in original:
            dst=staged/name;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(a.native/name,dst)
        plugins=[]
        def add(folder,index,names):
            for name in names:
                dst=staged/name
                if name not in index or dst.exists():raise ValueError("unexpected plugin file "+name)
                dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/name,dst)
        if a.torch:
            index=manifest(a.torch,a.torch/"SHA256SUMS")
            names=["libk2rt-kl1.so","k2rt_torch.so"]+[n for n in index if
                   n.startswith(("upstream/","examples/torch_mlp/","frameworks/torch/"))]
            add(a.torch,index,names);plugins+=names[:2]
        if a.graph_tools:
            source=Path(__file__).resolve().parents[1]
            install_graph_tools(source,staged)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
            subprocess.run([sys.executable,"-B",staged/"compiler/platform/run_auto.py","--help"],
                           cwd=staged,env=env,check=True,stdout=subprocess.DEVNULL)
        if a.ort:
            index=manifest(a.ort,a.ort.parent/"release.sha256")
            add(a.ort,index,["libk2rt-ort-card.so"]);plugins.append("libk2rt-ort-card.so")
        if a.packed_attention:
            import json
            profile=a.packed_attention
            identity=json.loads((profile/"profile.json").read_bytes())
            files={"pa-audit","libk2rt_pa.so","bonsai","verify_full.py","profile.py","full.h","README.md"}
            if set(identity["profile"])!=files or identity["k2rt"]!={"libk2rt.so":digest(staged/"libk2rt.so")}:
                raise ValueError("packed attention profile or owner mismatch")
            app=staged/"profiles/paged-q8"
            app.mkdir(parents=True)
            for name in sorted(files):
                if digest(profile/name)!=identity["profile"][name]:raise ValueError(name)
                shutil.copy2(profile/name,app/name)
            shutil.copy2(profile/"profile.json",app/"profile.json")
            (app/"pa-audit").chmod(0o755)
            (app/"bonsai").chmod(0o755)
            xre=next((Path(s) for s in os.environ.get("LD_LIBRARY_PATH","").split(os.pathsep)
                      if s and (Path(s)/"libxpurt.so.1").is_file()),None)
            if xre is None:raise ValueError("matching XRE path required for package load test")
            subprocess.run([sys.executable,"-B",app/"profile.py","check",staged,xre],check=True)
        if a.sd_replicas:
            folder=a.sd_replicas
            index=manifest(folder,folder/"SHA256SUMS")
            shared=("libk2rt.so","libk2rt_native_arena.so","libk2rt_pointwise.so")
            files={"k2rt-sd-unet","k2rt-sd-vae","run.py","prepare.py","pipeline.py","tokenizer.json",*shared}
            if "process_queue.py" in index:
                files.add("process_queue.py")
            if set(index)!=files or any(index[n]!=digest(staged/n) for n in shared):
                raise ValueError("SD1.5 replicas profile or owner mismatch")
            app=staged/"profiles/sd15-replicas"
            app.mkdir(parents=True)
            for name in sorted(files|{"SHA256SUMS"}):
                shutil.copy2(folder/name,app/name)
                if name.startswith("k2rt-sd-"):(app/name).chmod(0o755)
            shutil.copy2(Path(__file__).resolve().parents[1]/"models/sd15/replicas/README.md",app/"README.md")
            subprocess.run([sys.executable,"-B",app/"run.py","--help"],check=True,stdout=subprocess.DEVNULL)
        if a.iree_ffn:
            folder=a.iree_ffn
            index=manifest(folder,folder/"SHA256SUMS")
            shares=("libk2rt.so","libk2rt_tensor.so","k2rt-tensor-worker")
            if any(index.get(n)!=digest(staged/n) for n in shares):raise ValueError("IREE owner/worker mismatch")
            for name,expected in index.items():
                if name in shares or name=="window.sh":continue
                dst=staged/name
                if dst.exists():
                    if digest(dst)!=expected:raise ValueError("IREE shared dependency "+name)
                else:add(folder,index,[name])
            hal=staged/"libk2rt_iree_ffn.so"
            linkage=subprocess.check_output(["ldd","-r",hal],text=True,stderr=subprocess.STDOUT)
            if "undefined symbol" in linkage or "not found" in linkage:raise ValueError("IREE linkage")
            import ctypes
            library=ctypes.CDLL(str(hal))
            for name in ("ffn_open","ffn_submit","ffn_close"):getattr(library,name)
        headers=staged/"include"
        headers.mkdir(exist_ok=True)
        shutil.copy2(Path(__file__).resolve().parents[1]/"include/k2rt_native_wait.hpp",headers)
        if a.collectives:
            folder=a.collectives
            pins={"libk2rt_collective.so":"ee03ce6634ae8ec9a5f49d415fbf9b982ae050bdce9b91a0bec9ff46b22c6734",
                  "k2rt-collective-check":"017900de0a2d323bd8110e5f8d2c4e21d9b9d6f2e36cf9dfab9b6fe9493f7bbc",
                  "include/k2rt_collective.h":"e5923b019908cb546aee21f4f24f203aed841c780d2c99bba8b0c17580ec96a9"}
            for name,expected in pins.items():
                if digest(folder/name)!=expected:raise ValueError(name)
                dst=staged/name
                if dst.exists() and digest(dst)!=expected:raise ValueError("existing definition of "+name)
                shutil.copy2(folder/name,dst)
            (staged/"k2rt-collective-check").chmod(0o755)
            lib=staged/"libk2rt_collective.so"
            deps=subprocess.check_output(["ldd","-r",lib],text=True,stderr=subprocess.STDOUT)
            paths=[Path(s.split()[2]).resolve() for s in deps.splitlines() if s.lstrip().startswith("libk2rt_tensor.so =>")]
            if paths!=[(staged/"libk2rt_tensor.so").resolve()] or "undefined symbol" in deps or "not found" in deps:
                raise RuntimeError("collective owner dependency")
            import ctypes
            getattr(ctypes.CDLL(str(lib)),"k2rt_collective_get_api")
        if a.ggml:
            index=manifest(a.ggml,a.ggml/"SHA256SUMS")
            expected={"libggml.so.0","libggml-base.so.0","libggml-k2rt.so","ggml-k2rt-check","LICENSE"}
            if set(index)!=expected:raise ValueError("incomplete or unexpected GGML installation")
            gg=staged/"frameworks/ggml"
            gg.mkdir(parents=True,exist_ok=False)
            for name in expected:shutil.copy2(a.ggml/name,gg/name)
            loader=dict(os.environ,LD_LIBRARY_PATH=os.pathsep.join(
                        [str(gg),str(staged),os.environ.get("LD_LIBRARY_PATH","")]).rstrip(os.pathsep))
            for name in ("ggml-k2rt-check","libggml-k2rt.so"):
                deps=subprocess.check_output(["ldd","-r",gg/name],env=loader,text=True,stderr=subprocess.STDOUT)
                print(deps,flush=True)
                if "undefined symbol" in deps or "not found" in deps:raise RuntimeError(name)
                libraries={s.split()[0]:Path(s.split()[2]).resolve() for s in deps.splitlines() if " => /" in s}
                required={"libggml-base.so.0":gg/"libggml-base.so.0"}
                if name=="ggml-k2rt-check":required["libggml.so.0"]=gg/"libggml.so.0"
                else:required.update({"libk2rt.so":staged/"libk2rt.so","libk2rt_tensor.so":staged/"libk2rt_tensor.so"})
                if any(libraries.get(k)!=v.resolve() for k,v in required.items()):
                    raise RuntimeError("mixed GGML installation in "+name)
        for binary in plugins:
            deps=subprocess.check_output(["ldd","-r",staged/binary],text=True,stderr=subprocess.STDOUT)
            print(deps,flush=True)
            if "undefined symbol" in deps or "not found" in deps:raise RuntimeError(binary)
            paths=[Path(line.split("=>",1)[1].split()[0]).resolve() for line in deps.splitlines()
                   if line.lstrip().startswith("libk2rt.so =>")]
            if paths!=[(staged/"libk2rt.so").resolve()]:raise RuntimeError("mixed Rust core "+binary)
        if a.torch:
            # Register dispatcher kernels only. This never constructs a K200 tensor.
            subprocess.run([sys.executable,"-B","-c",
                "import sys,torch; torch.ops.load_library(sys.argv[1]); "
                "ops=('aten::mm','aten::add.Tensor','aten::silu','aten::_int_mm'); "
                "assert all(torch._C._dispatch_has_kernel_for_dispatch_key(op,'PrivateUse1') for op in ops)",
                str(staged/"k2rt_torch.so")],check=True)
        files=sorted(p for p in staged.rglob("*") if p.is_file())
        (staged/"SHA256SUMS").write_text("".join(f"{digest(f)}  {f.relative_to(staged)}\n" for f in files))
        publish(staged,a.output)
