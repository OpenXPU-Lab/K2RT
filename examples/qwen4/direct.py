"""Isolated graph integration. Use only through the verified CPU window.

G compares every projected float with the pinned vec_dot prior to graph
continuation. GT and RT are separate, uninstrumented active and control arms.
"""
from pathlib import Path
import json
import shlex
import subprocess
import sys

import audit
from lean import BASE, BIN, FIRST, HERE, PROMPT, ROOT, digest, pinned, prepare, require, verify

BUILD = ROOT/"build-cpu-01/ggml/src"
OBJ = BUILD/"CMakeFiles/ggml-cpu.dir"


def link_iq(env,exe):
    link = shlex.split(pinned(OBJ/"link.txt","3dd7439965efb6ffc651504182779c3b404727ed193a4c73d7dd22afe2419846"))
    flags = pinned(OBJ/"flags.make","0b58b4c259f794dafb9d7e942d424c70bc8f33432c8863e926f8031abd36c4ba")
    source = pinned(ROOT/"fork/ggml/src/ggml-cpu/ggml-cpu.c",
                    "625539311a6eccf19376aa7b3d2987ddcd6947c3980fe8ce2b16866544619987")
    require(digest(HERE/"libk2rt_iq_grouped.so")=="82df98f185d05ede6135bb2b5d7173ac4ce88410800d8f69052fb266f9f86154",
            "IQ identity")
    key = '    if (ith == 0 && ids->ne[1] > 1 && getenv("QW_IQ_HIST")) {'
    require(source.count(key)==1,"route point")
    source = '#include "iq_grouped.h"\n'+source.replace(key,'#include "route.inc"\n'+key)
    (BASE/"cpu.c").write_text(source)
    steps = []
    def build(args):
        steps.append(args.copy())
        (BASE/"cpu-build.json").write_text(json.dumps(steps,indent=2))
        subprocess.run(args,env=env,cwd=BUILD,timeout=60,check=True)
    target = link.index("-o")+1
    require(link[target]=="../../bin/libggml-cpu.so.0.28.0","CPU output path")
    link[target] = str(BASE/"original-cpu.so")
    build(link)
    require(digest(BASE/"original-cpu.so")=="1fa0091fad27823aa0d357d7a17b893f72110fdd39a1811a0a74ea073dd76e57",
            "original CPU reproduction")
    options = []
    for name in ("C_DEFINES","C_INCLUDES","C_FLAGS"):
        line, = [x for x in flags.splitlines() if x.startswith(name+" =")]
        options.extend(shlex.split(line.split("=",1)[1]))
    build(["/usr/bin/cc",*options,f"-I{HERE}","-c",str(BASE/"cpu.c"),"-o",str(BASE/"cpu.o")])
    link[link.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o")] = str(BASE/"cpu.o")
    link[target] = str(BASE/"libggml-cpu.so.0")
    build(link+[f"-L{HERE}","-lk2rt_iq_grouped"])
    deps = subprocess.check_output(["/usr/bin/ldd","-r",str(exe)],env=env,cwd=BASE,
                                   stderr=subprocess.STDOUT,timeout=20).decode()
    (BASE/"direct-linkage").write_text(deps)
    require(all(f"{name} => {directory}/{name}" in deps for name,directory in (
        ("libggml-cpu.so.0",BASE),("libllama.so.0",BASE),("libk2rt_iq_grouped.so",HERE))) and
        "undefined symbol" not in deps and "not found" not in deps and "libk200_runtime" not in deps,
        "IQ routing or CPU dependency")


def run(arm):
    require(arm in ("R","G","RT","GT"),"unknown execution mode")
    active = arm.startswith("G")
    diag = len(arm)==1
    cap = 4 if diag else 16
    BASE.mkdir()
    env = dict(PATH="/usr/bin:/bin", LC_ALL="C", HOME=str(BASE), LD_LIBRARY_PATH=f"{BASE}:{BIN}:{HERE}")
    exe = prepare(env,False)
    link_iq(env,exe)
    if active:
        env["K2RT_IQ_GRAPH"]="1"
        if diag:
            env["K2RT_IQ_AUDIT"]="1"
    cmd = [str(exe),str(FIRST),PROMPT,str(cap),"1","1","row" if diag else "-"]
    (BASE/"args.json").write_text(json.dumps(dict(cmd=cmd,env=env,arm=arm)))
    with (BASE/"stdout").open("xb") as out, (BASE/"stderr").open("xb") as err:
        subprocess.run(cmd,env=env,cwd=BASE,stdout=out,stderr=err,timeout=240,check=True)
    err = (BASE/"stderr").read_text(errors="replace")
    result = verify((BASE/"stdout").read_text(),err,cap,diag)
    require(("K2IQ " in err)==(active and diag) and "QW_IQ_" not in err,"IQ diagnostic mode")
    if active and diag:
        result["audit"]=audit.verify(err,direct=True)
    digests = []
    if diag:
        for i in range(cap):
            row=BASE/f"row.hot0.{i}.f32"
            require(row.stat().st_size==4*248320,"vocabulary size")
            digests.append(digest(row))
    result.update(arm=arm,capture=diag,mode="K2RT CPU IQ graph" if active else "CPU graph control",
                  hot_sha256=digests,runner_sha256=digest(exe),libllama_sha256=digest(BASE/"libllama.so.0"),
                  cpu_sha256=digest(BASE/"libggml-cpu.so.0"),iq_sha256=digest(HERE/"libk2rt_iq_grouped.so"))
    (BASE/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__":
    run(*sys.argv[1:])
