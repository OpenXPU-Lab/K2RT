#!/usr/bin/env python3
"""Check or execute an externally supervised, fixed PD0 application profile."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess

def require(test,what):
    if not test:raise ValueError(what)
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()
def prepare(profile,root,xre,cpu):
    cfg=json.loads((profile/"profile.json").read_bytes())
    slots={"profile":profile,"k2rt":root,"xre":xre}
    if cpu: slots["cpu"]=cpu
    libs={}
    for slot,directory in slots.items():
        require(directory.is_dir() and ":" not in str(directory) and
                not any(x.isspace() for x in str(directory)),"library directory")
        for name,pin in cfg[slot].items():
            p=directory/name
            require(p.is_file() and digest(p)==pin,"identity "+str(p))
            if ".so" in name:libs[name]=p.resolve()
    env={"PATH":"/usr/bin:/bin","LC_ALL":"C","OMP_NUM_THREADS":"2",
         "LD_LIBRARY_PATH":":".join(map(str,slots.values()))}
    exe=profile/("bonsai" if cpu else "pa-audit")
    text=subprocess.check_output(["/usr/bin/ldd","-r",str(exe)],env=env,stderr=subprocess.STDOUT).decode()
    require(not any(x in text for x in ("not found","undefined symbol","libxpuapi","ggml-k200")),"linkage")
    mappings={}
    for line in text.splitlines():
        if " => /" in line:
            key,value=line.strip().split(" => ",1)
            mappings[key]=Path(value.split()[0]).resolve()
    for name,p in libs.items():require(mappings.get(name)==p,"resolved dependency "+name)
    return cfg,exe,env
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","audit","run"])
    p.add_argument("k2rt",type=Path)
    p.add_argument("xre",type=Path)
    p.add_argument("--cpu",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--prompt",type=Path)
    a=p.parse_args()
    here=Path(__file__).resolve().parent
    require(a.action!="run" or (a.cpu and a.model and a.prompt),"missing CPU, model or prompt")
    require(a.action!="audit" or not a.cpu,"audit takes no CPU")
    cfg,exe,env=prepare(here,a.k2rt.resolve(),a.xre.resolve(),a.cpu.resolve() if a.cpu else None)
    if a.action=="check":
        print(json.dumps(dict(checked=str(exe),executed=False,env=env)))
    else:
        require(not any(Path.cwd().iterdir()),"empty private output directory required")
        os.umask(0o077)
        argv=[str(exe)]
        if a.action=="run":
            require(digest(a.model)==cfg["model"] and digest(a.prompt)==cfg["prompt"],"model or prompt")
            path=Path.cwd()/"outputs"
            path.mkdir()
            argv.extend([str(a.model.resolve()),str(a.prompt.resolve()),"16","4","512","8","8",str(path),"pa"])
        os.execve(exe,argv,env)
