# SPDX-License-Identifier: Apache-2.0
"""Pin the four cooperating ELF objects. Only inspect previously authorized local builds."""
import argparse, hashlib, json, os, re, shutil, subprocess
from pathlib import Path

GRAPH = "libggml-kunlun.so.0"
DENSE = "libk2rt_dense_q4.so"
COMMON = "libkunlunk200.so.0"
OWNER = "libk2rt.so"
PINS = {
    GRAPH: "8dc32efad94f13d304a4e063e0b3a9f663421ead5dfea720a7e876319eed036c",
    DENSE: "532fa8269821defdc2eb7c101179eeea5c5901a09d92c49149b885f2eae168b6",
    COMMON:"ce6c0fd003b37182a755651ec7e44dafb561cebb6e4682395e99f783f81dbfb2",
    OWNER: "0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f",
}
EXTRA = {
    "kunlun-kv-max-visible57.bin":"c92645e03d0c0c6d024153b24edb3d99b094a56c3908ab8f028fa4cddccaddb8",
    "kunlun-kv-max-visible57.entry":"b78156d9033843780ef797c3e6e0e28fd3171dbe292b3be7c35528582627d610",
}
FIXED = "e6904473a53d277df1418351da1363d99c61981d141d6ff72c8b1d90233d6eb7"

def need(b, msg):
    if not b:
        raise ValueError(msg)

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def images(directory, plus):
    found = {}
    for f in directory.iterdir():
        need(f.is_file() and not f.is_symlink(), "non-file in kernel directory")
        found[f.name] = digest(f)
    if plus:
        for name, val in EXTRA.items():
            need(found.pop(name, None) == val, name)
    lines = sorted(h+"  "+name+"\n" for name,h in found.items())
    need(len(lines)==374 and hashlib.sha256("".join(lines).encode()).hexdigest()==FIXED, "fixed image set")
    return 374+2*int(plus)

def key(name):
    for n in PINS:
        if name.startswith(n.split(".so")[0]+".so"):
            return n
    return None

def unique(directory):
    for n,h in PINS.items():
        need(not (directory/n).is_symlink() and digest(directory/n)==h, "unqualified "+n)
    for f in directory.iterdir():
        n=key(f.name)
        if n:
            need(f.resolve(strict=True)==directory/n, "duplicate library "+f.name)

def stage(directory, graph, common, owner):
    paths={GRAPH:graph/GRAPH,DENSE:graph/DENSE,COMMON:common/"libkunlunk200.so",OWNER:owner/OWNER}
    for n,f in paths.items():
        need(digest(f)==PINS[n],n)
    directory.mkdir(exist_ok=False)
    for n,f in paths.items():
        with (directory/n).open('xb') as dst, f.open('rb') as src:
            shutil.copyfileobj(src,dst)
    unique(directory)

def loaded(directory, lines):
    # Check executable mappings of the four library families including aliases.
    ids={}
    for n in PINS:
        st=(directory/n).stat()
        ids[(os.major(st.st_dev),os.minor(st.st_dev),st.st_ino)]=n
    seen=set()
    for line in lines:
        f=line.split(None,5)
        need(len(f)>=5,"bad maps")
        if len(f)!=6 or 'x' not in f[1] or not f[5].startswith('/'):
            continue
        path=f[5].rstrip('\n')
        obj=Path(path)
        n=key(obj.name)
        if not n:
            continue
        dev=tuple(int(v,16) for v in f[3].split(':'))
        need(n not in seen and ids.get(dev+(int(f[4]),))==n and
             obj.resolve(strict=True)==directory/n, "foreign/duplicate mapping "+path)
        seen.add(n)
    need(seen==set(PINS),"missing executable mapping")

def relocs(directory):
    need(not os.environ.get("LD_PRELOAD") and not os.environ.get("LD_AUDIT"),"loader override")
    env=dict(os.environ,LC_ALL="C")
    out=subprocess.check_output(["ldd","-r",str(directory/GRAPH)],env=env,
                                stderr=subprocess.STDOUT,text=True)
    need(not any(x in out for x in ("not found","undefined symbol","version information")), "relocations")
    got=set()
    for name,path in re.findall(r"^\s*(\S+)\s+=>\s+(.+?)\s+\(0x",out,re.M):
        n=key(name)
        if n:
            need(n not in got and name==n and Path(path).resolve(strict=True)==directory/n,
                 "loader collision "+path)
            got.add(n)
    need(got==set(PINS)-{GRAPH},"missing dependencies")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--stage",nargs=3,type=Path,metavar=("GRAPH_DIR","COMMON_DIR","OWNER_DIR"))
    p.add_argument("--ldd",action="store_true")
    p.add_argument("--maps",type=Path,help="maps captured locally after loading the graph")
    p.add_argument("--kernels",type=Path)
    p.add_argument("--visible",action="store_true")
    args=p.parse_args()
    root=args.directory.resolve()
    if args.stage:
        stage(root,*args.stage)
    unique(root)
    if args.ldd:
        relocs(root)
    if args.maps:
        loaded(root,args.maps.read_text().splitlines())
    need(not args.visible or args.kernels,"missing image directory")
    count=images(args.kernels,args.visible) if args.kernels else None
    print(json.dumps(dict(pins=PINS,relocations=args.ldd,maps=bool(args.maps),files=count)))
