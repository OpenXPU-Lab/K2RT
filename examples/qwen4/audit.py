"""CPU-only whole-model shadow audit on the pinned engine. Fresh cwd required."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from cpu import BIN, FIRST, GOLD, PROMPT, ROOT, parse, require


def verify(text, direct=False):
    events = []
    counts = Counter()
    pattern = re.compile(r"K2IQ name=blk\.(\d+)\.ffn_(gate|up|down)_exps.weight type=(\d+) "
                         r"tokens=(\d+) words=(\d+) unique=(\d+) shared=(\d+)(?: ns=(\d+))? ids=([0-9,]+)")
    for line in text.splitlines():
        if not line.startswith("K2IQ"):
            continue
        m = pattern.fullmatch(line)
        require(m, "bad audit record: " + line[:100])
        layer, op, dtype, tokens, words, unique, shared, ns, ids = m.groups()
        layer, dtype, tokens, words, unique, shared = map(int,(layer,dtype,tokens,words,unique,shared))
        require(0 <= layer < 40 and tokens in (1,13) and
                ((ns is None) if direct else (ns is not None and int(ns)>0)), "unexpected layer")
        types = (19,19,16) if layer < 24 else (29,29,16) if layer < 32 else (16,16,17)
        require(dtype == types[("gate","up","down").index(op)], "wrong expert type")
        route = list(map(int,ids.split(",")))
        hist = Counter(route)
        require(len(hist)==unique and len(route)==8*tokens and max(route)<256 and
                all(len(set(route[t:t+8]))==8 for t in range(0,len(route),8)) and
                shared==sum(n-n%2 for n in hist.values()), "route and sharing")
        require(words == len(route)*(2048 if op=="down" else 512), "projection words")
        counts[layer,op] += 1
        events.append(dict(layer=layer,op=op,type_id=dtype,tokens=tokens,words=words,shared=shared,
                           ns=ns,route=route))
    require(len(counts)==120 and set(counts.values())=={8}, "all 40 layers × 3 projections × 8 positions")
    summary = {}
    for layer in range(40):
        order = [13,1,1,1]*2 if layer < 39 else [1]*8
        groups = [[ev for ev in events if ev["layer"]==layer and ev["op"]==op] for op in ("gate","up","down")]
        for t,items in zip(order,zip(*groups)):
            require(all(x["tokens"]==t and x["route"]==items[0]["route"] for x in items),
                    "projection route or position")
    for dtype in (19,29,16,17):
        subset = [x for x in events if x["type_id"]==dtype]
        summary[dtype] = dict(calls=len(subset),words=sum(x["words"] for x in subset),
                              routed_rows=sum(x["tokens"]*8 for x in subset),
                              grouped_rows=sum(x["shared"] for x in subset))
    return summary


def run():
    here = Path(__file__).resolve().parent
    dso = here/"libk2rt_iq_grouped.so"
    require(sha256(dso.read_bytes()).hexdigest()=="82df98f185d05ede6135bb2b5d7173ac4ce88410800d8f69052fb266f9f86154",
            "wrong IQ DSO")
    src = (ROOT/"src/greedy-r3-integrated.cpp").read_bytes()
    require(sha256(src).hexdigest()=="e159aad8eccc9cdd1cc2009665f04128c22fe7349a7e274cc1ac382fd91f3d40",
            "harness mismatch")
    anchor = b"    cp.n_ctx = max_context;"
    require(src.count(anchor)==1,"runner anchor")
    base = Path("qwen").resolve()
    base.mkdir()
    (base/"audit.cpp").write_bytes(b'#include "audit.hpp"\n'+src.replace(anchor,
            anchor+b"\n    cp.cb_eval = iq_audit::check;"))
    env = dict(PATH="/usr/bin:/bin", HOME=str(base), LC_ALL="C", LD_LIBRARY_PATH=f"{BIN}:{here}")
    build = ["/usr/bin/g++","-std=c++17","-O3","-ffp-contract=off",f"-I{here}",f"-I{ROOT}/fork/include",
             f"-I{ROOT}/fork/ggml/include","audit.cpp",f"-L{here}",f"-L{BIN}","-lk2rt_iq_grouped",
             "-lllama","-lggml","-lggml-base","-lggml-cpu","-o","run-audit"]
    cmd = ["./run-audit",str(FIRST),PROMPT,"4","1","1","row"]
    (base/"args.json").write_text(json.dumps(dict(build=build,cmd=cmd,env=env,arm="D")))
    subprocess.run(build,cwd=base,env=env,check=True,timeout=45)
    with (base/"linkage").open("xb") as log:
        subprocess.run(["/usr/bin/ldd","-r","./run-audit"],cwd=base,env=env,stdout=log,
                       stderr=subprocess.STDOUT,check=True,timeout=15)
    with (base/"stdout").open("xb") as out, (base/"stderr").open("xb") as err:
        subprocess.run(cmd,env=env,cwd=base,stdout=out,stderr=err,timeout=240,check=True)
    err = (base/"stderr").read_text(errors="replace")
    require("QSYS_" not in err and "QW_IQ_" not in err, "unexpected acceleration route")
    summary = parse((base/"stdout").read_text(),err,4,True)
    summary.update(arm="D",capture=True,mode="CPU + K2RT IQ shadow comparison",audit=verify(err),
                   runner_sha256=sha256((base/"run-audit").read_bytes()).hexdigest())
    for i,digest in enumerate(GOLD):
        require(sha256((base/f"row.hot0.{i}.f32").read_bytes()).hexdigest()==digest,"full vocabulary")
    summary["hot_sha256"] = GOLD
    (base/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    run()
