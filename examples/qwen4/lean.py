"""Prepare a private demand-mapped full Qwen4 graph and execute one CPU observation."""
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys
from cpu import BIN, FIRST, EXPECTED, GOLD, PROMPT, ROOT, TOKENS, require

HERE = Path(__file__).resolve().parent
SRC = ROOT/"fork/src"
BUILD = ROOT/"build-cpu-01/src"
OBJ = BUILD/"CMakeFiles/llama.dir"
BASE = Path("qwen").resolve()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pinned(path, expected):
    require(digest(path)==expected,"input identity "+str(path))
    return path.read_text()


def prepare(env, observer):
    link = shlex.split(pinned(OBJ/"link.txt","8eed2fbeffcc9a28462e2ca84fcbce1dc668141cba002158e16fbcc810b470df"))
    flags = pinned(OBJ/"flags.make","c3063daf3416ef3504b15cb73bbff19ee6c07b827a34acf38f16c933204944a6")
    src = pinned(SRC/"llama-mmap.cpp","130601ff8c2b6e16668b70a1dca07cc09ae84328d91bbd5bd259aea5658103e7")
    app = pinned(ROOT/"src/greedy-r3-integrated.cpp","e159aad8eccc9cdd1cc2009665f04128c22fe7349a7e274cc1ac382fd91f3d40")
    steps = []
    def build(cmd):
        steps.append(cmd.copy())
        (BASE/"build.json").write_text(json.dumps(steps,indent=2))
        subprocess.run(cmd,cwd=BUILD,env=env,check=True,timeout=55)
    # Preserve the original objects, link order, and dependencies. No writes to BUILD.
    target = link.index("-o")+1
    require(link[target]=="../bin/libllama.so.0.8.0","build destination")
    link[target] = str(BASE/"original.so")
    build(link)
    require(digest(BASE/"original.so")=="d36b4c29afc948b4bab4bbacce301840c89393251b1b5b7c4eb96a7208f6dbfe",
            "original libllama reproduction")
    old = "if (numa) { prefetch = 0; }"
    require(src.count(old)>=1 and "flags |= MAP_POPULATE;" in src,"mmap site")
    src = src.replace(old,"prefetch = 0;",1).replace("POSIX_FADV_SEQUENTIAL","POSIX_FADV_RANDOM")
    (BASE/"llama-mmap.cpp").write_text(src)
    options = []
    for name in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS"):
        entry, = [s for s in flags.splitlines() if s.startswith(name+" =")]
        options.extend(shlex.split(entry.split("=",1)[1]))
    build(["/usr/bin/c++",*options,f"-I{SRC}","-c",str(BASE/"llama-mmap.cpp"),"-o",str(BASE/"lazy.o")])
    link[link.index("CMakeFiles/llama.dir/llama-mmap.cpp.o")] = str(BASE/"lazy.o")
    link[target] = str(BASE/"libllama.so.0")
    build(link)
    anchor = "    mp.n_gpu_layers = 0;"
    require(app.count(anchor)==1,"model parameters")
    app = app.replace(anchor,anchor+"""
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.load_mtp = false;
""")
    more = []
    if observer:
        require(digest(HERE/"libk2rt_iq_grouped.so")=="82df98f185d05ede6135bb2b5d7173ac4ce88410800d8f69052fb266f9f86154",
                "wrong IQ DSO")
        app = '#include "audit.hpp"\n'+app.replace("cp.n_ctx = max_context;",
            "cp.n_ctx = max_context;\n    cp.cb_eval = iq_audit::check;")
        more = [f"-L{HERE}","-lk2rt_iq_grouped"]
    (BASE/"main.cpp").write_text(app)
    exe = BASE/"greedy-common-lean"
    build(["/usr/bin/c++","-std=c++17","-O3","-ffp-contract=off",f"-I{HERE}",f"-I{ROOT}/fork/include",
           f"-I{ROOT}/fork/ggml/include",str(BASE/"main.cpp"),str(BASE/"libllama.so.0"),
           *more,f"-L{BIN}","-lggml","-lggml-base","-lggml-cpu","-o",str(exe)])
    linkage = subprocess.check_output(["/usr/bin/ldd","-r",str(exe)],cwd=BASE,env=env,
                                      stderr=subprocess.STDOUT,timeout=15).decode()
    (BASE/"linkage").write_text(linkage)
    require(f"libllama.so.0 => {BASE}/libllama.so.0" in linkage and "not found" not in linkage
            and "undefined symbol" not in linkage and "libk200_runtime" not in linkage,"wrong private loader")
    return exe


def verify(out, err, cap, diag):
    require("912 tensors" in err and "qwen4exp" in err and "CPU_Mapped" in err and
            "lazy read enabled" in err and "load_mode = mmap" in err and "repack tensor" not in err and
            "CPU_REPACK model buffer" not in err and "QSYS_" not in err and
            all(f"layer {i:3d} assigned to device CPU" in err for i in range(40)), "graph or placement")
    lines = out.splitlines()
    require([x for x in lines if x.startswith("PROMPT_IDS")] ==
            ["PROMPT_IDS "+" ".join(map(str,TOKENS))],"tokenization")
    setup, = (x for x in lines if x.startswith("SETUP "))
    info = dict(x.split("=") for x in setup.split()[1:])
    require(int(info["capture"])==diag,"capture mode")
    runs = []
    for idx,line in enumerate(lines):
        if not line.startswith("RUN "):
            continue
        r = dict((k,v if k=="arm" else float(v) if k.endswith("_ms") else int(v))
                 for k,v in (x.split("=") for x in line.split()[1:]))
        ids = list(map(int,lines[idx+1].split()[1:]))
        steps = list(map(float,lines[idx+2].split()[1:]))
        require(lines[idx+1].startswith("IDS ") and lines[idx+2].startswith("DECODE_STEPS_MS ") and
                r["prompt"]==13 and r["prefill_outputs"]==1 and r["eos"]==0 and r["emitted"]==cap
                and ids==EXPECTED[:cap] and len(steps)==r["decode_calls"]==cap-1,"output identity")
        require(all(0<t<float("inf") for t in steps) and abs(sum(steps)-r["decode_ms"]) < .0001 and
                0<r["prefill_ms"]<=r["first_logits_ms"]<=r["first_emit_ms"]<=
                r["total_ms"]-r["decode_ms"]+.0001<float("inf"),"timing consistency")
        r.update(ids=ids,steps_ms=steps)
        if not diag:
            r.update(content_per_s=cap*1000/r["total_ms"],decode_calls_per_s=len(steps)*1000/r["decode_ms"])
        runs.append(r)
    require([r["arm"] for r in runs]==["first","hot"],"request count")
    return dict(setup=info,prompt_ids=TOKENS,runs=runs)


def run(arm):
    require(arm in ("L","M","D","LT","MT"), "unknown lean mode")
    diag, pair = len(arm)==1, arm.startswith("M")
    cap = 4 if diag else 16
    BASE.mkdir()
    env = dict(PATH="/usr/bin:/bin", LC_ALL="C", HOME=str(BASE), LD_LIBRARY_PATH=f"{BASE}:{BIN}:{HERE}")
    exe = prepare(env,arm=="D")
    if pair:
        env["QW_IQ_PAIR"]="iq12"
        if diag:
            env.update(QW_IQ_PAIR_AUDIT="1",QW_IQ_HIST="1")
    cmd = [str(exe),str(FIRST),PROMPT,str(cap),"1","1","row" if diag else "-"]
    (BASE/"args.json").write_text(json.dumps(dict(cmd=cmd,env=env,arm=arm)))
    with (BASE/"stdout").open("xb") as out, (BASE/"stderr").open("xb") as err:
        subprocess.run(cmd,env=env,cwd=BASE,stdout=out,stderr=err,timeout=240,check=True)
    err = (BASE/"stderr").read_text(errors="replace")
    result = verify((BASE/"stdout").read_text(),err,cap,diag)
    require(("QW_IQ_PAIR_HIT " in err)==(pair and diag),"pair route")
    digests = []
    if diag:
        for i in range(cap):
            path=BASE/f"row.hot0.{i}.f32"
            require(path.stat().st_size==4*248320,"vocabulary size")
            digests.append(digest(path))
    if arm=="D":
        from audit import verify as check_iq
        result["audit"] = check_iq(err)
    result.update(arm=arm,capture=diag,mode="CPU demand mapped, no extra buffers",cpu_iq12=pair,
                  hot_sha256=digests,legacy_repack_match=(digests==GOLD if diag else None),
                  runner_sha256=digest(exe),libllama_sha256=digest(BASE/"libllama.so.0"))
    (BASE/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__":
    run(*sys.argv[1:])
