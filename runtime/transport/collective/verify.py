"""Validate per-domain traffic, synchronized SDK calls and allocation accounting.
For a hardware run independently supply its window summary with all TQ deltas.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

SHAPES = {"scatter": (1,129,256), "all": (2,129,256), "tail": (2,1025,2048),
          "single": (2,1,256), "alias": (2,17,129)}


def check(name, r, summary=None):
    operation,m,k = SHAPES[name]
    assert (r["op"],r["rows"],r["cols"]) == (operation,m,k)
    assert r["words_checked"] == m*k*(operation+3)
    assert r["wall_ns"] >= r["add_wall_ns"] > 0
    assert len(r["pd"]) == 2 and len({p["pid"] for p in r["pd"]}) == 2
    rows = [m//2,m-m//2] if m>1 else [1,0]
    b = [4*k*n for n in rows]
    first = ([b[0],0],[b[1],0]) if m>1 else ([0,0],[0,0])
    second = ([0,b[1]],[0,b[0]])
    third = (b,b) if operation==2 else ([0,0],[0,0])
    assert len(r["phases"]) == 3
    for t, (local,staged) in zip(r["phases"], (first,second,third)):
        assert t["local"] == local and t["staged_from"] == staged
        assert t["chunks"] == [(n+4194303)//4194304 for n in staged]
        assert t["wall_ns"] >= t["host_ns"]+sum(t["h2d_ns"])+sum(t["d2h_ns"])
    for p,u in enumerate(r["pd"]):
        assert u["pd"] == p and u["pid"] > 0 and u["rows"] == rows[p]
        assert u["row0"] == (rows[0] if p and m>1 else 0)
        assert u["h2d"] == sum(t["staged_from"][1-p] for t in r["phases"])
        assert u["d2h"] == sum(t["staged_from"][p] for t in r["phases"])
        assert u["h2d_calls"] == sum(t["chunks"][1-p] for t in r["phases"])
        assert u["d2h_calls"] == sum(t["chunks"][p] for t in r["phases"])
        assert u["local_bytes"] == sum(t["local"][p] for t in r["phases"])
        copies=sum(t["local"][p]!=0 for t in r["phases"])
        assert u["submits"] == u["waits"] == copies+int(rows[p]!=0)
        assert u["with_consumer"] == u["submits"]+1
        assert u["capacity"] == u["free"] >= u["peak"] >= u["extra_pool"]
        def pad(n):
            return (n+63)//64*64
        rs=pad(b[p])*(2 if m==1 else 3)
        ag=pad(b[p])+pad(sum(b)) if operation==2 else 0
        assert u["extra_pool"] == max(rs,ag)
    if summary is not None:
        assert summary["status"] == "pass" and summary["safe"]
        q=summary["queue_delta"]
        assert set(q) == {"0","1"}
        assert all(len(v)==8 and all(type(x) is int and x>=0 for x in v) for v in q.values())
        actual=[sum(q[str(p)]) for p in (0,1)]
        assert actual == summary["counts"]
        return {"actual_tq":actual,"sdk_calls_with_consumer":[p["with_consumer"] for p in r["pd"]]}


def offline(root):
    logs=root/"results"
    logs.mkdir(exist_ok=True)
    results={}
    def run(name,command,fault=None,variant="mock"):
        env={k:v for k,v in os.environ.items() if not k.startswith(("LD_","K2RT_"))}
        if fault:
            env.update(K2RT_MOCK_FAIL=fault,K2RT_MOCK_PD1_ONLY="1")
        folder=root/variant
        worker=(folder/"k2rt-tensor-worker").read_bytes()
        assert b"MOCK free" in worker and b"libxpurt.so" not in worker
        res=subprocess.run([str(folder/command[0]),*command[1:]],cwd=folder,
                           capture_output=True,timeout=30,env=env)
        (logs/(name+".stdout")).write_bytes(res.stdout)
        (logs/(name+".stderr")).write_bytes(res.stderr)
        if res.returncode:
            raise RuntimeError((name,res.returncode,res.stderr))
        assert res.stdout.count(b"MOCK free")==res.stdout.count(b"MOCK destroy")== (1 if fault else 2)
        return json.loads([line for line in res.stdout.splitlines() if line.startswith(b"{")][-1])

    cli="k2rt-collective-check"
    for name in SHAPES:
        results[name]=run(name,[cli,name])
        check(name,results[name])
    for name in ("negative","pressure","late"):
        result=run(name,[cli,name])
        if name=="negative":
            assert result=={"negative": True}
        else:
            assert result["status"]==-8 and not result["retired"]
            assert result["launches"]==([1,1] if name=="pressure" else [2,2])
        results[name]=result
    for fault,sdk in {"submit":84,"wait":85,"add":93,"add_wait":85}.items():
        result=run(fault,[cli,"fault"],fault,"injected" if fault.startswith("add") else "mock")
        assert result["status"]==-6 and result["retired"] and result["sdk1"]==sdk
        assert result["launches"]==([2,1] if fault.startswith("add") else [1,0])
        assert b"consumed=0" in (logs/(fault+".stderr")).read_bytes()
        results[fault]=result
    graph=run("existing-chain",["k2rt-tensor-check","chain","rows","1"])
    assert graph["nodes"]==2 and graph["checked_words"]==256 and not graph["max_abs_error"]
    assert run("existing-move",["k2rt-move-check","verify"])["move"]=="select_pd1"
    (root/"mock.json").write_text(json.dumps({"backend":"mock","cases":results},indent=2)+"\n")
    print("PASS mock only",len(results),"cases plus tensor and redistribution regressions")


if __name__=="__main__":
    if not __debug__: raise SystemExit("assertions required")
    if len(sys.argv)==2:
        offline(Path(sys.argv[1]).resolve())
    elif len(sys.argv)==4:
        print(json.dumps(check(sys.argv[1],json.loads(Path(sys.argv[2]).read_bytes()),
                               json.loads(Path(sys.argv[3]).read_bytes()))))
    else:
        raise SystemExit("verify.py MOCK_ROOT | CASE STDOUT WINDOW_SUMMARY")
