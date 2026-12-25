"""Replay the fixed PD1 Optdigits evaluation using Python's standard library."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def require(value, reason):
    if not value:
        raise ValueError(reason)


def verify(folder,stage):
    root=Path(folder)
    ref=json.loads(Path(__file__).with_name("reference.json").read_bytes())
    q=json.loads((root/"receipt.json").read_bytes())
    y=(root/"y.bin").read_bytes()
    count,rows,correct={"audit":(0,0,0),"single":(1,128,122),"run":(15,1797,1755)}[stage]
    expected=dict(stage=stage,pd=1,calls=count,rows=rows,correct=correct,ort="1.23.2",onnx="1.19.1",
                  model=ref["release"]["model.onnx"],converted=ref["converted"],
                  input_sha256=ref["release"]["input.bin"],score_sha256=ref["scores"][stage])
    for key,value in expected.items():
        require(type(q.get(key)) is type(value) and q[key]==value,"invalid "+key)
    require(len(y)==rows*40 and sha256(y).hexdigest()==ref["scores"][stage],"score payload")
    require(len(q["rounds"])==count and q["numpy"] in ("1.26.4","2.2.6"),"run metadata")
    for v in (q["pid"],q["create_ns"],q["before"]["owner_tid"],q["before"]["stream"],
              q["before"]["generation"]):
        require(type(v) is int and v>0,"missing timestamp or identity")
    owner=q["before"]["owner_tid"]
    require(owner!=q["pid"],"missing owner thread")
    def check(s,i,closed=False):
        fields=dict(pd=1,owner_tid=owner,stream=q["before"]["stream"],generation=q["before"]["generation"],
                    allocated_mask=int(not closed),serial=6+10*i,failed=0,consumed=int(closed),
                    channel=0,primary=0,release_error=0,backing_allocs=1,requests=3+6*i,granted=3+6*i,
                    reused=max(0,6*i-3),resident_hits=3*i,h2d_bytes=1050144+656912*i,
                    d2h_bytes=1050144+1707056*i,pinned_bytes=1050240,peak_bytes=1707200 if i else 1050240,
                    fc_calls=i,error=0,guard_checks=6+12*i)
        for key,value in fields.items():
            require(type(s.get(key)) is int and s[key]==value,f"round {i}: {key}")
    check(q["before"],0)
    require(q["before"]["compute_wait_ns"]==0,"unexpected audit launch")
    worker=None
    for i,r in enumerate(q["rounds"]):
        check(r,i+1)
        require(r["rows"]==min(128,1797-128*i) and r["digests"]==ref["rounds"][i],f"round {i}: tensor digest")
        require(all(type(r[k]) is int and r[k]>0 for k in ("cpu_ns","ort_ns","compute_wait_ns","caller_tid"))
                and r["ort_ns"]>=r["compute_wait_ns"],"invalid timing")
        if i==1:
            worker=r["caller_tid"]
            require(worker not in (q["pid"],owner),"caller handoff")
        require(r["caller_tid"]==(worker if i%2 else q["pid"]),"caller identity")
    check(q["after"],count,True)
    require(q["after"]["compute_wait_ns"]==(q["rounds"][-1]["compute_wait_ns"] if count else 0),
            "final counter")
    return q


if __name__=="__main__":
    result=verify(sys.argv[1],sys.argv[2])
    print("PASS",result["stage"],result["calls"],result["correct"],result["rows"])
