"""Recompute Qwen vocabulary and hot/cold ABBA measurements from raw process outputs."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/qwen4"))
from lean import verify
from preserve_tiled import CONTROL

def checked(ok,label):
    if not ok:raise ValueError(label)

def read(p):return json.loads(p.read_bytes())

def replay(root,window="qwen-abba-01",candidate="qwen-h-01",same="qwen-hr-01"):
    for case in ("qwen-l-01","qwen-r-01",candidate,same):
        run=root/case
        data=run/"qwen"
        checked(read(run/"summary.json")["counts"]==[0,0],"unexpected device compute")
        matrix=[(data/f"row.hot0.{j}.f32").read_bytes() for j in range(4)]
        checked(all(len(m)==4*248320 and sha256(m).hexdigest()==h for m,h in zip(matrix,CONTROL)),
                "vocabulary or identity")
    failures=[]
    for i,h in enumerate(CONTROL):
        lhs=(root/"qwen-l-01/qwen"/f"row.hot0.{i}.f32").read_bytes()
        rhs=(root/"qwen-g-01/qwen"/f"row.hot0.{i}.f32").read_bytes()
        checked(len(lhs)==len(rhs) and sha256(rhs).hexdigest()!=h,"failed candidate")
        failures.append(sum(x!=y for x,y in zip(memoryview(lhs).cast("I"),memoryview(rhs).cast("I"))))
    controls=read(root/same/"qwen/summary.json")["binary_sha256"]
    cycle=root/window
    checked(read(cycle/"summary.json")["counts"]==[0,0],"ABBA placement")
    groups=[]
    for index,label in enumerate(("hrt","hgt","hgt","hrt")):
        path=cycle/f"{index}-{label}";r=read(path/"record.json")
        checked(r["index"]==index and r["arm"].lower()==label and r["end"]>r["start"],"arm")
        app=path/"qwen";a=read(app/"summary.json")
        checked(a["binary_sha256"]==controls and a["arm"].lower()==label,"mixed code")
        observed=verify((app/"stdout").read_text(),(app/"stderr").read_text(errors="replace"),16,False)
        pair=[]
        for row in observed["runs"]:
            pair.append(dict(mode=row["arm"],prefill_tps=13e3/row["prefill_ms"],ttft_ms=row["first_emit_ms"],
                             decode_tps=15e3/row["decode_ms"],request_tps=16e3/row["total_ms"]))
        groups.append(dict(arm=label,rows=pair))
    def hot(arm,field):
        return median(g["rows"][1][field] for g in groups if g["arm"]==arm)
    return dict(cpu_only=True,candidate=candidate,same_binary_control=same,single_hot_logits=4*248320,
                initial_different_words=failures,arms=groups,
                hot_prefill_ratio=hot("hgt","prefill_tps")/hot("hrt","prefill_tps"),
                hot_decode_ratio=hot("hgt","decode_tps")/hot("hrt","decode_tps"),
                hot_request_ratio=hot("hgt","request_tps")/hot("hrt","request_tps"))

if __name__=="__main__":print(json.dumps(replay(Path(sys.argv[1]),*sys.argv[2:]),indent=2))
