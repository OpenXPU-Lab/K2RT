"""Read-only verification of a saved mock run. Never opens an SDK or subprocess."""
from pathlib import Path
from hashlib import sha256
import json
import sys
from verify import check, SHAPES


def verify(root):
    result=json.loads((root/"mock.json").read_bytes())
    assert result["backend"]=="mock"
    cases=result["cases"]
    assert set(cases)==set(SHAPES)|{"negative","pressure","late","submit","wait","add","add_wait"}
    for name,row in cases.items():
        raw=(root/"results"/(name+".stdout")).read_bytes()
        err=(root/"results"/(name+".stderr")).read_bytes()
        lines=[json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        assert lines==[row], name
        fault=name in ("submit","wait","add","add_wait")
        assert raw.count(b"MOCK free")==raw.count(b"MOCK destroy")==2-int(fault)
        if name in SHAPES:
            check(name,row)
        elif name=="negative":
            assert row=={"negative":True}
        elif fault:
            code={"submit":84,"wait":85,"add":93,"add_wait":85}[name]
            assert row["sdk1"]==code and row["status"]==-6 and row["retired"]==1
            assert row["launches"]==([2,1] if name.startswith("add") else [1,0])
            assert f"pd=1 sdk={code} channel=2".encode() in err and b"consumed=0" in err
        else:
            assert row["status"]==-8 and row["retired"]==0
            assert row["launches"]==([1,1] if name=="pressure" else [2,2])
    for name in ("existing-chain","existing-move"):
        raw=(root/"results"/(name+".stdout")).read_bytes()
        assert raw.count(b"MOCK free")==raw.count(b"MOCK destroy")==2
        lines=[json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        if name=="existing-chain":
            assert len(lines)==1 and lines[0]["nodes"]==2 and lines[0]["checked_words"]==256
            assert lines[0]["max_abs_error"]==0
        else:
            assert len(lines)==5 and lines[-1]["move"]=="select_pd1"
    manifest={Path(p).name:h for h,p in (line.split("  ",1) for line in (root/"hashes.log").read_text().splitlines())}
    for subdir in ("bin","include"):
        for file in (root/subdir).iterdir():
            assert sha256(file.read_bytes()).hexdigest()==manifest[file.name]
    return {"backend":"mock","numerical":len(SHAPES),"negative_or_fault":len(cases)-len(SHAPES),
            "baseline_regressions":2,"hardware_observed":False}


if __name__=="__main__":
    if not __debug__: raise SystemExit("verification requires assertions")
    print(json.dumps(verify(Path(sys.argv[1]))))
