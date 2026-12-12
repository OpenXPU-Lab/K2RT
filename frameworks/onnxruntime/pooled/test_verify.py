"""Run on an existing host or device full-session result without changing it."""
from pathlib import Path
import copy
import json
import sys
import tempfile
from verify import verify


def main(root):
    result=verify(root,"run")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp=Path(tmpdir)
        y=(root/"y.bin").read_bytes()
        (tmp/"y.bin").write_bytes(y)
        for change in ("guard_checks","score","owner","hits","time","call","activation","close","output"):
            r=copy.deepcopy(result)
            row=r["rounds"][2]
            if change=="guard_checks": row["guard_checks"]-=1
            if change=="score": r["correct"]+=1
            if change=="owner": row["owner_tid"]+=1
            if change=="hits": row["resident_hits"]-=1
            if change=="time": row["cpu_ns"]=0
            if change=="call": row["fc_calls"]+=1
            if change=="activation": row["digests"]["activation"]="0"*64
            if change=="close": r["after"]["consumed"]=0
            if change=="output": (tmp/"y.bin").write_bytes(y[:-1])
            (tmp/"receipt.json").write_text(json.dumps(r))
            try:
                verify(tmp,"run")
            except ValueError:
                continue
            raise AssertionError("accepted forged "+change)
    print("PASS 9 rejected receipt and score corruptions")


if __name__=="__main__":
    main(Path(sys.argv[1]))
