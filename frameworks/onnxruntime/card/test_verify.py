"""Ensure single and paired evidence cannot silently lose owner or output checks."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
if __package__:
    from . import verify,verify_parallel
else:
    import verify
    import verify_parallel


def mutations(folder,profile):
    root=Path(folder)
    module=verify if profile=="quota" else verify_parallel
    original=module.verify(root,profile,"run")
    raw=(root/"y.bin").read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)
        total={"adaptive":22,"background":27}.get(profile,16)
        for i in range(total):
            q=deepcopy(original)
            pair=profile in ("replicas","adaptive","background")
            b=q["before"][0] if pair else q["before"]
            a=q["after"][0] if pair else q["after"]
            job=q["rounds"][2][0] if pair else q["rounds"][2]
            r=job["receipt"]
            o=r["owners"][0]
            y=raw
            if i==0: q["correct"]-=1
            if i==1: q["converted"]=q["model"]
            if i==2: b["cap"]+=1
            if i==3: a["closed"]=0
            if i==4: r["plan"]["shards"][0]["n"]+=1
            if i==5: o["pid"]+=1
            if i==6: o["stream"]+=1
            if i==7: o["h2d_bytes"]+=1
            if i==8: o["d2h_bytes"]-=1
            if i==9: o["launches"]+=1
            if i==10: o["compute_begin"]=0
            if i==11: r["sequence"]+=1
            if i==12: job["digests"]["activation"]="wrong"
            if i==13: y=b"bad"+raw[3:]
            if i==14: r["owners"].pop()
            if i==15: q["rounds"][1].pop() if pair else q["rounds"].pop()
            if i==16: q["concurrency"]="2"
            if i==17: q["prefix_owners"]=2
            if i==18: q["prefix_state"][0]["latest"]["owners"][0]["launches"]=2
            if i==19: q["wave_owners"][-1]=1
            if i==20: q["before"][1]["load"]["begin_ns"]=q["prefix"]["begin_ns"]
            if i==21: q["prefix"]["digests"]["projection"]="wrong"
            if i==22: q["growth"]["episodes"]=1
            if i==23: q["growth"]["status"]=3
            if i==24: q["growth"]["trigger_ns"]=q["prefix"]["begin_ns"]
            if i==25: q["growth"]["end_ns"]=q["rounds"][-1][0]["end_ns"]
            if i==26: q["growth"]["begin_ns"]=0
            (dst/"receipt.json").write_text(json.dumps(q))
            (dst/"y.bin").write_bytes(y)
            try:
                module.verify(dst,profile,"run")
            except (ValueError,IndexError,KeyError):
                continue
            raise AssertionError((profile,i))
        print("PASS",profile,total,"mutations rejected")


if __name__=="__main__":
    mutations(sys.argv[1],"quota")
    mutations(sys.argv[2],"replicas")
    if len(sys.argv)>3:
        mutations(sys.argv[3],"adaptive")
    if len(sys.argv)>4:
        mutations(sys.argv[4],"background")
