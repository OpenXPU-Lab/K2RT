"""Check AB and BA raw arrays, exact budget, counters and route decisions."""
from pathlib import Path
import json
import math
import struct
import sys
if __package__:
    from .routes import budget, choose, digest, replay, require
else:
    from routes import budget, choose, digest, replay, require


def verify_routes(folder):
    def load(name):
        return json.loads((folder/name).read_bytes())

    profile = load("profile.json")
    key = load("key.json")
    plan = load("plan.json")
    require(key["program"]==digest((folder/"plan.json").read_bytes())==
            "78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9","program")
    require(key["budget"]==budget(plan["ir"],plan["allocation"],key["arena"])
            and key["nodes"]==5 and key["handles"]==8 and key["shape"]==[32,896], "budget")
    require(len(key["inputs"])==len(set(key["inputs"]))==len(key["reference"])==4, "input diversity")
    trusted = digest((folder/"profile.json").read_bytes())
    scores = load("decisions.json")
    require(scores=={o:replay(key,folder/"profile.json",trusted,o) for o in ("cold","warm","batch")}, "selection")
    def array(name,expected):
        data = (folder/name).read_bytes()
        require(digest(data)==expected, name)
        return struct.unpack("<28672f",data)

    max_abs = 0.
    for i,arm in enumerate(profile["arms"]):
        require(arm==load(f"arm{i}.json"), "arm identity")
        for j,r in enumerate(arm["requests"]):
            x = array(f"x{j}.f32",key["inputs"][j])
            require(all(map(math.isfinite,x)), "input")
            ref = array(f"ref{j}.f32",key["reference"][j])
            y = array(f"a{i}r{j}.f32",r["output"])
            errors = [abs(a-b) for a,b in zip(y,ref)]
            require(all(math.isfinite(e) and e<=1e-4+1e-4*abs(b) for e,b in zip(errors,ref)), "numerics")
            require(r["max_abs"]==max(errors) and math.isclose(r["max_normalized_error"],
                    max(e/(1e-4+1e-4*abs(b)) for e,b in zip(errors,ref)),rel_tol=1e-12), "errors")
            max_abs=max(max_abs,max(errors))
    return dict(backend=key["backend"],max_abs=max_abs,words=4*4*28672,profile_sha256=trusted,
                budget=key["budget"],choices={k:v["route"] for k,v in scores.items()})


if __name__=="__main__":
    print(json.dumps(verify_routes(Path(sys.argv[1])),indent=2))
