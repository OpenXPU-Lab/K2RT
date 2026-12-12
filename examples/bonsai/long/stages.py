"""Offline planning and an original procedural reading corpus. No model execution."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"compiler/placement"))
from gguf_plan import plan

MODEL = "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
HEADER = "8e7e84c6dddd30fbf4517170228e3cc12fbf9f5d97663e77d73cc6dc141c0751"
SEED = 61211

def records():
    """Original fictional phenology observations, not actual environmental data."""
    rng = random.Random(SEED)
    names = ["Willow Bend","North Meadow","East Bank","The High Ridge","Ivy Hollow",
             "Long Reach","Bell Brook","Mill Pond","Old Ferry","Goose Hill","Ox Marsh"]
    birds = ["warblers","woodpeckers","herons","thrushes","finches","jays","grebes","swallows"]
    features = ["under the footbridge","near the reed beds","above the maple trees",
                "on the trail","by the small weir","beside the old jetty"]
    yield ("Read the following fictional field journal in date order. Note how the two "
           "counting methods differ and when the observers themselves report uncertainty. "
           "An early entry from the archive gives the index label as Indigo Cedar.\n")
    for day in range(3800):
        date = datetime.date(2002,1,1) + datetime.timedelta(days=day)
        station, other = rng.sample(names,2)
        bird, second = rng.sample(birds,2)
        loc, loc2 = rng.sample(features,2)
        a, b, c = (rng.randint(1,53) for _ in range(3))
        weather = rng.choice(["low cloud","drizzle","a brief shower","clear skies","intermittent fog","strong wind"])
        note = rng.choice([
            f"Two teams counted {a} and {b} {bird} {loc}. They compared sight lines and found that both groups had included the same flock of {c} {second} {loc2} in their separate species lists.",
            f"After {weather}, we moved the telescope from {other} to the shelter {loc}. The first scan found {a} {bird}. In ten minutes the number reached {b}, while {c} {second} moved out of sight.",
            f"We could see {c} {second} {loc2} from a boat. Walking the bank gave us a count of {a}. At {other}, an independent observer noted {b} {bird} before noon.",
            f"A fixed camera {loc} recorded {a} passes by {bird}. Repeated visits by a single bird may account for the gap between this number and the {b} birds in our morning transect.",
            f"The morning tally of {bird} was {a}, but {weather} made detection less reliable {loc}. We retained the interval from {min(b,c)} to {max(b,c)} for {second} {loc2}.",
            f"The volunteers disagreed about the last {b} {second} {loc2}. We marked the count as provisional. A photograph from {other} still shows {a} {bird} clearly enough to distinguish individual markings."
        ])
        yield f"{date} at {station}. {note}\n"

def stage(n,chunk,prefix,out=4):
    slots=((n+out+255)//256)*256
    upto=n+out-1
    pairs=lambda u:16*24*u*(u+1)//2
    return dict(input=n,output=out,capacity=slots,spare_after_output=slots-n-out,
                chunk=chunk,prefix=prefix,prefill_chunks=(n+chunk-1)//chunk,
                fresh_prefill_pairs=pairs(n),fresh_to_last_pairs=pairs(upto),
                reuse_to_last_pairs=pairs(upto)-pairs(prefix),
                nominal_qk_pv_flops=pairs(n)*1024,live_kv_bytes=slots*34816)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    catalog=json.loads(a.catalog.read_bytes())
    if catalog["header_sha256"]!=HEADER or catalog["size"]!=5993834848:
        raise ValueError("different model catalog")
    a.out.mkdir(exist_ok=False)
    corpus="".join(records()).encode("utf8")
    (a.out/"journal.txt").write_bytes(corpus)
    placement=plan(catalog,200004,[8455716864]*2,[0,0])
    placement.pop("assignments")
    result=dict(model_sha256=MODEL,stage_type="plan_only",hardware_executed=False,
                corpus=dict(sha256=hashlib.sha256(corpus).hexdigest(),bytes=len(corpus),
                            seed=SEED,entries=3800,origin="original simulated field journal"),
                stages=[stage(n,128,prefix) for n,prefix in [(256,128),(512,256),(2048,1024),
                        (8192,4096),(32768,16384),(65536,32768),(131072,65536),
                        (200000,199936),(200064,199936)]],placement=placement)
    (a.out/"plan.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":
    main()
