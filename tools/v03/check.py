"""Offline SDK cross-check. Decode only. Never construct a device provider."""
import argparse
from compiler.v03.cohort import Cohort, ResidentBatch
import json
from pathlib import Path
from backends.kl1.v03.native import Sequence, Native, ENTRY_NAMES, pinned

def need(ok, why):
    if not ok:
        raise ValueError(why)

def check_cohort(folder, pin, engine):
    compiler=Cohort(folder,pin,2)
    group=ResidentBatch(compiler)
    refused=[]
    def deny(reason,call):
        try:
            call()
        except ValueError:
            refused.append(reason)
            return
        raise ValueError("should refuse "+reason)
    def begin(*keys):
        ticket,raw,meta=group.begin(keys)
        plan=engine.decode(raw,meta["sha256"])
        engine.plan_free(plan)
        return ticket,meta
    a=group.open("A")
    deny("boolean generation",lambda:group.release(("A",True)))
    ticket,_=begin(a)
    deny("in flight release",lambda:group.release(a))
    deny("wrong completion",lambda:group.complete(object(),confirmed=True))
    group.complete(ticket,confirmed=True)
    deny("duplicate lane",lambda:begin(a,a))
    ticket,_=begin(a)
    group.complete(ticket,confirmed=True)
    b=group.open("B")
    deny("mixed phases",lambda:begin(a,b))
    deny("over capacity",lambda:group.open("C"))
    ticket,_=begin(b)
    group.complete(ticket,confirmed=True)
    ticket,meta=begin(b,a)
    need(meta["past"]==[28,29] and meta["slots"]==[1,0],"lane order")
    group.complete(ticket,confirmed=True)
    group.release(b)
    new_b=group.open("B")
    deny("stale generation",lambda:begin(b))
    ticket,_=begin(new_b)
    group.complete(ticket,confirmed=False)
    deny("uncertain recycle",lambda:group.release(new_b))
    deny("uncertain shared scratch",lambda:begin(a))
    return dict(denied=refused,decoded_only=meta["sha256"],physical_submissions=0)

def check(root, expected):
    common = root / "share/k2rt"
    assets = common / "kl1"
    receipt = json.loads(pinned(assets/"bundle.json", expected))
    need(receipt["device_authorized"] is False, "not an offline bundle")
    for name, pin in receipt["sources"].items():
        pinned(common/"source"/name, pin)
    catalog = assets/"runtime/images.json"
    images = json.loads(pinned(catalog, receipt["runtime_catalog_sha256"]))
    need(images["device_enabled"] is False and set(images["entries"]) == set(ENTRY_NAMES),
         "unexpected executable catalog")
    for entry, item in images["entries"].items():
        data = pinned(catalog.parent/item["path"], item["sha256"])
        record = receipt["images"][entry.removeprefix("k2rt_v03_")]
        need(len(data)==item["payload_bytes"]==record["raw_bytes"] and
             item["sha256"]==record["hashes"]["bin"] and item["pc"]==record["pc"]==0,
             "invalid image binding")
    engine = Native(root/"lib/libk2rt-v03-native.so")
    counts = {}
    need(set(receipt["plans"])=={"graph","last","single"}, "missing plan")
    for mode, plan in receipt["plans"].items():
        path = common/"plans"/mode/"plan.json"
        spec = json.loads(pinned(path, plan["descriptor_sha256"]))
        need(spec["device_enabled"] is False and len(spec["weights"])==381, "incorrect profile")
        seq = Sequence(engine, None, path, plan["descriptor_sha256"], receipt["weights_sha256"])
        try:
            need(len(seq.plans)==6, "incomplete sequence")
            used = set()
            total = 0
            for step, evidence in zip(spec["steps"], plan["steps"], strict=True):
                data = pinned(path.parent/step["file"], evidence["sha256"])
                ops = [line.split("\t") for line in data.decode("ascii").splitlines() if line.startswith("K\t")]
                need(len(ops)==evidence["launches"]==759 and step["covered"]==675, "incomplete lowering")
                for item in evidence["image_bindings"]:
                    need(images["entries"][item["entry"]]["sha256"]==item["payload_sha256"], "wrong stage bytes")
                owners = {(b["pd"],b["entry"]) for b in evidence["image_bindings"]}
                need({(int(line[1]),line[2]) for line in ops}==owners, "stage ownership")
                used |= owners
                total += len(ops)
            need({name for _,name in used}==set(ENTRY_NAMES), "entry coverage")
            counts[mode] = {"steps":len(seq.plans),"launches_decoded":total,"pd_entry_pairs":len(used)}
        finally:
            seq.free_plans()
    return {"physical_submissions":0, "stage":"HOLD", "plan_checks":counts,
            "runtime_images":len(ENTRY_NAMES),"offline_bundle":expected,
            "cohort":check_cohort(common/"plans/graph",receipt["plans"]["graph"]["descriptor_sha256"],engine)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-sha256",required=True,help="independently retained offline audit SHA256")
    args=parser.parse_args()
    print(json.dumps(check(args.root,args.expected_sha256),sort_keys=True))
