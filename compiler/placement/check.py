"""Check the model planner against an independently counted, real GGUF directory."""
import argparse
import copy
import json
from math import prod
from pathlib import Path
from gguf_plan import plan


def check(catalog,states):
    capacity=[p["page_bytes"]*p["total_pages"] for _,p in sorted(states["devices"].items())]
    if len(capacity)!=2: raise ValueError("two physical domains required")
    report={}
    for tokens in (200000,204800):
        layout=plan(catalog,tokens,capacity,[0,0])
        weights=sum(prod(t["shape"])*4 if t["type_id"]==0 else
                    prod(t["shape"][1:])*(t["shape"][0]//128)*28 for t in catalog["directory"])
        items=layout["assignments"]
        actual={e["name"]:e for e in items}
        assert len(items)==len(actual) and weights==layout["storage_bytes"]["weight"]
        assert len([e for e in items if e["kind"]=="weight"])==851
        assert layout["kv_layers"]==list(range(3,64,4))
        assert layout["storage_bytes"]["kv_q8_0"]==32*((tokens+255)//256*256)*4*8*34
        assert layout["storage_bytes"]["gdn_f32"]==48*4*(3*10240+6144*128)
        for pd in range(2):
            ends=0
            for e in (r for r in items if r["pd"]==pd):
                assert e["offset"]>=ends and e["offset"]%64==0
                ends=e["offset"]+e["bytes"]
            assert 0<=layout["arena_bytes"][pd]-ends<64
        assert layout["fits"] and layout["first_layer_on_pd1"]==32
        assert not plan(catalog,tokens,capacity,[2**31]*2)["fits"]
        report[str(tokens)]={k:v for k,v in layout.items() if k not in ("assignments","kv_layers")}
    for mutate in (
        lambda c:c["directory"].pop(), lambda c:c["directory"][0].update(type_id=33),
        lambda c:c["directory"][1].update(offset=0), lambda c:c["fields"].update({"qwen35.full_attention_interval":3}),
        lambda c:c["fields"].update({"qwen35.ssm.group_count":15}), lambda c:c.update(size=2**30)):
        c=copy.deepcopy(catalog)
        mutate(c)
        try: plan(c,200000,capacity,[0,0])
        except ValueError: continue
        raise AssertionError("invalid catalog accepted")
    return report


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("initial",type=Path)
    a=p.parse_args()
    print(json.dumps(check(json.loads(a.catalog.read_bytes()),json.loads(a.initial.read_bytes())),indent=2))
