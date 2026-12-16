# SPDX-License-Identifier: Apache-2.0
"""Check an exact 2048 A/B request contract using the real Strata encoder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

from gate import verify_source


def digest_ids(ids):
    return sha256(json.dumps(ids, separators=(",",":")).encode()).hexdigest()


def checked(src, encode, fixture_dir, context, reserve):
    if type(context) is not int or context != 4096 or type(reserve) is not int or reserve < 8:
        raise ValueError("the reviewed proposal uses context 4096 and at least 8 reserved tokens")
    known = {role:json.loads((fixture_dir/f"ctx2048-{role}.json").read_bytes()) for role in ("cold","reuse")}
    model = known["cold"]["request"]["model"]
    arms = {}
    orders = {}
    for reuse_enabled in (False, True):
        options = {"ladder_targets":[2048],"ladder_max_new":32,"prefix_reuse_enabled":reuse_enabled}
        cases = src["ladder_cases"](model,options,encode)
        if [(n,g["role"]) for n,_,g,_ in cases] != [("ctx2048-cold","cold"),("ctx2048-reuse","reuse")]:
            raise ValueError("2048 must run A then B on the same service")
        key = "reuse_on" if reuse_enabled else "reuse_off"
        orders[key] = cases
        arms[key] = {}
        for _,req,goal,ids in cases:
            role = goal["role"]
            reference = known[role]
            if (req != reference["request"] or len(ids)!=2048 or digest_ids(ids)!=reference["rendered_ids_sha256"]
                or {k:v for k,v in goal.items() if k!="prefix_reuse_enabled"} !=
                   {k:v for k,v in reference["goal"].items() if k!="prefix_reuse_enabled"}):
                raise ValueError(f"frozen 2048 {role} request or renderer differs")
            if req["temperature"] != 0 or req["max_tokens"] != 32:
                raise ValueError("changed sampling contract")
            effective = len(ids)+req["max_tokens"]+reserve
            if effective > context:
                raise ValueError("insufficient context headroom")
            arms[key][role] = {"request_sha256":src["json_digest"](req), "rendered_ids_sha256":digest_ids(ids),
                               "prompt_tokens":2048, "generation_cap":32, "required_with_reserve":effective,
                               "context_tokens":context, "headroom_tokens":context-effective,
                               "shared_prefix_tokens":goal["shared_prefix_tokens"], "answers":goal["answer_words"]}
    for left,right in zip(orders["reuse_off"],orders["reuse_on"]):
        if left[:2]!=right[:2] or left[3]!=right[3]:
            raise ValueError("switching cache mode changes payload, order or rendered IDs")
    if src["common_prefix"](orders["reuse_off"][0][3],orders["reuse_off"][1][3]) != 2033:
        raise ValueError("2048 archival 2033-token prefix differs")
    return {"status":"request_contract_only","arms":arms,
            "same_role_payload_and_ids_equal":True,"observed_reuse_qualified":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure",type=Path,required=True)
    p.add_argument("--tokens",type=Path,required=True)
    p.add_argument("--frontend",type=Path,nargs="+",required=True)
    p.add_argument("--fixtures",type=Path,required=True)
    p.add_argument("--context",type=int,default=4096)
    p.add_argument("--reserve",type=int,default=8)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    identity=verify_source(a.measure)
    src=runpy.run_path(str(a.measure))
    result=checked(src,src["strata_encoder"](a.tokens,a.frontend),a.fixtures,a.context,a.reserve)
    result["strict_measure_sha256"]=identity
    with a.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
