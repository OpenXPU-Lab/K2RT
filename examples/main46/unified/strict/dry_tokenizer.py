# SPDX-License-Identifier: Apache-2.0
"""Read-only real-tokenizer preflight."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

from strict_suite import cases, STYLES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure",type=Path,required=True)
    p.add_argument("--frontend",nargs="+",type=Path,required=True)
    p.add_argument("--tokens",type=Path,required=True)
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    src=runpy.run_path(str(a.measure))
    encode=src["strata_encoder"](a.tokens,a.frontend)
    historical=json.loads((a.history/"ctx128-cold.json").read_bytes())
    model=historical["request"]["model"]
    opts={"ladder_targets":[128,512],"ladder_max_new":32,"prefix_reuse_enabled":False}
    for name,request,goal,ids in src["ladder_cases"](model,opts,encode):
        h=json.loads((a.history/(name+".json")).read_bytes())
        if request!=h["request"] or len(ids)!=goal["prompt_target"]:
            raise ValueError(f"historical tokenizer mismatch: {name}")
    out={}
    for style in STYLES:
        rows=cases(model,opts,encode,src["ladder_cases"],src["request_body"],style)
        out[style]={name:{"prompt_tokens":len(ids),"record_sha256":goal["record_sha256"],
                         "prompt_ids_sha256":src["json_digest"](ids),"goal":goal,
                         "request_sha256":src["json_digest"](request)} for name,request,goal,ids in rows}
    for key,row in out["control"].items():
        other=out["explicit"][key]
        if (row["record_sha256"],row["prompt_tokens"],row["goal"]["shared_prefix_tokens"])!=(
                other["record_sha256"],other["prompt_tokens"],other["goal"]["shared_prefix_tokens"]):
            raise ValueError("intervention changed the records or rendered length")
    with a.output.open("x",encoding="utf8") as f:
        json.dump({"measure_sha256":sha256(a.measure.read_bytes()).hexdigest(),"arms":out},f,indent=2)
    print("Real Strata preflight passed: historical four cases and sixteen independent prompt plans.")


if __name__=="__main__":
    main()
