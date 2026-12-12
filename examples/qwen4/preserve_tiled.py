"""Evaluate K2RT IQ groups after upstream's per-expert tiled implementation has first choice."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys

import direct

CONTROL = (
    "c5aa00ebb16c27ed5bff66b477229c7751a1f95d461d5639e1588f89ec388b1c",
    "57a45eede2ecde07a0bd5e8cc2fa59862ff514a21f508f17e0b37c858219aaa9",
    "bf5f82c8dc4deea53023b8141cef15cb9fd6947e52d8793919fabf8fdbe1a83e",
    "0d0f3e9eaebd1d11e48cbd42f69274d4df8863eddfd3fd90146303ff993b43a4",
)
SOURCE_SHA = "0f72711f5eb11179cce4eefd3c77788505cb582990c07b699e2fb018a1e941f6"
NATIVE = """
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, expert, m,
                (const int32_t *) &MMID_MATRIX_ROW(expert,0), tiled_scratch)) {
            tiled_experts++;
            tiled_rows+=m;
            continue;
        }
"""

def native_first(raw):
    if sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError("unknown IQ route")
    text=raw.decode()
    for old,new in [
        ("int active = 0;","int active = 0, tiled_experts = 0, tiled_rows = 0;"),
        ("        if (start==end",NATIVE+"        if (start==end"),
        ('        fprintf(stderr,"K2IQ name=',
         '        fprintf(stderr,"K2TILE name=%s rows=%lld native=%d native_experts=%d\\n",'
         'src0->name,(long long)routed,tiled_rows,tiled_experts);\n        fprintf(stderr,"K2IQ name='),
    ]:
        if text.count(old)!=1:raise ValueError("upstream source changed")
        text=text.replace(old,new)
    return text

def run(arm):
    direct.require(arm in ("H","HT"),"expected H (diagnostic) or HT (timing)")
    original=direct.HERE
    here=Path.cwd()/"iq-includes"
    here.mkdir()
    (here/"route.inc").write_text(native_first((original/"route.inc").read_bytes()))
    for name in ("iq_grouped.h","libk2rt_iq_grouped.so"):
        shutil.copy2(original/name,here/name)
    direct.HERE=here
    direct.run("G" if arm=="H" else "GT")
    summary=direct.BASE/"summary.json"
    d=json.loads(summary.read_bytes())
    if arm=="H":
        lines=(direct.BASE/"stderr").read_text().splitlines()
        tally=Counter();calls=0
        for line in lines:
            if not line.startswith("K2TILE "):continue
            name,total,native,experts=re.fullmatch(r"K2TILE name=(\S+) rows=(\d+) native=(\d+) native_experts=(\d+)",line).groups()
            total,native,experts=map(int,(total,native,experts))
            direct.require(0<=experts<=native<=total,"tiled route")
            calls+=1;tally["native_rows"]+=native;tally["grouped_rows"]+=total-native
            tally["native_experts"]+=experts
        direct.require(calls==960 and tally["native_rows"] and tally["grouped_rows"],"route coverage")
        d["per_expert"]=dict(tally,calls=calls)
        d["same_control_logits"]=tuple(d["hot_sha256"])==CONTROL
    d["arm"]=arm
    summary.write_text(json.dumps(d,indent=2))
    if arm=="H":direct.require(d["same_control_logits"],"full vocabulary difference from R")

if __name__=="__main__":run(*sys.argv[1:])
