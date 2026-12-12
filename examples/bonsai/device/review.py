"""Audit the fixed 16+4 full-model tensor lowering, including byte costs."""
import argparse
import json
import math
from pathlib import Path
import sys
from array import array
from oracle import require, check_stats
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"long"))
from verify import verify

def budget():
    # First pass has two 8-token chunks and 3 AR forwards. Prefix reuse skips chunk 0.
    events=[(0,8),(8,8),(16,1),(17,1),(18,1),(8,8),(16,1),(17,1),(18,1)]
    calls=len(events)*16*4
    kv_heads=sum(pos+q for pos,q in events)*16*4
    queries=sum(q for _,q in events)*16*24
    pairs=sum(sum(range(pos+1,pos+q+1)) for pos,q in events)*16*24
    return dict(
        shape="16 + 4, chunk=8, prefix=8, context=512",calls=calls,pairs=pairs,
        q_rows=queries,k_rows=kv_heads,v_rows=kv_heads,
        q8_host_bytes_read_by_lowering=(queries+2*kv_heads)*272,
        fp32_expanded_payload_bytes=(queries+2*kv_heads)*1024,
        fp32_qkv_padded_upload=calls*3*128*256*4,
        mask_upload=calls*128*128*4,score_prob_download=calls*2*128*128*4,
        pv_download=calls*128*256*4,graph_nodes=calls*5,
        words=queries*256)

def review(root,cpu):
    plan=budget()
    audit=verify(root,16,4,8,8,"tensor")
    baseline=verify(cpu,16,4,8,8,"cpu")
    require(audit["input_sha256"]==baseline["input_sha256"],"different model input")
    stats=json.loads((root/"resident.json").read_bytes())
    check_stats(stats,plan["calls"],plan["calls"],plan["pairs"])
    logits=[]
    for path in [cpu,root]:
        v=array("f")
        v.frombytes((path/"first.f32").read_bytes())
        logits.append(v)
    ref,actual=logits
    positions=[]
    for step in range(4):
        rows=[x[step*248320:(step+1)*248320] for x in logits]
        a,b=rows
        norm=lambda y:math.sqrt(math.fsum(x*x for x in y))
        delta=[x-y for x,y in zip(a,b)]
        positions.append(dict(step=step,conditioned_on_same_tokens=audit["tokens"][:step]==baseline["tokens"][:step],
            cosine=math.fsum(x*y for x,y in zip(a,b))/(norm(a)*norm(b)),max_abs=max(map(abs,delta)),
            rel_l2=norm(delta)/norm(a),different_floats=sum(x!=y for x,y in zip(a,b))))
    return dict(plan=plan,stats=stats,tensor=audit,cpu_input_sha256=baseline["input_sha256"],
                cpu_logits_sha256=baseline["logits_sha256"],cpu_tokens=baseline["tokens"],
                same_tokens=audit["tokens"]==baseline["tokens"],
                same_logits=audit["logits_sha256"]==baseline["logits_sha256"],positions=positions)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual",type=Path)
    parser.add_argument("--cpu",type=Path)
    a=parser.parse_args()
    if a.actual:
        require(a.cpu,"provide CPU reference")
        result=review(a.actual,a.cpu)
    else:
        result=dict(planning_only=True,**budget())
    print(json.dumps(result,indent=2))
