"""Check actual two-pass decode results without an SDK or a numerical Python package."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from struct import iter_unpack

def check(ok, message):
    if not ok:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(root, n, gen, chunk, prefix, route):
    logs=[json.loads(row) for row in (root/"run.jsonl").read_text().splitlines()]
    inputs=(root/"input.i32").read_bytes()
    check(len(inputs)==n*4 and len(logs)==2,"input extent or phase count")
    check(all(0<=i<248320 for i, in iter_unpack("<i",inputs)),"token range")
    seqs=[]
    for phase,name,reuse in zip(logs,("first","reuse"),(0,prefix),strict=True):
        out=(root/(name+".i32")).read_bytes()
        data=(root/(name+".f32")).read_bytes()
        content=(root/(name+".txt")).read_bytes()
        check((phase["n"],phase["chunk"],phase["reuse"],phase["route"],phase["generated"],phase["stop"])
              ==(n,chunk,reuse,route,gen,"cap"),"wrong run")
        check(n+gen<=phase["ctx"]<=262144 and phase["ctx"]%256==0,"context")
        check(156893184<=phase["gdn_bytes"]<156893184+65536,"recurrent snapshot")
        check(phase["restore_ms"]>0 if reuse else phase["save_ms"]>0,"missing GDN action")
        check(0<phase["prefill_ms"]<=phase["ttft_ms"]<phase["last_ms"] and math.isfinite(phase["last_ms"]),"timing")
        end=n+gen-1
        pairs=(end*(end+1)-reuse*(reuse+1))*192
        words=(end-reuse)*16*24*256
        check((phase["pairs"],phase["words"])==((0,0) if route=="native" else (pairs,words)),"attention coverage")
        check(len(data)==gen*248320*4 and len(out)==gen*4,"output extent")
        ids=[x for x, in iter_unpack("<i",out)]
        for i,token in enumerate(ids):
            row=[x for x, in iter_unpack("<f",data[i*993280:(i+1)*993280])]
            check(all(map(math.isfinite,row)) and row.index(max(row))==token,"invalid greedy result")
        seqs.append((ids,digest(data),digest(content)))
        phase["content_per_s"]=1000*gen/phase["last_ms"]
        phase["decode_per_s"]=1000*(gen-1)/(phase["last_ms"]-phase["ttft_ms"])
    check(seqs[0]==seqs[1],"prefix replay differs")
    return dict(input_sha256=digest(inputs),tokens=seqs[0][0],logits_sha256=seqs[0][1],
                output_sha256=seqs[0][2],phases=logs)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    for name in ("n","gen","chunk","prefix"):
        parser.add_argument(name,type=int)
    parser.add_argument("route",choices=["cpu","native","r3"])
    print(json.dumps(verify(**vars(parser.parse_args())),indent=2))
