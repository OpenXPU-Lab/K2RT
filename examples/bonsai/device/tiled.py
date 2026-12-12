"""Plan exact host expansion and optionally prepare a new, separate long-query build."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CORPUS="478ed097b7f621a8a6d281f044373e4e4dcd937badc5d4405594951bb109ff42"

def cost(n,chunk,reuse,out):
    events=[(p,min(chunk,n-p)) for p in range(reuse,n,chunk)]+[(n+i,1) for i in range(out-1)]
    groups=16*4
    calls=graphs=kv=queries=pairs=0
    for pos,length in events:
        for offset in range(0,length,21):
            rows=min(21,length-offset)
            start=pos+offset
            end=start+rows
            calls+=groups
            # Each 256-token page is split into at most two 128-row KV operations.
            graphs+=groups*((end+127)//128)
            kv+=groups*end
            queries+=groups*rows*6
            pairs+=groups*6*rows*(start+1+end)//2
    expected=lambda t: 16*24*t*(t+1)//2
    if pairs!=expected(n+out-1)-expected(reuse): raise ValueError("causal pairs")
    return dict(reuse=reuse,query_batches=calls,q_rows=queries,k_rows=kv,v_rows=kv,
                q8_input_bytes=(queries+2*kv)*272,expanded_live_payload_bytes_cumulative=(queries+2*kv)*1024,
                pairs=pairs,graphs=graphs,nodes=graphs*5,h2d_calls=calls+graphs*3,
                h2d_bytes=131072*calls+327680*graphs,d2h_calls=graphs*3,d2h_bytes=262144*graphs)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("--new",type=Path)
    parser.add_argument("--tensor",type=Path)
    args=parser.parse_args()
    if hashlib.sha256(args.corpus.read_bytes()).hexdigest()!=CORPUS:
        raise ValueError("expected licensed code review corpus")
    stages=[]
    for n,chunk,reuse in [(16,8,8),(256,128,128),(512,128,256),(2048,128,1024),
                          (8192,128,4096),(32768,128,16384),(65536,128,32768),
                          (131072,128,65536),(200000,128,199936)]:
        stages.append(dict(input_positions=n,chunk=chunk,requested_output=4,
            context=((n+4+255)//256)*256,first=cost(n,chunk,0,4),replay=cost(n,chunk,reuse,4)))
    print(json.dumps(dict(corpus_sha256=CORPUS,planning_only=True,token_count_verified=False,
                          assumptions="Dense contiguous sequence, four content tokens, all oracle readbacks",
                          stages=stages),indent=2))
    if args.new:
        if args.tensor is None: raise ValueError("missing --tensor")
        here=Path(__file__).resolve().parent
        subprocess.run([sys.executable,"-B",str(here/"prepare.py"),str(args.new),
                        "tensor","--tensor",str(args.tensor)],check=True)
        path=args.new/"bridge.hpp"
        data=path.read_text()
        if data.count('#include "tensor.hpp"')!=1 or data.count("    Hook hook;")!=1:
            raise ValueError("unexpected generated source")
        data=data.replace('#include "tensor.hpp"','#include "tiled.hpp"')
        path.write_text(data.replace("    Hook hook;","    TiledHook hook;"))

if __name__=="__main__":
    main()
