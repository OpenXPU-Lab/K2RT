"""Independent scalar Q8_0 decoder, causal dense reference and trace audit."""
from pathlib import Path
from struct import iter_unpack
from hashlib import sha256
import argparse
import json
import math

pins={
"q.q8":"5dac0763f1109310e7297e5ec5a5b79c6f7a126fcae0c03feaad90fe2285cc2c",
"k.q8":"8c1de3df4b21d6bccb7d894fb0c2c1c5b0d16ee46b37436e2778763afbe1570b",
"v.q8":"80b7862d5ad1f01a43389db1f15625dae595f87c5d3918f0b2e0b89e224e0f47",
"cpu-pv.f32":"f425edfb190417179ca9c6e6d462b1de4f185d1225e84d25b7d9cec3054c83a0",
"first.f32":"4bb55b5e96501c472e35430e95f672f5fbea99f4fa1f67591d2267d4de784ab0",
"reuse.f32":"4bb55b5e96501c472e35430e95f672f5fbea99f4fa1f67591d2267d4de784ab0",
"input.i32":"c9681d118334e3de3257f0e27e8676a9effa97ce1a4d00ba27c45174bf537081"
}
def require(ok,why):
    if not ok: raise ValueError(why)

def decode(blob):
    require(len(blob)%272==0,"incomplete rows")
    result=[]
    for start in range(0,len(blob),272):
        y=[]
        for scale,*lanes in iter_unpack("<e32b",blob[start:start+272]):
            require(math.isfinite(scale) and scale>=0 and min(lanes)>=-127,"invalid scale or lane")
            y.extend(scale*x for x in lanes)
        result.append(y)
    return result

def evaluate(query,k,v,head,lo,end):
    s=[math.fsum(x*y for x,y in zip(query,k[t*4+head]))/16 for t in range(lo,end)]
    z=max(s)
    p=[math.exp(x-z) for x in s]
    norm=math.fsum(p)
    return [math.fsum(weight*v[t*4+head][d] for t,weight in enumerate(p,lo))/norm for d in range(256)]

def f32(blob):
    return [v for v, in iter_unpack("<f",blob)]

def compare(a,b):
    require(len(a)==len(b) and len(a)>0,"result extent")
    delta=[abs(x-y) for x,y in zip(a,b)]
    require(all(math.isfinite(x) for x in delta),"nonfinite")
    return dict(words=len(a),max_abs=max(delta),rel_l2=math.sqrt(math.fsum(x*x for x in delta)/math.fsum(x*x for x in a)),
        rejected=sum(x>0.0005*(1+abs(ref)) for x,ref in zip(delta,a)))

def check_stats(s,graphs,queries,pairs):
    require(s["graphs"]==graphs and s["waits"]==graphs and s["nodes"]==5*graphs and
            s["pd1_launches"]==s["pd"]==s["close_rc"]==0 and s["capacity"]==s["free"]==64<<20
            and s["pairs"]==pairs and s["h2d"]==queries*131072+graphs*327680
            and s["d2h"]==graphs*262144,"SDK accounting")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    ap.add_argument("--actual",type=Path)
    ap.add_argument("--groups",type=int,choices=[1,4],default=4)
    ap.add_argument("--page",type=int,choices=[8,16],default=8)
    args=ap.parse_args()
    data={name:(args.capture/name).read_bytes() for name in pins}
    for name,blob in data.items(): require(sha256(blob).hexdigest()==pins[name],name)
    q,k,v=map(decode,[data[n+".q8"] for n in "qkv"])
    ref=[]; partial=[]; future=[]; cpu=[]
    pv=f32(data["cpu-pv.f32"])
    for token in range(8):
        for head in range(args.groups*6):
            i=token*24+head
            common=q[i],k,v,head//6
            ref.extend(evaluate(*common,0,9+token))
            partial.extend(evaluate(*common,8,9+token))
            future.extend(evaluate(*common,0,16))
            cpu.extend(pv[i*256:(i+1)*256])
    results=dict(pins=pins,reference=compare(ref,cpu),skip_prefix=compare(ref,partial),
                 ignore_causal_mask=compare(ref,future))
    require(results["reference"]["rejected"]==0 and results["skip_prefix"]["rejected"]>0
            and results["ignore_causal_mask"]["rejected"]>0,"control mismatch")
    if args.actual:
        blob=(args.actual/"actual.f32").read_bytes()
        stats=json.loads((args.actual/"resident.json").read_bytes())
        results.update(actual_sha256=sha256(blob).hexdigest(),stats=stats,
                       device_vs_dense=compare(ref,f32(blob)),device_vs_ggml=compare(cpu,f32(blob)))
    print(json.dumps(results,indent=2))
    if args.actual:
        check_stats(stats,args.groups*16//args.page,args.groups,args.groups*600)
        require(results["device_vs_dense"]["rejected"]==results["device_vs_ggml"]["rejected"]==0,
                "device numerical gate")

if __name__=="__main__":
    main()
