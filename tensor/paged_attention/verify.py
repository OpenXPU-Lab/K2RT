"""Check the captured wave against the native graph and an independent FP64 reference."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/bonsai/device"))
from oracle import pins, sha256, decode, evaluate, f32, compare, require

def score(src,output):
    raw={n:(src/n).read_bytes() for n in pins}
    require(all(sha256(raw[n]).hexdigest()==pins[n] for n in raw),"fixture identity")
    q,k,v=[decode(raw[n+".q8"]) for n in "qkv"]
    single=bytearray(raw["k.q8"])
    for i in range(0,len(single),272):
        for j in range(i+34,i+272,34): single[j:j+2]=single[i:i+2]
    single=decode(single)
    def dense(keys=k,lo=0,ignore=False,wrong_group=False):
        return [val for i,x in enumerate(q)
                for val in evaluate(x,keys,v,i%4 if wrong_group else (i%24)//6,lo,16 if ignore else 9+i//24)]
    ref=dense()
    pv=f32(raw["cpu-pv.f32"])
    actual=f32(output)
    good={"dense_vs_ggml":compare(pv,ref),"vs_dense":compare(ref,actual),"vs_ggml":compare(pv,actual)}
    bad={"skip_prefix":compare(ref,dense(lo=8)),"future":compare(ref,dense(ignore=True)),
         "wrong_group":compare(ref,dense(wrong_group=True)),"wrong_scale":compare(ref,dense(keys=single))}
    require(all(v["rejected"]==0 for v in good.values()) and all(v["rejected"]>0 for v in bad.values()),"gate")
    return dict(sha256=sha256(output).hexdigest(),positive=good,negative=bad)
if __name__=="__main__":
    print(json.dumps(score(Path(sys.argv[1]),Path(sys.argv[2]).read_bytes()),indent=2))
