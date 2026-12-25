"""Offline FP64, original graph, SDK event, prefix identity and vocabulary check."""
from pathlib import Path
import argparse,json,math,sys,struct
from hashlib import sha256
import verify_full as trace
from verify_full import check
src=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(src/"examples/bonsai/device"))
from oracle import compare,decode,evaluate,f32,pins
# Avoid a same-named module under tensor/paged_attention.
sys.path.insert(0,str(src/"examples/bonsai/long"))
from verify import verify as vocabulary

def digest(b):return sha256(b).hexdigest()
def rows(root):
    data=(root/"layers.bin").read_bytes()
    offset=0
    def get(n):
        nonlocal offset
        block=data[offset:offset+n];offset+=n
        check(len(block)==n,"truncated layer")
        return block
    cache=[([],[]) for _ in range(16)]
    report=[]
    replay={}
    for e,(pos,num) in enumerate(trace.EVENTS):
        for layer in range(16):
            begin=offset
            check(get(16)==struct.pack("<4I",layer,pos,num,pos+num),"schedule")
            native=f32(get(num*24576))
            if not pos:check(get(64)==struct.pack("<3I52x",1,0,2),"map")
            chunk=[get(576*num) for _ in range(4)]
            k,v=cache[layer]
            del k[pos*4:]
            del v[pos*4:]
            check(len(k)==len(v)==pos*4,"stale or missing prefix")
            for idx in range(num):
                for g in range(4):
                    row=chunk[g][idx*576:idx*576+576]
                    check(row[544:]==bytes(32),"padding")
                    key,val=decode(row[:544])
                    k.append(key);v.append(val)
            check(get(64)==struct.pack("<6I40x",pos,num,4,3,8,3),"query")
            q=[]
            for _ in range(12*num):
                pair=get(576)
                check(pair[544:]==bytes(32),"query padding")
                q.extend(decode(pair[:544]))
            actual=f32(get(num*24576))
            dense=[y for i,x in enumerate(q) for y in evaluate(x,k,v,(i%24)//6,0,pos+1+i//24)]
            row=dict(event=e,layer=layer,block=4*layer+3,pos=pos,tokens=num,
                     vs_native=compare(native,actual),vs_dense=compare(dense,actual),
                     native_vs_dense=compare(dense,native),record_sha256=digest(data[begin:offset]))
            check(not any(row[name]["rejected"] for name in ("vs_dense","vs_native","native_vs_dense")),
                  f"numerics {e} {layer}")
            if e<5:replay[(pos,layer)]=row["record_sha256"]
            else:check(replay[(pos,layer)]==row["record_sha256"],"nonidentical replay inputs or output")
            report.append(row)
    check(offset==len(data),"trailing bytes")
    return dict(steps=report,words=sum(r["vs_native"]["words"] for r in report),
                max_abs_native=max(r["vs_native"]["max_abs"] for r in report),
                max_abs_dense=max(r["vs_dense"]["max_abs"] for r in report),
                prefix_equal_records=64)
def compare_logits(cpu,out):
    ref=vocabulary(cpu,16,4,8,8,"cpu")
    model=vocabulary(out,16,4,8,8,"pa")
    check(ref["logits_sha256"]==pins["first.f32"] and
          model["input_sha256"]==ref["input_sha256"]==pins["input.i32"],"fixture")
    a,b=[f32((path/"first.f32").read_bytes()) for path in (cpu,out)]
    positions=[]
    for i in range(4):
        x,y=[v[i*248320:(i+1)*248320] for v in (a,b)]
        diff=[m-n for m,n in zip(x,y)]
        norm=lambda t:math.sqrt(math.fsum(v*v for v in t))
        positions.append(dict(step=i,conditioned_on_same_tokens=ref["tokens"][:i]==model["tokens"][:i],
              changed=sum(d!=0 for d in diff),max_abs=max(map(abs,diff)),rel_l2=norm(diff)/norm(x),
              cosine=math.fsum(m*n for m,n in zip(x,y))/norm(x)/norm(y)))
    return dict(cpu=ref,model=model,same_logits=a==b,same_tokens=ref["tokens"]==model["tokens"],
                same_content=ref["output_sha256"]==model["output_sha256"],positions=positions)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--cpu",type=Path)
    p.add_argument("--mock",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=dict(trace=trace.verify(a.root,True),layers=rows(a.root),device_provenance_checked=False)
    if a.cpu: result["vocab"]=compare_logits(a.cpu,a.root/"outputs")
    if a.mock:
        result["vs_mock"]={name:(a.mock/name).read_bytes()==(a.root/name).read_bytes()
                           for name in ("layers.bin","outputs/first.f32","outputs/reuse.f32","outputs/input.i32")}
    if a.output:
        with a.output.open("x") as f: json.dump(result,f,indent=2)
        del result["layers"]["steps"]
    print(json.dumps(result,indent=2))
