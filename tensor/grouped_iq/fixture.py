"""Private IQ2_XXS x Q8_K block ABI and frozen differential fixture."""
from hashlib import sha256
import os
from pathlib import Path
import collections
import json
import re
import struct
import sys

SRC = Path(__file__).resolve().parents[2]
BUILD = SRC.parent
EVIDENCE = BUILD / "evidence/grouped_iq"
GRID = "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54"
BASES = [0x1100020000, 0x2280000040, 0x33fffc0000]

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def sha(blob):
    return sha256(blob).hexdigest()

def check_views(bases, sizes):
    check(len(bases) == len(sizes) == 3, "view count")
    for i,(b,n) in enumerate(zip(bases,sizes)):
        check(type(b) is int and type(n) is int and n > 0 and not n%64 and b>64 and
              b%64 == 0 and b+n+64 < 2**64 and (b-64)>>32 == (b+n+63)>>32, "guarded view")
        for j in range(i):
            check(b+n+128<=bases[j] or bases[j]+sizes[j]+128<=b,"guard overlap")

def validate(req, arena, y_bytes, bases=BASES):
    check(type(req) is type(arena) is bytes and len(req)==7232,"request")
    nt,*perm = struct.unpack_from("<9I",req)
    check(1<=nt<=64 and sorted(perm)==list(range(8)) and not any(req[36:64]),"descriptor")
    check(len(arena)==nt*33792 and y_bytes==nt*1024,"extents")
    check_views(bases,[len(req),len(arena),y_bytes])
    check(sha(req[64:2112])==GRID,"codebook")
    for slot in range(8):
        start=2112+slot*640
        check(not any(req[start+584:start+640]),"padding")
        for block in (start,start+292):
            scale,*q=struct.unpack_from("<f256b16h",req,block)
            check(scale==0 or 2**-40<=abs(scale)<=2**24,"Q8_K scale")
            check(-128 not in q[:256] and (scale!=0 or not any(q[:256])),"Q8_K domain")
            check(q[256:]==[sum(q[i:i+16]) for i in range(0,256,16)],"Q8_K sums")
    for offset in range(0,len(arena),66):
        check(struct.unpack_from("<H",arena,offset)[0]<0x7c00,"nonnegative finite IQ2 scale")
    return nt,perm

def encode(grid, activations, routes, slabs):
    """One M1 top-8 group. Slabs keyed by real ID, output stays in selection order."""
    check(len(routes)==len(set(routes))==len(slabs)==len(activations)==8 and
          all(type(i) is int and 0<=i<2**31 for i in routes) and set(routes)==set(slabs),"routing")
    check(all(len(q)==584 for q in activations),"Q8_K width")
    physical=sorted(slabs)
    nt=len(slabs[physical[0]])//4224
    check(1<=nt<=64 and all(len(s)==4224*nt for s in slabs.values()),"slab rows")
    req=struct.pack("<9I28x",nt,*(physical.index(i) for i in routes))+grid
    req+=b"".join(q+bytes(56) for q in activations)
    arena=b"".join(slabs[i] for i in physical)
    validate(req,arena,nt*1024)
    return req,arena

def reject_tests(req,w):
    def put(x,i,b):
        return x[:i]+b+x[i+len(b):]
    trials=[(req[:-1],w,1024),(req,w[:-1],1024),(req,w,960)]
    for i,b in [(0,b"\0"),(0,b"A"),(4,b"\x08"),(4,req[8:12]),(36,b"\1"),
                (64,b"\0"),(2112,b"\0\0\x80\x7f"),(2112,b"\1\0\0\0"),
                (2116,b"\x80"),(2112+260,bytes([req[2112+260]^1])),(7231,b"\1")]:
        trials.append((put(req,i,b),w,1024))
    for h in (0x8001,0x7c00,0x7fff):
        trials.append((req,put(w,len(w)-66,struct.pack("<H",h)),1024))
    for base in [0,64,-64,True,129,2**64,2**64-128,2**32-64,BASES[1]-7232-64,BASES[1]]:
        trials.append((req,w,1024,[base]+BASES[1:]))
    for trial in trials:
        try: validate(*trial)
        except ValueError: continue
        raise AssertionError("invalid request accepted")
    return len(trials)

def fixture(out):
    sys.path.insert(0,str(SRC/"runtime/moe"))
    from reference import grids,project,f32
    from iq_native import pack
    frozen=Path(os.environ["K2RT_EXPERT_FIXTURE"]).resolve(strict=True)
    manifest=(frozen/"raw.sha256").read_bytes()
    check(sha(manifest)=="6ea011902e786f5bc4ee3a81d6ae297f977b697cedfc18778ccd5da0bc8af98d","frozen manifest")
    def get(name):
        name="code."+name
        raw=(frozen/name).read_bytes()
        check(sha(raw)+"  ./"+name in manifest.decode().splitlines(),name)
        return raw
    routes=struct.unpack("<8i",get("down.ids"))
    audit=(BUILD/"evidence/device/qwen-h-01/qwen/stderr").read_bytes()
    check(sha(audit)=="1a632d8f4389da68e8948cad3a0c8b80d652bc4264238e2120aabd19d3f78986","H audit")
    rows=re.findall(r"K2IQ name=(\S+) type=(\d+) tokens=(\d+) words=(\d+) unique=\d+ shared=\d+ ids=([\d,]+)",audit.decode(errors="replace"))
    hits=collections.Counter()
    for name,kind,tokens,words,ids in rows:
        hits[kind]+=int(words)
    chosen=[i for i in rows if i[0]=="blk.0.ffn_down_exps.weight" and i[1:3]==("16","1")]
    check(len(rows)==960 and tuple(map(int,chosen[0][4].split(",")))==routes,"first decode route")
    down=set(i[0] for i in rows if "_down_" in i[0] and i[1]=="16")
    check(len(down)==32 and hits.most_common()[0][0]=="16","projection selection")
    tables=grids(Path(os.environ["K2RT_GGML_HEADER"]).resolve(strict=True))
    grid=b"".join(map(bytes,tables[1]))
    inputs=get("down.input")
    weights=get("down.weights")
    recorded=get("down.output")
    scores=struct.unpack("<8f",get("route.output"))
    acts,ys=[],[]
    for i in range(8):
        row=struct.unpack_from("<512f",inputs,2048*i)
        acts.append(pack(row))
        ys.append(project(weights[i*270336:(i+1)*270336],row,2048,"IQ2_XXS",tables))
    check(b"".join(struct.pack("<2048f",*y) for y in ys)==recorded,"down words")
    summed=[0.]*2048
    for score,y in zip(scores,ys):
        summed=[f32(a+f32(score*b)) for a,b in zip(summed,y)]
    check(struct.pack("<2048f",*summed)==get("sum.output"),"ordered reduction")
    report=dict(device=False,fixture=str(frozen.relative_to(BUILD.parent)),manifest=sha(manifest),
                projection="blk.0.ffn_down_exps.weight",H_audit=sha(audit),H_projections=len(rows),
                H_output_words=hits,H_type16_down_layers=len(down),routes=routes,physical=sorted(routes),
                scores=scores,oracle_identical_words=len(recorded)//4,ordered_sum_words=2048,
                q8_scales=[struct.unpack_from("<f",a,i)[0] for a in acts for i in (0,292)],
                sha256={})
    out.mkdir(exist_ok=False,parents=True)
    for prefix,n in [("",32),("full-",2048)]:
        slabs={id:weights[i*270336:i*270336+n*132] for i,id in enumerate(routes)}
        req,w=encode(grid,acts,routes,slabs)
        gold=b"".join(struct.pack("<%df"%n,*y[:n]) for y in ys)
        if n==32:
            report.update(rejected=reject_tests(req,w),permutation=validate(req,w,len(gold))[1])
        for stem,blob in zip(("request","arena","result"),(req,w,gold)):
            key=prefix+stem+".bin"
            (out/key).write_bytes(blob)
            report["sha256"][key]=sha(blob)
    (out/"fixture.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    check(sys.argv[1].isalnum(),"label")
    fixture(EVIDENCE/sys.argv[1])
