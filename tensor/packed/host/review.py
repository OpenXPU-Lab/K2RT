"""Offline review. Coordinates are recovered from a verified trace, never used for device access."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from verify_packed import verify, check, GOLD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import read_obj, run


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def compare_payloads(bundle, evidence):
    ptq=(bundle/"bonsai.ptq").read_bytes()
    i4=(bundle/"repacked-i4.bin").read_bytes()
    x=(bundle/"x.bin").read_bytes()
    y=(bundle/"expected.bin").read_bytes()
    check([len(q) for q in (ptq,i4,x,y)]==[35840,87040,5120,1024], "extents")
    check(sha256(ptq).hexdigest()=="f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4","sample pin")
    check(sha256(x).hexdigest()=="8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37","input pin")
    check(sha256(y).hexdigest()==GOLD,"output pin")
    check(sha256(i4).hexdigest()=="826119c1fed5f6d1697d7cbdb0656e670939ee1d7b90622b29dc7aae803c5322","INT4 pin")
    # Verify corresponding digits without materializing a dequantized row.
    hist=Counter()
    scales=set()
    reference=bytearray(1024)
    for r in range(32):
        total=0.0
        for group in range(40):
            offset=40*r+group
            p=ptq[28*offset:28*(offset+1)]
            q=i4[68*offset:68*(offset+1)]
            check(p[26:]==q[64:66] and q[66:]==b"\0\0", "scale or padding")
            bits=int.from_bytes(p[26:],"little")
            check(bits<0x7c00,"negative or nonfinite scale")
            exponent,mantissa=divmod(bits,1024)
            scale=(1024+mantissa)*2.0**(exponent-25) if exponent else mantissa*2.0**-24
            scales.add(bits)
            dot=0
            for i in range(128):
                start,width,pos=(0,16,i) if i<80 else (16,8,i-80) if i<120 else (24,2,i-120)
                digit,lane=divmod(pos,width)
                trit=(p[start+lane]*3**(digit+1)//256)%3-1
                nibble=(q[i//2]>>(4*(i%2)))&15
                weight=nibble-16 if nibble>=8 else nibble
                check(weight==trit,"repack digit")
                hist[trit]+=1
                value=x[128*group+i]
                dot+=weight*(value-256 if value>=128 else value)
            total=f32(total+f32(dot*scale))
        struct.pack_into("<f",reference,64*(r//2)+4*(r%2),total)
    check(reference==y,"reference")
    values=[struct.unpack_from("<f",y,64*(i//2)+4*(i%2))[0] for i in range(32)]
    check(values==json.loads((evidence/"oracle.json").read_text())["values"], "published values")
    return dict(trits=dict(hist),distinct_scales=len(scales),groups=1280,values=values,
                output_sha256=sha256(reference).hexdigest())


def review(bundle,evidence,folder,mode,kind):
    report=verify(folder,mode,kind)
    payloads=report["receipt"]["payloads"]
    code=(bundle/(kind+".bin")).read_bytes()
    prog,meta=read_obj(evidence,kind)
    check(sha256(code).hexdigest()==meta["sha256"],"image")
    check(meta["padded_bytes"]+128==report["receipt"]["physical"][0],"code extent")
    x=(bundle/"x.bin").read_bytes()
    w=(bundle/("bonsai.ptq" if kind=="ptq" else "repacked-i4.bin")).read_bytes()
    expected=(bundle/"expected.bin").read_bytes()
    out=bytearray([204])*1024
    pair=meta["pair_bytes"]
    steps=0
    for c in range(4):
        for k in range(16):
            dma,count=run(prog,meta["stack"],c,k,(x,w,out),payloads[1:])
            steps+=count
            worker=4*c+k
            needed=[[0,0,5120],[1,worker*pair,pair],[2,64*worker,64]] if k<4 else []
            check([d[:3] for d in dma]==needed,"worker DMA")
    check(out==expected,"replayed output")
    if mode=="run":
        check(out==(folder/"y.bin").read_bytes(), "device output")
        path=next((folder/name for name in ("stdout","stdout.log","stdout.txt") if (folder/name).is_file()),None)
        if path:
            lines=[line for line in path.read_text().splitlines() if line.startswith("row=")]
            check(lines==[f"row={i} actual={v:.9g} reference={v:.9g}" for i,v in enumerate(report["values"])],"stdout")
    return dict(trace=report, image=meta, simulated_steps=steps, checked_workers=64,
                simulated_dma_count=48,high_address_words=[v>>32 for v in payloads])


if __name__=="__main__":
    bundle,evidence=map(Path,sys.argv[1:3])
    rows=[]
    for s in sys.argv[3:]:
        mode,kind,folder=s.split(",",2)
        rows.append(review(bundle,evidence,Path(folder),mode,kind))
    print(json.dumps(dict(reference=compare_payloads(bundle,evidence), cases=rows),indent=2))
