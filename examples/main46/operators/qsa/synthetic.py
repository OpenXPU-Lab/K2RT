"""Generate synthetic QSA contract inputs and independent FP64 references."""
from hashlib import sha256
import math
from pathlib import Path
import struct
import sys

R, H, G, D, S = 8, 16, 2, 256, 32
FLOAT = struct.Struct("<f")
INPUT = {"q": R*H*D*4, "k": G*S*D*4, "v": G*D*S*4, "mask": R*S*4,
         "qkcfg": 192, "smcfg": 192, "pvcfg": 192}
OUTPUT = {"scores": H*R*S*4, "prob": H*R*S*4, "y": H*R*D*4}
PAYLOAD = dict(INPUT, **OUTPUT)
def digest(raw):
    return sha256(raw).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def f32(values):
    return struct.pack(f"<{len(values)}f", *values)


def unpack(raw, kind="f"):
    return struct.unpack(f"<{len(raw)//4}{kind}", raw)


def widen_half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def config(dims, a, b, y, *, mask=(0, 0, 0, 0), mask_ne=(1, 1, 1, 1), k=0, n=0, m=0, scale=0):
    raw = struct.pack("<32i5f3i", *dims, *a, *b, *y, *mask, *mask_ne,
                      0, 0, G, 1, k, n, m, 0, scale, 0, 0, 0, 0, 0, 0, 0)
    need(len(raw) == 160, "metadata struct")
    return raw.ljust(192, b"\0")


def analyze(actual, expected, role):
    y, ref = unpack(actual), unpack(expected)
    need(len(y) == len(ref) and all(math.isfinite(v) for v in y), f"{role} nonfinite or extent")
    diff = [abs(a-b) for a,b in zip(y, ref, strict=True)]
    # Absolute and relative bounds are independent. Padding and masked nulls
    # must additionally remain numerically zero.
    floor = {"scores": 1e-5, "prob": 4e-6, "y": 1e-5}[role]
    need(all(e <= floor + 4e-5*abs(b) for e,b in zip(diff,ref,strict=True)), f"{role} FP32 envelope")
    if role != "y":
        need(all(a == 0 for a,b in zip(y,ref,strict=True) if b == 0), f"{role} masked/padded nonzero")
    rel = math.sqrt(math.fsum(e*e for e in diff)/max(1e-30, math.fsum(b*b for b in ref)))
    need(rel <= 2e-5, f"{role} relative L2 envelope {rel}")
    return dict(max_abs=max(diff), relative_l2=rel, words=len(y))



def prepare(root):
    root.mkdir()
    # Deliberately low-magnitude distinct patterns. K and V round through F16.
    q = [[[(((h*7 + r*5 + d*3) % 23)-11)/31 for d in range(D)]
          for r in range(R)] for h in range(H)]
    key = [[[widen_half((((g*11 + r*17 + d*3) % 29)-14)/37) if r<R else 0.0
             for d in range(D)] for r in range(S)] for g in range(G)]
    value = [[[widen_half((((g*19 + r*13 + d*9) % 31)-15)/43) if r<R else 0.0
               for d in range(D)] for r in range(S)] for g in range(G)]
    score = [[[math.fsum(a*b for a,b in zip(qr,kr)) for kr in key[h//8]]
              for qr in group] for h,group in enumerate(q)]
    qstr=(4,D*4,D*R*4,D*R*H*4)
    sstr=(4,S*4,S*R*4,S*R*H*4)
    ystr=qstr
    kstr=(4,D*4,D*S*4,D*S*G*4)
    vstr=(4,S*4,S*D*4,S*D*G*4)
    files = {
        "q":f32([x for h in q for r in h for x in r]),
        "k":f32([x for h in key for r in h for x in r]),
        "v":f32([x for h in value for col in zip(*h) for x in col]),
        "qkcfg":config((S,R,H,1),kstr,qstr,sstr,k=D,n=S,m=R),
        "smcfg":config((S,R,H,1),sstr,(0,0,0,0),sstr,mask=(4,S*4,S*R*4,S*R*4),
                       mask_ne=(S,R,1,1),scale=1/16),
        "pvcfg":config((D,R,H,1),vstr,sstr,ystr,k=S,n=D,m=R),
        "scores_ref":f32([x for h in score for r in h for x in r]),
    }
    for arm in (0,1):
        allowed=[list(range(r+1)) if not arm or r!=R-1 else list(range(4)) for r in range(R)]
        files[f"mask{arm}"]=f32([0.0 if t in a else -math.inf for a in allowed for t in range(S)])
        pp, yy=[],[]
        for h,rows in enumerate(score):
            for row,live in zip(rows,allowed):
                peak=max(row[i] for i in live)
                exp={i:math.exp((row[i]-peak)/16) for i in live}
                mass=math.fsum(exp.values())
                prob=[exp.get(i,0.0)/mass for i in range(S)]
                pp.extend(prob)
                yy.extend(math.fsum(prob[i]*value[h//8][i][col] for i in live) for col in range(D))
        files[f"prob{arm}"]=f32(pp)
        files[f"y{arm}"]=f32(yy)
    for name,data in files.items():
        (root/f"{name}.bin").write_bytes(data)


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
