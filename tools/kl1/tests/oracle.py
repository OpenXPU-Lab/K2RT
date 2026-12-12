"""Independent scalar reference; never linked to the runner."""
from pathlib import Path
import random
import struct

def unpack(source):
    return list(struct.unpack(f"{len(source)}b", source))

def pack(values):
    return struct.pack(f"{len(values)}b", *values)

def dot(x, w):
    return [sum(a * b for a, b in zip(x, w[i:i+len(x)])) for i in range(0, len(w), len(x))]

def quant(a, shift):
    value, rem = divmod(abs(a), 2 ** shift)
    value += 2 * rem >= 2 ** shift
    return max(-128, min(127, -value if a < 0 else value))

def reference(x, w1, shifts, w2):
    assert (len(x),len(w1),len(shifts),len(w2)) == (64,4096,64,2048)
    assert all(4 <= s <= 12 for s in shifts)
    tmp = [quant(a,s) for a,s in zip(dot(x,w1), shifts)]
    return pack(tmp), struct.pack("<32i", *dot(tmp,w2))

def data():
    gen = random.Random(113207)
    vector = lambda size: [gen.randrange(-128,128) for _ in range(size)]
    x, w1, w2 = vector(64), vector(4096), vector(2048)
    x[:3] = [1,-128,127]
    shifts = [4+i%9 for i in range(64)]
    for i,v in enumerate([8,-8,7,-7,9,-9,24,-24]):
        w1[64*i:64*(i+1)] = [v] + [0]*63
        shifts[i] = 4
    for i,v in ((8,-128),(9,127)):
        w1[64*i:64*(i+1)] = [0,v] + [0]*62
        shifts[i] = 4
    return x, w1, shifts, w2

if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "fixture"
    x,w1,shifts,w2 = data()
    results = []
    for name,values in (("base",x), ("changed",[-1,127,-128]+x[3:])):
        folder = root / name
        folder.mkdir(parents=True,exist_ok=True)
        tmp,y = reference(values,w1,shifts,w2)
        if name == "base":
            assert unpack(tmp)[:10] == [1,-1,0,0,1,-1,2,-2,127,-128]
        results.append((tmp,y))
        for file,blob in {"x.bin":pack(values), "w1.bin":pack(w1), "shifts.bin":bytes(shifts),
                          "w2.bin":pack(w2), "tmp.expected":tmp, "y.expected":y}.items():
            (folder / file).write_bytes(blob)
    assert all(a!=b for a,b in zip(*results))
    print("PASS changed intermediate and final, ties, near-ties and both saturation limits")
