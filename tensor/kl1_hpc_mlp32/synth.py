"""Dependency-free deterministic compact Q4_0 input for offline MLP32."""
from array import array
from hashlib import sha256, shake_256
import json
from struct import iter_unpack, pack
from sys import byteorder

H, I = 3584, 18944
SEEDS = {
    "base": b"k2hpc.mlp32.synthetic.v1/base",
    "held": b"k2hpc.mlp32.synthetic.v1/held",
}


def stream(seed, label, size):
    return shake_256(seed+b"/"+label).digest(size)


def compact(seed, role, k, n):
    w, s = bytearray(), bytearray()
    groups = k//32
    for index in range(n//32):
        domain = role+b"/"+pack("<I", index)
        w.extend(stream(seed, domain+b"/w", groups*512))
        random = stream(seed, domain+b"/s", groups*32*2)
        words = array("H")
        words.frombytes(random)
        if byteorder != "little":
            words.byteswap()
        # Two normal exponent bins, independent sign and all ten fraction bits.
        words = array("H", ((v & 0x83ff) | (0x1800 if v & 0x400 else 0x1400)
                            for v in words))
        if byteorder != "little":
            words.byteswap()
        s.extend(words.tobytes())
    return bytes(w), bytes(s)


def generate(case):
    """Return x, gw, gs, uw, us, dw, ds as little-endian wire buffers."""
    seed = SEEDS[case]
    raw = stream(seed, b"x", 2*H)
    # Exact binary32 dyadics in [-0.75, 0.75], with signs on each side of zero.
    x = b"".join(pack("<f", (word%6145-3072)/4096)
                 for (word,) in iter_unpack("<H",raw))
    gw, gs = compact(seed,b"g",H,I)
    uw, us = compact(seed,b"u",H,I)
    dw, ds = compact(seed,b"d",I,H)
    return dict(x=x,gw=gw,gs=gs,uw=uw,us=us,dw=dw,ds=ds)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=SEEDS)
    args = parser.parse_args()
    by = {key:dict(bytes=len(value),sha256=sha256(value).hexdigest())
          for key,value in generate(args.case).items()}
    print(json.dumps(by,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
