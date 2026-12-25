"""Independent ggml staged decoder and binary32, group-ordered oracle."""
from hashlib import sha256
from pathlib import Path
import json
import math
import random
import struct
import sys

PIN = 'f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4'
K, ROWS = 5120, 32

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def trits(block):
    # ggml dequantize_row_ptq1_0: staged, digit-major 16/8/2.
    return [(((block[j] * power) % 256) * 3 // 256) - 1
            for start, end, digits in [(0,16,5), (16,24,5), (24,26,4)]
            for power in (1,3,9,27,81)[:digits] for j in range(start,end)]

def project(w, x, i4=False, fault=None):
    size = 68 if i4 else 28
    require(len(w)==size*40*ROWS and len(x)==K, 'length')
    values = struct.unpack('<5120b', x)
    result = bytearray(1024)
    for row in range(ROWS):
        acc = 0.0
        for g in range(40):
            start = (row*40+g)*size
            b = w[start:start+size]
            if i4:
                require(b[66:]==bytes(2), 'INT4 padding')
                q = [((v >> s & 15) + 8) % 16 - 8 for v in b[:64] for s in (0,4)]
                scale = struct.unpack_from('<e', b, 64)[0]
            else:
                q = trits(b)
                scale = struct.unpack_from('<e', b, 26)[0]
            # The kernel treats h as an unsigned magnitude. Reject -0 as well.
            require(math.isfinite(scale) and math.copysign(1,scale)>0, 'scale')
            if fault == 'layout':
                q = q[::-1]
            if fault == 'scale' and g:
                scale = first
            if not g:
                first = scale
            dot = sum(a*v for a,v in zip(q, values[128*g:128*(g+1)]))
            acc = f32(acc + f32(scale*dot))
        struct.pack_into('<f', result, (row//2)*64+(row%2)*4, acc)
    return bytes(result)

def repack(w):
    for i in range(0, len(w), 28):
        q = trits(w[i:i+28])
        yield bytes((a&15) | ((b&15)<<4) for a,b in zip(q[::2],q[1::2])) + w[i+26:i+28] + bytes(2)

def main(src, out):
    w = src.read_bytes()
    require(sha256(w).hexdigest()==PIN, 'sample sha256')
    rng = random.Random(231205)
    x = bytes(rng.randrange(256) for _ in range(K))
    y = project(w, x)
    i4 = b''.join(repack(w))
    require(project(i4,x,True)==y, 'repack')
    bad = {f: sum(a!=b for a,b in zip(struct.unpack('<256I',y),
                                     struct.unpack('<256I',project(w,x,fault=f))))
           for f in ('scale','layout')}
    require(min(bad.values())>0, 'negative control')
    for name, data in [('x',x),('expected',y),('repacked-i4',i4)]:
        (out/(name+'.bin')).write_bytes(data)
    # Exercise full nibble range, extreme activations and finite FP16 scales.
    scales = [0,1,1023,1024,15360,31743]
    for mode in ('ptq','i4'):
        synth = bytearray()
        for g in range(1280):
            synth.extend(rng.randrange(256) for _ in range(26 if mode=='ptq' else 64))
            synth.extend(struct.pack('<H',scales[g%len(scales)]))
            if mode=='i4':
                synth.extend(bytes(2))
        (out/(mode+'.stress')).write_bytes(synth)
        (out/(mode+'.gold')).write_bytes(project(synth,x,mode=='i4'))
    print(json.dumps(dict(sample_sha256=PIN,input_sha256=sha256(x).hexdigest(),
        expected_sha256=sha256(y).hexdigest(),negative_changed_rows=bad,
        values=[struct.unpack_from('<f',y,64*(r//2)+4*(r%2))[0] for r in range(ROWS)])))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
