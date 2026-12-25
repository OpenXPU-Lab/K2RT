"""Independent x86 arithmetic, grouped reuse and real captured expert checks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import re
import statistics
import struct
from time import perf_counter_ns

if __package__:
    from .dispatch import CPU, IQ, IQ_BYTES, IQ_FORMATS, Expert, Endpoint, plan, run, f32, require
    from .iq_native import GroupedIQ, IQWorker, pack
    from .reference import grids, q8_k
else:
    from dispatch import CPU, IQ, IQ_BYTES, IQ_FORMATS, Expert, Endpoint, plan, run, f32, require
    from iq_native import GroupedIQ, IQWorker, pack
    from reference import grids, q8_k


def floats(data):
    return struct.unpack("<%df" % (len(data)//4), data)


def extra_reference(kind, data, row, tables):
    # Independent scalar implementations for the two additional model formats.
    def hsum(x):
        half = [f32(x[i]+x[i+4]) for i in range(4)]
        return f32(f32(half[0]+half[2])+f32(half[1]+half[3]))
    m = kind == "IQ1_M"
    acc, corr = [0.]*8, [0.]*8
    for block_id, (scale, q, _) in enumerate(q8_k(row)):
        w = data[block_id*IQ_BYTES[kind]:]
        if m:
            scales = struct.unpack_from("<4H",w,48)
            bits = sum((v>>12)<<(4*i) for i,v in enumerate(scales))
            raw = struct.pack("<H",bits)
        else:
            raw = w[:2]
        d = f32(struct.unpack("<e", raw)[0]*scale)
        lanes, shift = [0]*8, [0]*8
        for j in range(32):
            if m:
                high = (w[32+j//2] >> (4*(j%2))) & 15
                code = w[j] + 256*(high%8)
                grid = tables[0][code]
                gain = 1+2*((scales[j//8] >> (3*((j//2)%4))) & 7)
                signs = 0
            else:
                word = struct.unpack_from("<H",w,2+2*j)[0]
                grid = tables[1][word%512]
                signs = word >> 9
                signs |= (signs.bit_count()%2) << 7
                gain = 1+2*((w[66+j//4] >> (4*((j//2)%2))) & 15)
            for i in range(8):
                lane = (8*j+i)//4 % 8
                digit = q[8*j+i]
                lanes[lane] += gain*digit*grid[i]*(-1 if signs & (1<<i) else 1)
                if m:
                    shift[lane] += gain*digit*(-1 if high >= 8 else 1)
        acc = [f32(a + d*b) for a,b in zip(acc,lanes)]
        corr = [f32(a + d*b) for a,b in zip(corr,shift)]
    return f32(hsum(acc)+0.125*hsum(corr) if m else 0.125*hsum(acc))


def test_extra(engine, header):
    table = grids(header)[0]
    section = header.read_text().split("GGML_TABLE_BEGIN(uint64_t, iq2xs_grid,",1)[1]
    grid = [struct.unpack("<8b",int(v,16).to_bytes(8,"little"))
            for v in re.findall("0x[0-9a-fA-F]+",section.split("GGML_TABLE_END()",1)[0])]
    require(len(grid) == 512, "IQ2_XS grid")
    rng = random.Random(73)
    rows = [[rng.uniform(-1,1) for _ in range(512)] for _ in range(7)]
    rows[0] = [0.]*512
    words = {}
    for kind in ("IQ1_M","IQ2_XS"):
        data = []
        for _ in range(11):
            weight = bytearray()
            for b in (0x3456,0x395b):
                w = bytearray(rng.randbytes(IQ_BYTES[kind]))
                if kind == "IQ1_M":
                    for j in range(4):
                        w[49+2*j] = (w[49+2*j]&15) | (((b >> (4*j)) & 15)<<4)
                else:
                    w[:2] = struct.pack("<H", b)
                weight.extend(w)
            data.append(weight)
        got = engine.project(kind,b"".join(data),list(map(pack,rows)),11,512)
        for r,out in zip(rows,got):
            expected = [extra_reference(kind,w,r,(table,grid)) for w in data]
            require(bytes(out) == struct.pack("<11f",*expected), kind+" scalar mismatch")
        words[kind] = len(rows)*len(data)
    return words


def evaluate(library, header, fixture):
    raw = (fixture/"raw.sha256").read_bytes()
    require(sha256(raw).hexdigest() == "6ea011902e786f5bc4ee3a81d6ae297f977b697cedfc18778ccd5da0bc8af98d",
            "unexpected fixture index")
    pins = {name[2:]:h for h,name in (line.split() for line in raw.decode().splitlines())}
    def load(name):
        key = "code." + name
        data = (fixture/key).read_bytes()
        require(sha256(data).hexdigest() == pins[key], "unexpected capture " + key)
        return data
    ids = list(struct.unpack("<8i",load("gate.ids")))
    require(ids == [124,94,223,248,86,83,157,131], "expert identity")
    routes = [list(zip(ids,floats(load("route.output"))))]
    engine = GroupedIQ(library)
    extra = test_extra(engine,header)
    matrices = {eid: [] for eid in ids}
    sizes = {}
    bench = {}
    for stage,kind in zip(("gate","up","down"),IQ):
        weights = load(stage+".weights")
        require(load(stage+".ids") == load("gate.ids"), "projection routes")
        n,k = (2048,512) if stage=="down" else (512,2048)
        inputs = list(struct.iter_unpack("<%df"%k, load(stage+".input")))
        expected = load(stage+".output")
        require(len(inputs)==8 and len(expected)==8*n*4, "projection lengths")
        flat = []
        for i,eid in enumerate(ids):
            w = weights[i*(len(weights)//8):(i+1)*(len(weights)//8)]
            matrices[eid].append(w)
            y, = engine.project(kind,w,[pack(inputs[i])],n,k)
            flat.append(bytes(y))
        require(b"".join(flat) == expected, stage + " full native mismatch")
        sizes[stage] = 8*n
        # The same real matrix and four distinct derived input rows isolate
        # reuse cost from thread creation, re-quantization, and file I/O.
        xs = [pack(inputs[0][i:]+inputs[0][:i]) for i in range(4)]
        singles = lambda: [engine.project(kind,w,[x],n,k)[0] for x in xs]
        grouped = lambda: engine.project(kind,w,xs,n,k)
        require(list(map(bytes,singles())) == list(map(bytes,grouped())), "M4 vs M1")
        for invalid in [xs[0][:-1], xs[0][:4]+b"\x80"+xs[0][5:],
                        xs[0][:260]+bytes([xs[0][260]^1])+xs[0][261:]]:
            try:
                engine.project(kind,w,[invalid],n,k)
            except ValueError:
                continue
            raise ValueError("bad Q8_K accepted")
        pairs = []
        for i in range(18):
            order = "AB" if i%2==0 else "BA"
            times = {}
            for key in order:
                t = perf_counter_ns()
                (singles if key == "A" else grouped)()
                times[key] = perf_counter_ns()-t
            pairs.append(dict(order=order,**times))
        bench[stage] = dict(pairs_ns=pairs,median_ratio={order:statistics.median(
            p["B"]/p["A"] for p in pairs if p["order"]==order) for order in ("AB","BA")})
    experts = [Expert(eid,sha256(b"".join(matrices[eid])).hexdigest(),IQ,2048,512) for eid in ids]
    host = Endpoint("host",None,8<<20,CPU)
    x = floats(load("gate.input"))[:2048]
    target = load("sum.output")
    for count in (1,7):
        p = plan(routes*count,experts,[host])
        y = run(p,{host.key:IQWorker(host.key,engine,[x]*count,matrices)})
        require(len(y)==count and all(struct.pack("<2048f",*row)==target for row in y),"end-to-end sum")
    return dict(scope="offline CPU component, one captured L0 route, M7 repeats it",
                platform=platform.platform(),cpu=next((l.split(":",1)[1].strip() for l in
                Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),None),
                library_sha256=sha256(library.read_bytes()).hexdigest(),
                fixture_sha256=sha256(raw).hexdigest(),header_sha256=sha256(header.read_bytes()).hexdigest(),
                real_route=routes[0],real_projection_exact_words=sizes,
                chained_final_exact_words=2048,sum_sha256=sha256(target).hexdigest(),
                extra_synthetic_exact_words=extra,grouped_repeated_route_rows=7,
                microbenchmark="M4 derived rotations B vs four M1 A, same single expert, Q8 packed; includes Python FFI",
                benchmark=bench)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("library","header","fixture"):
        ap.add_argument(name,type=Path)
    print(json.dumps(evaluate(**vars(ap.parse_args())), indent=2))
