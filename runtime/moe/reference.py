"""Independent scalar replay of GGML IQ1_S/IQ2_XXS x Q8_K with x86 lane order.

The only GGML input used by this implementation is the original grid data
in ggml-common.h. No code is executed from the source checkout.
"""
import math
import re
import struct
from hashlib import sha256
if __package__:
    from .dispatch import IQ, f32, require, run
else:
    from dispatch import IQ, f32, require, run


def grids(header):
    source = header.read_bytes()
    require(sha256(source).hexdigest() == "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
            "unexpected GGML table source")
    def table(key, length):
        section = source.decode().split("GGML_TABLE_BEGIN(uint64_t, " + key + ",", 1)[1]
        words = re.findall("0x[0-9a-fA-F]+", section.split("GGML_TABLE_END()", 1)[0])
        require(len(words) == length, "grid length")
        return [struct.unpack("<8b", int(w, 16).to_bytes(8, "little")) for w in words]
    return table("iq1s_grid", 2048), table("iq2xxs_grid", 256)


def q8_k(row):
    require(len(row) and len(row) % 256 == 0, "Q8_K block extent")
    blocks = []
    for i in range(0, len(row), 256):
        values = tuple(map(f32, row[i:i+256]))
        peak = max(values, key=abs)
        inv = f32(-127 / peak) if peak else 0.
        scale = f32(1. / inv) if peak else 0.
        q = [min(127, round(f32(inv*x))) for x in values]
        blocks.append((scale, q, [sum(q[j:j+32]) for j in range(0, 256, 32)]))
    return blocks


def project(weights, row, n, kind, tables):
    require(kind in ("IQ1_S", "IQ2_XXS"), "unknown projection")
    iq1 = kind == "IQ1_S"
    stride = 50 if iq1 else 66
    blocks = q8_k(row)
    require(len(weights) == len(blocks)*n*stride, "projection extent")
    grid = tables[0 if iq1 else 1]
    out, offset = [], 0
    for _ in range(n):
        acc, bias = [0.] * 8, 0.
        for scale, q, sums in blocks:
            d = f32(scale * struct.unpack_from("<e", weights, offset)[0])
            lanes, correction = [0] * 8, 0
            if iq1:
                high = struct.unpack_from("<8H", weights, offset + 34)
            for g in range(8):
                base = offset + 2 + g * (4 if iq1 else 8)
                if iq1:
                    bits = high[g]
                    factor = 2 * ((bits >> 12) & 7) + 1
                    correction += (-1 if bits & 32768 else 1) * factor * sums[g]
                else:
                    bits = struct.unpack_from("<I", weights, base+4)[0]
                    factor = 2 * (bits >> 28) + 1
                for j in range(4):
                    code = weights[base+j]
                    if iq1:
                        w = grid[code | (((bits >> (3*j)) & 7) << 8)]
                    else:
                        signs = (bits >> (7*j)) & 127
                        signs |= (signs.bit_count() & 1) << 7
                        w = [(-v if signs & (1 << k) else v) for k, v in enumerate(grid[code])]
                    k = g * 32 + j * 8
                    lanes[2*j] += factor * (q[k]*w[0] + q[k+1]*w[1] + q[k+2]*w[2] + q[k+3]*w[3])
                    lanes[2*j+1] += factor * (q[k+4]*w[4] + q[k+5]*w[5] + q[k+6]*w[6] + q[k+7]*w[7])
            acc = [f32(x + d*v) for x, v in zip(acc, lanes)]
            bias = f32(bias + d*correction)
            offset += stride
        h = [f32(acc[j]+acc[j+4]) for j in range(4)]
        total = f32(f32(h[0]+h[2]) + f32(h[1]+h[3]))
        out.append(f32(total + .125*bias if iq1 else .125*total))
    return out


def metrics(actual, expected, max_abs=2e-6, max_relative=1e-5):
    require(len(actual) == len(expected) and len(actual), "reference length")
    delta = [f32(a) - f32(b) for a, b in zip(actual, expected)]
    worst = max(map(abs, delta))
    rel = math.sqrt(math.fsum(d*d for d in delta) / max(math.fsum(v*v for v in expected), 1e-30))
    require(worst <= max_abs and rel <= max_relative, f"reference error abs={worst}, relative L2={rel}")
    return dict(words=len(delta), different_bits=sum(struct.pack("<f", a) != struct.pack("<f", b)
                for a, b in zip(actual, expected)), max_abs=worst, relative_l2=rel)


def evaluate(p, fixture, header, verify, ids, target):
    tables = grids(header)
    files = {}
    for op in ("gate", "up", "down"):
        for suffix in ("ids", "input", "output", "weights"):
            name = "code." + op + "." + suffix
            files[op, suffix] = verify(name, (fixture / name).read_bytes())
        require(list(struct.unpack("<8i", files[op, "ids"])) == ids, "projection IDs")
    def slot(op, key, idx):
        data = files[op, key]
        size = len(data)//8
        return data[size*idx:size*(idx+1)]
    def floats(op, key, idx):
        data = slot(op, key, idx)
        return struct.unpack("<%df" % (len(data)//4), data)
    checks = {}
    def worker(batch):
        e = batch.expert
        require(e.formats == IQ and len(batch.items) == 1, "unexpected reference batch")
        idx = ids.index(e.id)
        gate, up, down = [slot(k, "weights", idx) for k in ("gate", "up", "down")]
        require(sha256(gate+up+down).hexdigest() == e.digest, "expert material")
        x = floats("gate", "input", idx)
        require(x == floats("up", "input", idx) == floats("gate", "input", 0), "shared activation")
        g = project(gate, x, 512, IQ[0], tables)
        u = project(up, x, 512, IQ[1], tables)
        z = [f32(a * f32(b / f32(1. + f32(math.exp(-b))))) for a, b in zip(u, g)]
        z_ref = floats("down", "input", idx)
        y = project(down, z, 2048, IQ[2], tables)
        y_ref = floats("down", "output", idx)
        isolated = project(down, z_ref, 2048, IQ[2], tables)
        checks[e.id] = dict(gate=metrics(g, floats("gate", "output", idx)),
                            up=metrics(u, floats("up", "output", idx)),
                            swiglu=metrics(z, z_ref), isolated_down=metrics(isolated, y_ref),
                            chained_down=metrics(y, y_ref))
        require(all(checks[e.id][op]["different_bits"] == 0
                    for op in ("gate", "up", "isolated_down", "chained_down")),
                "non-bitwise projection")
        return [y]
    y, = run(p, {("reference", None): worker})
    require(struct.pack("<2048f", *y) == target, "non-bitwise chained reduction")
    return dict(contract="original IQ x Q8_K independent scalar CPU, x86 reduction order",
                header_sha256=sha256(header.read_bytes()).hexdigest(), per_expert=checks,
                chained_sum=metrics(y, struct.unpack("<2048f", target)),
                chained_sha256=sha256(struct.pack("<2048f", *y)).hexdigest())
