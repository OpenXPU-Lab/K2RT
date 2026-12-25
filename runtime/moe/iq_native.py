"""Bound CPU worker for unmodified GGUF IQ weights and block Q8_K activations."""
import ctypes as ct
from hashlib import sha256
import math
import struct

if __package__:
    from .dispatch import CPU, IQ_BYTES, IQ_FORMATS, f32, require
    from .reference import q8_k
else:
    from dispatch import CPU, IQ_BYTES, IQ_FORMATS, f32, require
    from reference import q8_k

TYPES = {"IQ1_S": 19, "IQ1_M": 29, "IQ2_XXS": 16, "IQ2_XS": 17}


def pack(row):
    blocks = []
    for scale, q, _ in q8_k(row):
        sums = [sum(q[j:j+16]) for j in range(0, 256, 16)]
        blocks.append(struct.pack("<f256b16h", scale, *q, *sums))
    return b"".join(blocks)


def swiglu(gate, up):
    def silu(g):
        return f32(g / f32(1. + f32(math.exp(-g)))) if g >= -88.72 else -0.
    return [[f32(v*silu(g)) for g,v in zip(a,b)] for a,b in zip(gate,up)]


class GroupedIQ:
    """For production graphs supply graph-native Q8_K bytes to project()."""
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.fn = self.lib.k2rt_iq_group_v1
        self.fn.argtypes = [ct.c_uint32]*4 + [ct.c_void_p, ct.c_uint64,
                            ct.POINTER(ct.c_char_p), ct.c_uint64,
                            ct.POINTER(ct.c_void_p), ct.c_uint64]
        self.fn.restype = ct.c_int

    def project(self, kind, weights, inputs, n, k):
        m = len(inputs)
        require(kind in TYPES and type(n) is int and type(k) is int and 0 < m <= 65536 and
                0 < n <= 1048576 and 0 < k <= 1048576 and k%256 == 0 and
                type(weights) is bytes and len(weights) == n*(k//256)*IQ_BYTES[kind] and
                all(type(x) is bytes and len(x) == 292*(k//256) for x in inputs), "IQ layout")
        x = (ct.c_char_p*m)(*inputs)
        outputs = [(ct.c_float*n)() for _ in range(m)]
        y = (ct.c_void_p*m)(*(ct.addressof(a) for a in outputs))
        status = self.fn(TYPES[kind], m, n, k, weights, len(weights), x, len(inputs[0]), y, 4*n)
        require(status == 0, "IQ native error " + str(status))
        return outputs


class IQWorker:
    """Reference graph glue. The caller authorizes an explicit CPU endpoint."""
    def __init__(self, owner, engine, inputs, materials, activation=swiglu):
        self.owner, self.engine = owner, engine
        self.inputs, self.materials, self.activation = inputs, materials, activation

    def __call__(self, batch):
        e = batch.expert
        require(batch.owner == self.owner and batch.backend == CPU and e.formats in IQ_FORMATS,
                "wrong IQ owner or format")
        parts = self.materials[e.id]
        h = sha256()
        require(len(parts) == 3, "missing IQ projection")
        for data in parts:
            h.update(data)
        require(h.hexdigest() == e.digest, "expert weight identity")
        out = []
        for begin in range(0, len(batch.items), 4):
            items = batch.items[begin:begin+4]
            require(all(0 <= i.token < len(self.inputs) for i in items), "input token range")
            x = [pack(self.inputs[i.token]) for i in items]
            g,u = [self.engine.project(t,w,x,e.intermediate,e.hidden)
                   for t,w in zip(e.formats[:2], parts[:2])]
            z = [pack(row) for row in self.activation(g,u)]
            require(len(z) == len(items), "SwiGLU row count")
            out.extend(self.engine.project(e.formats[2], parts[2], z, e.hidden, e.intermediate))
        return out
