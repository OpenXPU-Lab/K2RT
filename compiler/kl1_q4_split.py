# SPDX-License-Identifier: Apache-2.0
"""Offline N-split candidate filter for one F32 -> Common Q4_0 -> F32 projection.
No execution, scheduling, price or registration. The only runtime action is fallback.
"""
from dataclasses import dataclass
from hashlib import sha256
from compiler.kl1_dense import Projection
from compiler.lowbit.capacity import Shard, resident
from compiler.lowbit.formats import Weight
from compiler.portfolio import digest
from compiler.ir.panels import family, chunks

PROFILE = "common-0.7.22/v7-default,online,plain,f32,perrow-sdnn,4cl,nmat1"


def wave_parts(k, n0):
    """EW segment lengths at the first tile of cluster 0, in K32 blocks."""
    if k < 4096 or k % 32 or n0 < 0 or n0 % 256:
        raise ValueError("wave102 tile")
    left = k // 32
    first = 120 - (left * (n0 // 256)) % 120
    return (first,) + (120,) * ((left-first)//120) + (((left-first)%120,) if (left-first)%120 else ())


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    shards: tuple = ()
    fc: tuple = ()
    identity: str = ""


def plan(p, *, profile, fmt="Q4_0", group=1, scratch=(), cut=None):
    """group = indivisible output rows (e.g. d_head * queries per KV head).
    scratch = actual usable bytes (parent, PD0, PD1), required for PP.
    """
    if not isinstance(p, Projection) or fmt != "Q4_0" or profile != PROFILE:
        return Result("fallback", "external-contract")
    k, n, m = p.k, p.n, p.m
    src = family(k, n)
    if src == "legacy" or k > 12288:
        return Result("fallback", "outside-profile")
    if p.arithmetic == "pp-w8" or src.startswith("wave60"):
        return Result("reject", "special-packing-or-wave60-consumer")
    if type(group) is not int or group < 1 or n % group or n == group:
        return Result("fallback", "indivisible-output")
    if cut is not None and (type(cut) is not int or not 0 < cut < n or cut % 64 or cut % group):
        return Result("fallback", "partition")
    if m > 1 and (type(scratch) is not tuple or len(scratch) != 3 or
                  any(type(x) is not int or x < (1 << 20) or x % 256 for x in scratch)):
        return Result("fallback", "unknown-scratch")
    if m == 1:
        scratch = ()
    widths = chunks(k, n, scratch[0]) if scratch else ()
    options = sorted(range(64, n, 64), key=lambda i: (abs(2*i-n), i)) if cut is None else (cut,)
    why = "no-whole-group"
    for i in options:
        if i % group:
            continue
        if family(k, i) != src or family(k, n-i) != src:
            why = "layout-or-scale"
            continue
        if src == "wave102" and wave_parts(k, i) != wave_parts(k, 0):
            why = "wave-phase"
            continue
        if scratch:
            a, b = chunks(k, i, scratch[1]), chunks(k, n-i, scratch[2])
            if not a or not b or a+b != widths:
                why = "fc-or-combine-geometry"
                continue
        shards = (Shard(0, 0, i, 0, k), Shard(1, i, n-i, 0, k))
        w = Weight("W", "Q4_0", n, k, p.weight)
        spans = resident(w, shards, 0, 1)
        if sum(s.size for s in spans) != p.sizes()[0]:
            raise ValueError("raw partition")
        return Result("candidate", src, shards, widths,
                      digest((profile, p.operation(), group, scratch, shards, widths)))
    return Result("reject", why)


def gather(m, n, cut, parts):
    """Collect two tight F32 panels. Opaque bytes preserve signed zero and payloads."""
    if not all(type(i) is int and i > 0 for i in (m, n, cut)) or cut >= n:
        raise ValueError("shape")
    a, b = parts
    if any(type(y) is not bytes or len(y) != 4*m*r for y, r in ((a,cut), (b,n-cut))):
        raise ValueError("panel extent")
    l, r = cut*4, (n-cut)*4
    return b"".join(a[i*l:(i+1)*l] + b[i*r:(i+1)*r] for i in range(m))


def sha(b):
    return sha256(b).hexdigest()


def operands(p, w, x, y, **request):
    """Return (PD, child Projection) pairs, with goldens from the full projection.
    Each input is an immutable logical tensor, never a packed buffer or a file offset.
    """
    result = plan(p, **request)
    if result.status != "candidate":
        raise ValueError(result.reason)
    for buf, size, pin in zip((w,x,y), p.sizes(), (p.weight,p.activation,p.oracle)):
        if type(buf) is not bytes or len(buf) != size or sha(buf) != pin:
            raise ValueError("parent evidence")
    children = []
    weight = Weight("W", "Q4_0", p.n, p.k, p.weight)
    for s in result.shards:
        start, stride = next(weight.tile(s.n0, s.rows, s.k0, s.cols))
        wp = memoryview(w)[start:start + stride*s.rows]
        oracle = sha256()
        for j in range(p.m):
            offset = 4*(j*p.n+s.n0)
            oracle.update(y[offset:offset+4*s.rows])
        children.append((s.pd, Projection(p.k,s.rows,p.m,sha(wp),p.activation,
                                          oracle.hexdigest(),p.arithmetic)))
    return tuple(children)


def verify(p, w, x, y, outputs, **request):
    children = operands(p,w,x,y,**request)
    if type(outputs) is not dict or set(outputs) != {0,1} or not all(type(i) is int for i in outputs):
        raise ValueError("missing PD")
    joined = gather(p.m,p.n,children[0][1].n,(outputs[0],outputs[1]))
    if joined != y or any(sha(outputs[d]) != child.oracle for d,child in children):
        raise ValueError("child or joined word mismatch")
    return sha(joined)
