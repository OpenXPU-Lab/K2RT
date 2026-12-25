# SPDX-License-Identifier: Apache-2.0
"""Host-only gathered projection replay over immutable byte strings. No device entry."""
from dataclasses import dataclass
from hashlib import sha256
from struct import iter_unpack
from math import isfinite
from compiler.portfolio import check, digest, pin
from compiler.lowbit.formats import FORMATS


@dataclass(frozen=True)
class Binding:
    hardware: str
    artifact: str
    prefix: str
    model: str
    layer: int
    generation: int
    hidden: int
    intermediate: int
    experts: int
    formats: tuple
    widths: tuple
    capacity: int
    # (expert, sha256(GU bytes), sha256(Down bytes)), sorted, active only
    inventory: tuple
    activation: str = 'host-f32-pass-through'
    raw_down: bool = False
    resident_n32: bool = False
    staging: int = 0


@dataclass(frozen=True)
class Batch:
    ids: tuple
    x: bytes
    coeff: bytes
    intervals: tuple


@dataclass(frozen=True)
class Replay:
    y: bytes
    loads: int
    peak: int
    groups: tuple


def _sha(data):
    return sha256(data).hexdigest()


def _extent(b):
    check(type(b) is Binding and all(pin(v) for v in
          (b.hardware,b.artifact,b.prefix,b.model)), 'identity')
    check(all(type(v) is int and 0 < v < 2**63 for v in
              (b.hidden,b.intermediate,b.generation,b.experts,b.capacity))
          and type(b.layer) is int and 0 <= b.layer < 2**31
          and b.hidden % 256 == b.intermediate % 256 == 0
          and 8 <= b.experts <= 2**31, 'dimensions')
    check(type(b.widths) is tuple and 1 in b.widths and
          all(type(w) is int and w in (1,4,8,16,32) for w in b.widths)
          and b.widths == tuple(sorted(set(b.widths))), 'widths')
    check(type(b.formats) is tuple and len(b.formats) == 2 and
          all(f in ('IQ2_S','IQ3_S','IQ3_XXS') for f in b.formats), 'formats')
    check(b.activation in ('host-f32-pass-through','provider-q8-k-292','shared-q8-k-292'), 'activation')
    check(type(b.raw_down) is bool and (not b.raw_down or b.formats[1]=='IQ3_S'),'raw Down')
    unit = b.hidden*b.intermediate//256
    # Only IQ3_S Down uses the MAIN43 derived layout in this study.
    return (2*unit*FORMATS[b.formats[0]].block_bytes,
            unit*(146 if b.formats[1]=='IQ3_S' and not b.raw_down else FORMATS[b.formats[1]].block_bytes))


def _finite(data):
    return all((word & 0x7f800000) != 0x7f800000 for word, in iter_unpack('<I',data))


def _validate(b, a, *, stream=False):
    sizes = _extent(b)
    check(type(b.resident_n32) is bool and type(b.staging) is int and
          0 <= b.staging < 2**63, 'staging')
    if b.resident_n32:
        check((b.formats[1]!='IQ3_S' or b.raw_down) and b.staging>=max(sizes) and
              max(b.hidden,b.intermediate)<=262144,'stripe installation')
    check(type(a) is Batch and type(a.ids) is tuple and 0 < len(a.ids) <= 8*4096
          and len(a.ids)%8 == 0 and all(type(e) is int and 0 <= e < b.experts for e in a.ids)
          and all(len(set(a.ids[i:i+8]))==8 for i in range(0,len(a.ids),8)), 'Top8')
    m = len(a.ids)//8
    check(type(a.x) is bytes and len(a.x)==m*b.hidden*4 and
          type(a.coeff) is bytes and len(a.coeff)==m*32, 'extents')
    check(_finite(a.x), 'nonfinite X')
    for row in iter_unpack('<8f',a.coeff):
        check(all(0 <= v <= 1 for v in row) and abs(sum(row)-1) <= 2**-19,'coeff')
    check(type(b.inventory) is tuple and all(type(t) is tuple and len(t)==3 and
          type(t[0]) is int and pin(t[1]) and pin(t[2]) for t in b.inventory) and
          tuple(t[0] for t in b.inventory)==tuple(sorted(set(a.ids))), 'inventory')
    check(type(a.intervals) is tuple, 'intervals')
    cursor = 0
    for span in a.intervals:
        check(type(span) is tuple and len(span)==2 and all(type(n) is int for n in span)
              and span[0]==cursor and 1 <= span[1] <= (4096 if stream else 32) and cursor+span[1]<=m, 'span')
        cursor += span[1]
        bank = set(a.ids[8*span[0]:8*cursor])
        check((1 if stream else len(bank))*sum(sizes)<=b.capacity, 'weight capacity')
    check(cursor==m, 'missing tail')
    return sizes


def proposal(b, a):
    return _proposal(b,a,_validate(b,a))


def _proposal(b,a,sizes):
    spec = dict(hardware=b.hardware,artifact=b.artifact,prefix=b.prefix,model=b.model,
                layer=b.layer,generation=b.generation,shape=[len(a.ids)//8,b.hidden,
                b.intermediate,b.experts,8],formats=list(b.formats),widths=list(b.widths),
                order='gu-swiglu-down-original-rank',layout=['raw-gu',
                'wsd43' if b.formats[1]=='IQ3_S' and not b.raw_down else 'raw-down'],sizes=list(sizes),
                capacity=b.capacity,inventory=digest(b.inventory),intervals=digest(a.intervals),
                routes=digest(a.ids),x=_sha(a.x),coeff=_sha(a.coeff),
                activation=b.activation,policy='adjacent-drain-before-fill',
                implementation='host-gather-v1')
    if b.resident_n32:
        spec.update(layout=['n32-raw-gu','n32-raw-down'],staging=b.staging,
                    implementation='host-gather-n32-v1')
    structure = digest(['iq-gather-v1',spec])
    return dict(key='iq5_'+structure[:56],structure=structure,spec=spec,deploy=False)


def _jobs(ids,widths):
    positions = {}
    for slot,e in enumerate(ids):
        positions.setdefault(e,[]).append(slot)
    for e,slots in sorted(positions.items()):
        at = 0
        for width in reversed(widths):
            while at+width<=len(slots):
                yield e,tuple(slots[at:at+width])
                at += width


def _encode(encoder, row):
    raw = encoder(row)
    check(type(raw) is bytes and len(raw)==292*(len(row)//1024),'Q8_K extent')
    for values in iter_unpack('<f256b16h',raw):
        codes = values[1:257]
        check(isfinite(values[0]) and -128 not in codes and
              all(sum(codes[i*16:i*16+16])==v for i,v in enumerate(values[257:])),
              'Q8_K payload')
    return raw


def _install(b,e,fetch,pins,sizes):
    pair = fetch(e)
    check(type(pair) is tuple and len(pair)==2 and all(
          type(v) is bytes and len(v)==size and _sha(v)==h
          for v,size,h in zip(pair,sizes,pins[e],strict=True)), 'weight integrity')
    if not b.resident_n32:
        return pair
    from compiler.kl1_iq_stripe import permute
    return (permute(pair[0],b.formats[0],b.hidden,2*b.intermediate),
            permute(pair[1],b.formats[1],b.intermediate,b.hidden))


def replay(b, a, fetch, project, combine, *, encode=None):
    """Synchronous host providers only. project returns tagged FP32 row bytes.

    GU provider includes the original SwiGLU. Down receives each slot's H.
    combine owns the original arithmetic and consumes eight outputs in rank order.
    No claim of arithmetic validation. No partial return on error.
    """
    sizes = _validate(b,a)
    shared = b.activation=='shared-q8-k-292'
    check(callable(encode) if shared else encode is None,'encoder contract')
    pins = {e:(g,d) for e,g,d in b.inventory}
    cache, groups, output = {}, {}, bytearray()
    peak = loads = 0
    for first,m in a.intervals:
        ids = a.ids[8*first:8*(first+m)]
        active = set(ids)
        for e in tuple(cache):
            if e not in active:
                del cache[e]
        for e in sorted(active-cache.keys()):
            cache[e] = _install(b,e,fetch,pins,sizes)
            loads += 1
        peak = max(peak,len(cache)*sum(sizes))
        jobs = tuple(_jobs(ids,b.widths))
        for _,slots in jobs:
            groups[len(slots)] = groups.get(len(slots),0)+1
        step = 4*b.hidden
        x = tuple(a.x[j*step:(j+1)*step] for j in range(first,first+m))
        if shared:
            x = tuple(_encode(encode,v) for v in x)
        for side,n in enumerate((b.intermediate,b.hidden)):
            result = [None]*len(ids)
            for e,slots in jobs:
                tags = tuple(first*8+i for i in slots)
                if side==0:
                    args = tuple(x[i//8] for i in slots)
                else:
                    args = tuple(_encode(encode,h[i]) if shared else h[i] for i in slots)
                rows = project(side,e,cache[e][side],tags,args)
                check(type(rows) is tuple and len(rows)==len(slots), 'row count')
                for i,tag,item in zip(slots,tags,rows,strict=True):
                    check(type(item) is tuple and len(item)==2 and type(item[0]) is int and
                          item[0]==tag and type(item[1]) is bytes and len(item[1])==4*n
                          and _finite(item[1]) and result[i] is None, 'row identity')
                    result[i] = item[1]
            check(None not in result,'scatter')
            if side==0:
                h = result
        del x, h, args
        for i in range(m):
            row = first+i
            y = combine(row,a.coeff[32*row:32*(row+1)],tuple(result[8*i:8*i+8]))
            check(type(y) is bytes and len(y)==4*b.hidden and _finite(y), 'output')
            output.extend(y)
    return Replay(bytes(output),loads,peak,tuple(sorted(groups.items())))
