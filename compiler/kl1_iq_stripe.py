# SPDX-License-Identifier: Apache-2.0
"""Lossless block permutation and logical pipeline over the shared schedule IR. No device code."""
from dataclasses import dataclass
from .ir.schedule import Access, Edge, Stage, Target, pipeline
from .lowbit.formats import FORMATS
from .portfolio import check


def geometry(fmt, k, n):
    check(fmt in ('IQ2_S','IQ3_XXS','IQ3_S') and
          type(k) is int and 0 < k <= 256*1024 and k%256==0 and
          type(n) is int and 0 < n < 2**31 and n%32==0, 'stripe geometry')
    return FORMATS[fmt].block_bytes, k//256, n//32


def permute(data, fmt, k, n, *, inverse=False):
    """[N,K/256,B] <-> [N/32,K/256,32,B], byte-for-byte within B."""
    b,depth,tiles = geometry(fmt,k,n)
    check(type(inverse) is bool and type(data) is bytes and len(data)==n*depth*b,'extent')
    out = bytearray(len(data))
    for tile in range(tiles):
        for col in range(depth):
            for lane in range(32):
                i = ((32*tile+lane)*depth+col)*b
                j = ((tile*depth+col)*32+lane)*b
                if inverse:
                    i,j = j,i
                out[j:j+b] = data[i:i+b]
    return bytes(out)


@dataclass(frozen=True)
class Stripe:
    tile: int
    raw: tuple
    slots: tuple
    events: tuple
    scratch: int
    raw_cache: int
    dispatch = False
    price = None


def inspect(fmt, k, n, m, tile, *, scratch_limit, cache_limit):
    """Inspect one externally chosen N32 tile, draining before the next tile.

    Inputs are already permuted. The cache budget covers only the raw ring.
    Scratch counts a private copy of that ring plus a staged activation ring,
    D, signed scaled weights, lane partials and one ordered accumulation bank.
    Excludes source allocations, provider codebooks, transfer descriptors and output.
    """
    b,depth,tiles = geometry(fmt,k,n)
    check(type(m) is int and 1<=m<=32 and type(tile) is int and 0<=tile<tiles
          and all(type(v) is int and 0<v<2**63 for v in (scratch_limit,cache_limit)),
          'stripe bounds')
    stages = (Stage('load',0), Stage('decode',1,(Edge(0,2,'raw'),)),
              Stage('dot',2,(Edge(0,4,'q'),Edge(1,2,'scaled'))),
              Stage('fold',3,(Edge(0,4,'q'),Edge(1,3,'d'),Edge(2,2,'partial'))))
    sizes = dict(raw=32*b,q=m*320,scaled=32*256*2,d=32*2,partial=32*m*8*4)
    target = Target()
    offset = 0
    slots = []
    for stage in stages:
        for edge in stage.consumes:
            prior = [v for v in slots if v[0]==edge.memory]
            if prior:
                check(prior[0][3]==edge.slots,'shared ring')
                continue
            width = sizes[edge.memory]
            slots.append((edge.memory,offset,width,edge.slots))
            offset += width*edge.slots
    slots.append(('sum',offset,sizes['partial'],1))
    scratch = offset+sizes['partial']
    check(scratch<=scratch_limit and 2*sizes['raw']<=cache_limit,'budget')
    for _,start,width,count in slots:
        Access('L1E',start,width*count,scratch).validate(target)
    raw = tuple(Access('GM',(tile*depth+i)*32*b,32*b,n*depth*b) for i in range(depth))
    for view in raw:
        view.validate(target)
    events = tuple(pipeline(stages,depth))
    check(tuple(i for _,s,i in events if s==3)==tuple(range(depth)),'K order')
    return Stripe(tile,raw,tuple(slots),events,scratch,2*sizes['raw'])
