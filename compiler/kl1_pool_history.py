# SPDX-License-Identifier: Apache-2.0
"""Single-owner ROW58 + V7 pool model. Only successful L3 acquisitions."""
from dataclasses import dataclass
from .portfolio import check, digest, pin

BASE = 8 << 20


def flash_bytes(dim, pos, rows):
    check(all(type(v) is int for v in (dim,pos,rows)) and dim in (64,128)
          and pos>=0 and 1<=rows<=129 and pos+rows<=1024,'ROW58 geometry')
    span = 256 if pos+rows<=256 else 512
    return min(rows,128)*(2048//dim)*(4*span+8*dim+32)


@dataclass(frozen=True)
class PoolHistory:
    initial: int
    calls: tuple
    observed: int
    history: str

    def validate(self):
        check(type(self.initial) is int and type(self.observed) is int
              and 0<=self.initial<=self.observed<=flash_bytes(64,129,128)
              and pin(self.history) and type(self.calls) is tuple,'NativeL3 history')
        size = self.initial
        for event in self.calls:
            check(type(event) is tuple and len(event)==5 and all(type(v) is int for v in event[1:]),
                  'acquisition fields')
            op,d,p,m,actual = event
            if op=='flash':
                request = flash_bytes(d,p,m)
            else:
                check(op=='w8' and d==p==0 and 2<=m<=129,'unknown allocation or fallback')
                request = BASE
            size = max(size,request)
            check(size==actual,'unexplained pool growth, reset or fallback')
        check(size==self.observed,'observed NativeL3 drift')


@dataclass(frozen=True)
class PoolPlan:
    initial: int
    observed: int
    history: str
    acquisitions: str
    layers: tuple


def forecast(pool, dim, pos, rows, suffixes):
    check(type(pool) is PoolHistory and type(suffixes) is tuple and suffixes,'owner history')
    pool.validate()
    size = pool.observed
    flash = flash_bytes(dim,pos,rows)
    layers = []
    for suffix in suffixes:
        check(type(suffix) is int and suffix in (1,rows),'suffix rows')
        qkv = max(size,BASE) if rows>1 else 0
        size = max(size,qkv,flash)
        output = size if rows>1 else 0
        tail = size if suffix>1 else 0
        # The original Group68 contract has no wider panels or PT combine.
        check(all(v in (0,BASE) for v in (qkv,output,tail)),'requires wider V7 pool policy')
        layers.append((qkv,size,output,tail))
    return PoolPlan(pool.initial,pool.observed,pool.history,digest(pool.calls),tuple(layers))
