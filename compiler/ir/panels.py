# SPDX-License-Identifier: Apache-2.0
"""Common V7 panel geometry shared by the Compiler and offline placement."""
from ..portfolio import check, vector

DIMS = frozenset({(2048,256),(2048,2048),(2048,5632),(2048,6144),(5632,2048),(6144,2048)})
MODES = (128,256,512,1024)
L3 = 8 << 20


def family(k, n):
    if not (64 <= n <= 16384 and n % 64 == 0):
        return "legacy"
    if k in (4096, 11008) and n >= 4096 and n % 256 == 0:
        return "wave60-contiguous" if n == 11008 else "wave60"
    if k >= 4096 and n % 256 == 0:
        return "wave102"
    if k == 4096 and n % 128 == 0:
        return "super96"
    return "generic"


def chunks(k, n, scratch):
    """F32 online PP, plain (non-padded) output, excluding wave60."""
    kind = family(k, n)
    quantum = {"wave102": 256, "super96": 128, "generic": 64}[kind]
    width = min(n, scratch // (k * quantum) * quantum)
    if not width:
        return ()
    return tuple(min(width, n-i) for i in range(0, n, width))


def geometry(shape):
    """Return V7 panel offsets and lengths in units of 64 output columns."""
    check(type(shape) is list and len(shape)==3 and vector(tuple(shape),1),'K,N,M integers')
    k,n,m = shape
    check((k,n) in DIMS and m in MODES,'unsupported V7 shape')
    widths = chunks(k,n,L3)
    return [(sum(widths[:i])//64,w//64) for i,w in enumerate(widths)]
