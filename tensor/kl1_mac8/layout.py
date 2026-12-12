"""Packed SDNN N32/K32 panels. No floating point quantization inside this adapter."""
from dataclasses import dataclass
import numpy as np


def _pairs(q):
    if q.dtype != np.int8 or q.min() < -8 or q.max() > 7:
        raise ValueError("requires signed four-bit source codes")
    return ((q[..., ::2] & 15) | ((q[..., 1::2] & 15) << 4)).view('u1')


@dataclass(frozen=True)
class Panels:
    m: int
    n: int
    groups: int
    mode: int
    scaled: bool
    x: bytes
    w: bytes
    scales: bytes


def pack(x, w, mode, scales=None):
    """Pack signed activation [M,K] and weight [N,K] codes and binary16 [N,K/32].

    Without scales the diagnostic schedule uses alternating 1 and 1/2 factors.
    With scales the dot is per group and the FP32 accumulation is left to right.
    """
    m,k=x.shape
    n,kw=w.shape
    if not (0<m<=32 and 0<n<=4096 and n%128==0 and k==kw and 0<k<=4096 and k%32==0):
        raise ValueError("incompatible panel geometry")
    if mode not in (16,18,19) or x.dtype!=np.int8 or w.dtype!=np.int8:
        raise ValueError("no implicit conversion or fallback")
    g=k//32
    xp=np.zeros((g,32,32),dtype='i1')
    xp[:,:m]=x.reshape(m,g,32).transpose(1,0,2)
    wp=w.reshape(n//32,32,g,32)
    if mode==19:
        xp=_pairs(xp)
    if mode!=16:
        wp=_pairs(wp)
    values=np.ones((n,g),dtype='<f2') if scales is None else scales
    if values.shape!=(n,g) or values.dtype!=np.dtype('<f2') or not np.isfinite(values).all():
        raise ValueError("finite binary16 parameters required")
    return Panels(m,n,g,mode,scales is not None,xp.tobytes(),
                  wp.transpose(0,2,3,1).tobytes(),values.reshape(n//32,32,g).transpose(0,2,1).tobytes())


def repack_weights(blocks, bits):
    """Reorder GGML-style Q4_0/Q8_0 bytes directly, with no dense W allocation."""
    if bits not in (4,8):
        raise ValueError("weight bits")
    n,g,b=blocks.shape
    if not (blocks.dtype==np.uint8 and b==2+bits*4 and 0<n<=4096 and n%128==0 and 0<g<=128):
        raise ValueError("invalid block storage")
    tiles=blocks.reshape(n//32,32,g,b).transpose(0,2,1,3)
    scale=tiles[:,:,:,:2].copy().view('<f2')
    if not np.isfinite(scale).all():
        raise ValueError("non-finite scale")
    data=tiles[:,:,:,2:].transpose(0,1,3,2)
    if bits==8:
        return data.tobytes(),scale.tobytes()
    # Adjacent K pairs instead of pair (i, i+16). Bias-8 to two's complement.
    result=np.empty_like(data)
    u=data[:,:,0::2,:]
    v=data[:,:,1::2,:]
    result[:,:,:8,:]=((u & 15) | (v << 4)) ^ 0x88
    result[:,:,8:,:]=((u >> 4) | (v & 240)) ^ 0x88
    return result.tobytes(),scale.tobytes()
