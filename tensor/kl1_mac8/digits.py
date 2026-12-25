"""Bounded, signed, fixed-point activation encoding for the paired-row SDNN path."""
import numpy as np
from .layout import pack, Panels


def encode(x, w, mode, scales, digits):
    """Encode a normalized [M,K] FP32 tensor. No saturation or weight expansion."""
    if x.dtype != np.float32 or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("finite FP32 activation required")
    m,k=x.shape
    if not (digits in (1,2) and mode in (16,18) and 1<=m<=16 and k%32==0 and 0<m*k<=2048):
        raise ValueError("paired-row geometry")
    if scales is None or np.max(np.abs(x))>127/64:
        raise ValueError("finite block scales and normalized activation required")
    if digits==1:
        return pack(np.rint(x*64).astype("i1"),w,mode,scales)
    q=np.rint(x*8192).astype("i4")
    high=np.rint(q/128).astype("i4")
    low=q-high*128
    if np.max(np.abs(high))>127 or np.max(np.abs(low))>64:
        raise ValueError("paired-row code overflow")
    p=pack(np.concatenate([high,low],axis=0).astype("i1"),w,mode,scales)
    return Panels(m,p.n,p.groups,p.mode,True,p.x,p.w,p.scales)
