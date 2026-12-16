# SPDX-License-Identifier: Apache-2.0
"""Independent NumPy encoding for the optional normal10 metadata layout."""
import numpy as np

def transform(meta, k, n, *, inverse):
    if (k,n) not in ((2048,12288),(4096,2048)) or len(meta)!=36*n*(k//256):
        raise ValueError("metadata geometry")
    raw=np.frombuffer(meta,"<f2")
    f=raw.astype("<f4")
    limit=n*(k//256)*16
    if not np.isfinite(f).all():
        raise ValueError("nonfinite metadata")
    if inverse:
        if np.any((f!=0)&(np.abs(f)<2**-14)):
            raise ValueError("normal10 subnormal")
        f[:limit]*=1024
        f[limit:]/=1024
    codes=f[:limit]
    if (np.signbit(codes).any() or np.any(codes>63) or np.any(codes!=np.floor(codes))
            or np.any(abs(f[limit:])>65504/1024)):
        raise ValueError("normal10 range")
    if not inverse:
        f[:limit]/=1024
        f[limit:]*=1024
    h=f.astype("<f2")
    if not np.array_equal(h.astype("<f4"),f):
        raise ValueError("inexact metadata")
    return h.tobytes()
