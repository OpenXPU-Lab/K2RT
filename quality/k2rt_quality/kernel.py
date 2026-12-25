# SPDX-License-Identifier: Apache-2.0
"""Narrow CPU ABI and independent Python oracle. No model or table imports."""
from pathlib import Path
from itertools import combinations
import ctypes as ct
import math
import struct
import sys

from .metrics import compare, distribution, row
from .integrity import require, sha, digest


class Kernel:
    def __init__(self,path,key):
        # Caller-supplied reviewed code only. Never take a library path from a data file.
        digest(key)
        path=Path(path)
        require(path.is_file() and not path.is_symlink() and sha(path.read_bytes())==key,"helper")
        lib=ct.CDLL(str(path.resolve()))
        self.f=lib.k2rt_matrix75
        self.single=getattr(lib,"k2rt_target",None)
        if self.single is not None:
            self.single.argtypes=[ct.c_int,ct.c_int,ct.c_char_p,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double)]
            self.single.restype=ct.c_int
        self.f.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.POINTER(ct.c_char_p),
                         ct.POINTER(ct.c_double),ct.c_int]
        self.f.restype=ct.c_int

    def target(self,data,n,label):
        require(type(data) is bytes and type(n) is int and 2<=n<=130560 and len(data)==4*n
                and type(label) is int and -1<=label<n,"target row")
        if self.single is None:
            q=self((data,)*3,n,label)[0]
            require(q["words"]==0 and q["tops"][0]==q["tops"][1],"self comparison")
            return q["tops"][0],q["reference_nll"] if label>=0 else None
        top,loss=ct.c_int(-1),ct.c_double(math.nan)
        require(self.single(n,label,data,ct.byref(top),ct.byref(loss))==0 and
                0<=top.value<n and math.isfinite(loss.value) and loss.value>=0,"target rejected row")
        return top.value,loss.value if label>=0 else None

    def __call__(self,streams,n,label):
        k=len(streams)
        require(k in (3,4) and type(n) is int and 2<=n<=130560 and type(label) is int
                and -1<=label<n and all(type(d) is bytes and len(d)==4*n for d in streams),
                "row geometry")
        data=(ct.c_char_p*k)(*streams)
        count=11*k*(k-1)//2
        out=(ct.c_double*count)()
        require(self.f(n,k,label,data,out,count)==0,"kernel rejected row")
        result=[]
        for off in range(0,count,11):
            first,words,x,y,a,b,d,kl,rmse,linf,tv=out[off:off+11]
            require(all(t.is_integer() for t in (first,words,a,b)) and
                    -1<=first<n and 0<=words<=n and (first==-1)==(words==0) and
                    0<=a<n and 0<=b<n and min(x,y,kl,rmse,linf,tv)>=0 and tv<=1+2e-15,
                    "kernel metrics")
            result.append(dict(first=int(first),words=int(words),tops=(int(a),int(b)),
                reference_nll=x,candidate_nll=y,signed_nll=d,kl=kl,rmse=rmse,linf=linf,tv=tv))
        return result


def oracle(a,b,label):
    x,y=row(a),row(b)
    first=-1
    words=0
    if a!=b:
        for i,(u,v) in enumerate(zip(struct.iter_unpack("<I",a),struct.iter_unpack("<I",b),strict=True)):
            if u!=v:
                if first<0:
                    first=i
                words+=1
    r=dict(first=first,words=words,tops=(x.index(max(x)),y.index(max(y))))
    if label>=0:
        r.update(compare(x,y,label))
        # Direct FP64 softmax distance, independent of kernel log-ratio/remainder path.
        p,q=(distribution(z,label)[0] for z in (x,y))
        r["tv"]=math.fsum(abs(math.exp(i)-math.exp(j)) for i,j in zip(p,q))*.5
    return r


def verify(got,truth):
    for key in ("first","words","tops"):
        require(got[key]==truth[key],"oracle "+key)
    if "kl" not in truth:
        return
    for key in ("reference_nll","candidate_nll","signed_nll","kl","rmse","linf","tv"):
        x,y=got[key],truth[key]
        if key=="linf":
            require(x==y,key)
        elif key=="kl":
            require(math.isclose(x,y,rel_tol=5e-12,abs_tol=5e-28),key)
        else:
            require(math.isclose(x,y,rel_tol=5e-12,abs_tol=5e-14),key)


def check_rows(kernel,streams,n,label):
    stats=kernel(streams,n,label)
    for (a,b),got in zip(combinations(streams,2),stats,strict=True):
        verify(got,oracle(a,b,label))
    return stats
