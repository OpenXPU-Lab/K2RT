"""Offline workload accounting and roofline scenarios. Decimal GB/s, TOP/s and microseconds."""
import argparse
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Work:
    name: str
    shape: tuple
    dtype: str
    read_bytes: int
    write_bytes: int
    operations: int
    payload_bytes: int
    implementation: str
    basis: str


def workloads():
    n=4096**2
    k=4096
    for name,r,w,ops,payload,source,scope in (
        ("read-findmax",4*n,2048,n-1,4*n,"historic DMAIN","comparison count represents math only; 64 MiB normalized scenario"),
        ("write",0,4*n,0,4*n,"tensor/readband/stream.xpu","full output"),
        ("copy",4*n,4*n,0,4*n,"tensor/readband/stream.xpu","one useful payload"),
        ("vector-add",8*n,4*n,n,4*n,"tensor/simd/add.xpu","work at 256-element kernel granularity"),
        ("reduce",4*n,4*k,k*(k-1),4*n,"tensor/readband/row_sum.xpu","row sums; mathematical add count"),
        ("ping-pong-copy",4*n,4*n,0,4*n,"paired two-bank design","overlap unknown; same logical reads/writes"),
    ):
        yield Work(name,(k,k),"f32",r,w,ops,payload,source,scope)
    for name in ("gather","scatter","transpose"):
        yield Work(name,(65536,16,16),"bits32",4*n+(0 if name=="transpose" else n//4),4*n,0,4*n,
                   "tensor/readband/indexed/tile.xpu","per 16x16 tile; 64-byte index per tile for indexed modes")
    for m in (1,4096):
        yield Work("int8-gemv" if m==1 else "int8-gemm",(m,k,k),"i8*i8",m*k+k*k,4*m*k,2*m*k*k,
                   m*k+k*k,"tensor/mac","resident ideal single read of each operand; padding and scales excluded")
    for variant in ("s1","s2","split"):
        yield Work("gemv-pipeline-"+variant,(1,16384,k),"i8*i8",16384*k+16*k,4*16384,
                   2*16384*k,16384*k,"tensor/readband/pipeline/gemv.xpu",
                   "source-level DMA bytes: every weight once, one vector copy per participating lane; cache/bus unknown")
    yield Work("packed-PTQ1_0-GEMV",(1,17408,5120),"PTQ1_0",19496960+5120*4,17408*4,2*17408*5120,
               19496960,"compiler/packed","dense-equivalent useful math; omits transform, unpack and scratch")


def estimate(work, bandwidth_gbs, compute_tops=None):
    for x in (bandwidth_gbs,compute_tops):
        if x is not None and (isinstance(x,bool) or not isinstance(x,(int,float)) or not isfinite(x) or x<=0):
            raise ValueError("ceiling must be finite and positive")
    if bandwidth_gbs is None:raise ValueError("missing bandwidth")
    traffic=work.read_bytes+work.write_bytes
    if traffic<=0 or min(work.operations,work.read_bytes,work.write_bytes,work.payload_bytes)<0:
        raise ValueError("invalid workload ledger")
    mem_us=traffic/(bandwidth_gbs*1000)
    compute_us=work.operations/(compute_tops*1e6) if compute_tops is not None else None
    lower_us=max(mem_us,compute_us or 0)
    return dict(assumed_bytes=traffic,intensity_ops_per_byte=work.operations/traffic,
                assumed_bandwidth_GB_s=bandwidth_gbs,assumed_compute_TOP_s=compute_tops,
                memory_only_us=mem_us,compute_only_us=compute_us,
                lower_bound_under_assumptions_us=lower_us,device_time_us=None,
                implied_payload_ceiling_GB_s=work.payload_bytes/lower_us/1000)


def report():
    cases=[]
    for w in workloads():
        scopes=[]
        for pds,bandwidth,compute in ((1,256,128),(2,512,256)):
            # Single-PD equal division is an explicit hypothetical condition.
            info=estimate(w,bandwidth,compute if w.dtype=="i8*i8" else None)
            info.update(active_pds=pds,scope="whole card vendor nominal" if pds==2 else "assumed equal split",
                        layout="independent data, ideal distribution and no contention",
                        compute_status="INT8 nominal" if w.dtype=="i8*i8" else "unspecified")
            scopes.append(info)
        cases.append(dict(**asdict(w),scenarios=scopes))
    return dict(measurement="offline formulas",nominal_source="https://www.kunlunxin.com/product/686.html",
                conventions="total algorithm reads + writes; integer dot counts two operations; repeated reads, physical bus and overhead unknown",
                cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    s=json.dumps(report(),indent=2,allow_nan=False)+"\n"
    if args.out:
        with args.out.open("x",encoding="utf8") as f:f.write(s)
    else:print(s,end="")
