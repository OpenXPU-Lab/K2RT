"""Standard-library replay of the boundary arrays and transfer receipts."""
from pathlib import Path
import hashlib
import json
import math
import struct
import sys


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify(out):
    r = json.loads((out/"torch_mlp.json").read_text())
    require(r["closed"] and r["shape"] == [32,896] and r["elements"] == 28672 and
            r["rounds"] == 2 and r["device"] == "kunlun:0", "shape or closure")
    require(r["torch"] == "2.11.0+cpu" and r["source"] == "BF16" and r["compute"] == "FP32",
            "profile")
    require(r["model_sha256"] == "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
            and r["module_sha256"] == "a549ca727c6e9230c7947b96156cf6591db6341c0cf1e535e253fb89ca161250",
            "identity")
    def raw(name,key):
        data = (out / (name+".f32")).read_bytes()
        require(hashlib.sha256(data).hexdigest()==r[key+"_sha256"], name)
        return struct.unpack("<28672f",data)
    raw("input","input")
    actual = raw("output","output")
    expected = raw("reference","expected")
    errors = []
    for i, (a,e) in enumerate(zip(actual,expected)):
        require(math.isfinite(a) and math.isfinite(e) and abs(a-e) <= 1e-4*(1+abs(e)), i)
        errors.append(abs(a-e))
    for key,n,d2h in (("uploaded",0,0),("first",1,0),("calculated",2,0),("downloaded",2,1),
                      ("released",2,1)):
        d = r[key]
        require(d["graphs"] == d["nodes"] == 5*n and not d["failed"] and not d["release_error"],key)
        require(d["op.linear"]==3*n and d["op.mul"]==d["op.silu"]==n,key)
        for p in ("0.","1."):
            require(not d[p+"status"] and not d[p+"sdk"],key)
            for label in ("pid","generation","stream"):
                require(d[p+label]==r["uploaded"][p+label]!=0, key)
            on = int(p=="0.")
            require(d[p+"h2d_calls"]==16*on and d[p+"h2d_bytes"]==(3*4864+32)*896*4*on
                    and d[p+"d2h_calls"]==d2h*on and d[p+"d2h_bytes"]==114688*d2h*on
                    and d[p+"launches"]==d[p+"waits"]==5*n*on,key)
            if key=="released":
                require(d[p+"free_bytes"]==d[p+"capacity"] and d["storages"]==d["handles"]==0,key)
    def ordered(x):
        u, = struct.unpack("<I",struct.pack("<f",x))
        return 0x80000000-(u&0x7fffffff) if u>>31 else 0x80000000+u
    max_ulp = max(abs(ordered(a)-ordered(e)) for a,e in zip(actual,expected))
    relative_l2 = math.sqrt(sum(e*e for e in errors)/sum(e*e for e in expected))
    require(max_ulp==r["max_ulp"] and math.isclose(relative_l2,r["relative_l2"],rel_tol=1e-8),
            "numerical report")
    print("PASS FP32",len(errors),"max_abs",max(errors),"relative_l2",relative_l2,"max_ulp",max_ulp)


def main():
    verify(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
