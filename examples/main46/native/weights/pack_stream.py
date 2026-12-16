"""Create GDN planes incrementally from a pinned original model."""
import argparse
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

HERE=Path(__file__).resolve().parent
def pin(data): return sha256(data).hexdigest()
def check(ok,why):
    if not ok: raise ValueError(why)
def document(data): return (json.dumps(data,indent=2,sort_keys=True)+chr(10)).encode()


class Layout(c.Structure):
    _fields_=[(k,c.c_size_t) for k in ("raw_bytes","packed_bytes","weight_offset","scale_offset",
               "factor_offset","weight_bytes","scale_bytes","factor_bytes")]


def library(path):
    lib=c.CDLL(str(path))
    pp=[c.c_void_p,c.c_size_t]
    for name in ("gdn46_pack_q4_ew","gdn46_check_q5","k2rt46_pack_q5k_w8","k2rt46_unpack_q5k_w8"):
        getattr(lib,name).argtypes=[c.c_uint32,c.c_uint32]+pp*3
    lib.k2rt44_pack_q6k_out_onchip.argtypes=pp*3
    lib.iq46_iq4_requirements.argtypes=[c.c_uint32,c.c_uint32,c.POINTER(Layout)]
    lib.iq46_iq4_pack.argtypes=lib.iq46_iq4_restore.argtypes=[c.c_uint32,c.c_uint32]+pp*2
    return lib


def split(lib,t,raw,is_input):
    k,n=t["shape"]
    fmt=t["format"]
    if fmt=="IQ4_XS":
        l=Layout()
        check(lib.iq46_iq4_requirements(k,n,c.byref(l))==0 and l.raw_bytes==len(raw),"IQ4 dimensions")
        p,back=c.create_string_buffer(l.packed_bytes),c.create_string_buffer(len(raw))
        check(lib.iq46_iq4_pack(k,n,raw,len(raw),p,l.packed_bytes)==0 and
              lib.iq46_iq4_restore(k,n,p,l.packed_bytes,back,len(raw))==0 and back.raw==raw,"IQ4 roundtrip")
        suffix="0" if is_input else "1"
        yield "w"+suffix,p[:l.scale_offset]
        yield "s"+suffix,p[l.scale_offset:l.factor_offset]
        yield "d"+suffix,p[l.factor_offset:]
        return
    if fmt=="Q5_K":
        w,h,back=(c.create_string_buffer(size) for size in (k*n,k*n//16,len(raw)))
        check(lib.k2rt46_pack_q5k_w8(k,n,raw,len(raw),w,len(w),h,len(h))==0 and
              lib.k2rt46_unpack_q5k_w8(k,n,w,len(w),h,len(h),back,len(raw))==0 and back.raw==raw and
              lib.gdn46_check_q5(k,n,raw,len(raw),w,len(w),h,len(h))==0,"Q5 W8 P pack/direct reference")
        yield ("fw" if is_input else "bw"),w.raw
        yield ("fh" if is_input else "bh"),h.raw
        return
    if fmt=="Q4_K":
        w,m=(c.create_string_buffer(size) for size in (k*n//2,k*n//256*36))
        check(lib.gdn46_pack_q4_ew(k,n,raw,len(raw),w,len(w),m,len(m))==0,"Q4 W13 EW")
        yield ("low" if is_input else "elow"),w.raw
        yield ("meta" if is_input else "emeta"),m.raw
        return
    check(fmt=="Q6_K" and not is_input and (k,n)==(4096,2048),"unsupported projection")
    w,s=(c.create_string_buffer(size) for size in (k*n,k*n//4))
    check(lib.k2rt44_pack_q6k_out_onchip(raw,len(raw),w,len(w),s,len(s))==0,"Q6 onchip")
    yield "w",w.raw
    yield "scale",s.raw


def run(model,so,index,output,expected=None):
    index_raw=index.read_bytes()
    d=json.loads(index_raw)
    check(d["schema"]=="k2rt.main46.gdn.source-weights.v1" and len(d["layers"])==30,"original source scope")
    lib=library(so.resolve())
    out_rows=[]
    exp=None if expected is None else json.loads(expected.read_bytes())
    if exp is not None:
        check(exp["source_index_sha256"]==pin(index_raw),"target index belongs to different source")
    output.mkdir()
    fd=os.open(model,os.O_RDONLY | getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_BINARY",0))
    with os.fdopen(fd,"rb") as stream:
        s=os.fstat(stream.fileno())
        start=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
        check(stat.S_ISREG(s.st_mode) and s.st_size==d["model_bytes"],"model type and size")
        for layer in d["layers"]:
            lid=layer["layer"]
            folder=output/f".l{lid:02d}.pending"
            folder.mkdir()
            original,parts={},{}
            any_expected=None if exp is None else next(r for r in exp["layers"] if r["layer"]==lid)

            def tensor(role):
                x=layer[role]
                check(0<=x["offset"]<=s.st_size-x["size"],"source tensor bounds")
                stream.seek(x["offset"])
                src=stream.read(x["size"])
                check(len(src)==x["size"] and pin(src)==x["sha256"],"source tensor SHA "+x["name"])
                original[role]=dict(bytes=x["size"],sha256=x["sha256"])
                return src

            def emit(role,b):
                check(role not in parts and len(b)>0 and len(b)%64==0,"plane geometry")
                record=dict(bytes=len(b),sha256=pin(b))
                if any_expected is not None:
                    check(record==any_expected["planes"][role],f"target digest L{lid} {role}")
                with (folder/(role+".bin")).open("xb") as dest:
                    check(dest.write(b)==len(b),"short plane write")
                parts[role]=record

            for label in ("input","output"):
                raw=tensor(label)
                for role,plane in split(lib,layer[label],raw,label=="input"):
                    emit(role,plane)
                del raw,plane
            for dst,src in (("baw","control"),("taps","taps"),("norm","rms")):
                emit(dst,tensor(src))
            emit("dt_a",tensor("dt")+tensor("decay"))
            row=dict(layer=lid,formats=[layer[k]["format"] for k in ("input","output")],
                     source=original,planes=parts)
            if any_expected is not None: check(row==any_expected,"layer scope and all expected planes")
            out_rows.append(row)
            (folder/"manifest.json").write_bytes(document(row))
            folder.replace(output/f"l{lid:02d}")
            print(f"L{lid:02d} {' '.join(row['formats'])} {len(parts)} planes",flush=True)
        now=os.fstat(stream.fileno())
        check((now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns)==start,"source changed while reading")
    result=dict(schema="k2rt.main46.gdn.packed-weights.v1",source_index_sha256=pin(index_raw),layers=out_rows)
    if exp is not None: check(result==exp,"complete expected manifest")
    (output/"manifest.json").write_bytes(document(result))
    print(pin((output/"manifest.json").read_bytes()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--source-index",type=Path,default=HERE/"source-index.json")
    parser.add_argument("--expected",type=Path)
    a=parser.parse_args()
    run(a.model,a.library,a.source_index,a.output,a.expected)
