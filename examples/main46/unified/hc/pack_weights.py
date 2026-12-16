# SPDX-License-Identifier: Apache-2.0
"""Stream audited 40-layer HC/shared weight planes from a local GGUF."""
import argparse
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

HERE=Path(__file__).resolve().parent
CATALOG="9d13fcf198a65033a269b20c0ebd2055481133531e93cc87696d0fefb6876056"
EXPECTED="94f5264150b5f646a66c51c7a076bf83dd66913cd26155a6de1289694a04b821"
INDEX="9e4bc8be47e4ddc5ca7802260e9e13bcd36ecc55295253b43f9b5c6a19b77dd5"
ORIGINAL=("hc_attn_down_inject","hc_attn_up","hc_ffn_down_inject","hc_ffn_up",
          "ffn_gate_shexp","ffn_up_shexp","ffn_down_shexp","ffn_gate_inp_shexp")


def digest(b):
    return sha256(b).hexdigest()


def require(ok,what):
    if not ok:
        raise ValueError(what)


def pack_all(model,library,output,source,expect):
    # The deployed manifest is hashed in CRLF form, independent of checkout settings.
    manifest_raw=expect.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
    require(digest(manifest_raw)==EXPECTED,"target manifest")
    manifest=json.loads(manifest_raw)
    source_raw=source.read_bytes()
    require(digest(source_raw)==INDEX,"source offset manifest")
    index=json.loads(source_raw)
    require(index["catalog"]==CATALOG and len(index["layers"])==len(manifest["layers"])==40,"source index")
    pack=c.CDLL(str(library.resolve())).k2rt44_pack_w8_k32
    pack.argtypes=[c.c_uint,c.c_uint,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t]
    pack.restype=c.c_int
    fd=os.open(model,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_BINARY",0))
    output.mkdir()
    with os.fdopen(fd,"rb") as read:
        info=os.fstat(read.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size==index["bytes"],"model file extent")
        for layer,(source_row,target) in enumerate(zip(index["layers"],manifest["layers"])):
            require(target["layer"]==layer and set(source_row)==set(ORIGINAL),"layer roles")
            folder=output/f".l{layer:02}.pending"
            folder.mkdir()
            emitted=set()

            def get(role,k,n=None):
                spec=source_row[role]
                require(spec["shape"]==([k] if n is None else [k,n]) and
                        spec["format"]==("F32" if n is None else "Q8_0") and
                        spec["size"]==(4*k if n is None else n*k//32*34),"tensor extent")
                require(0<=spec["offset"]<=info.st_size-spec["size"],"source bounds")
                read.seek(spec["offset"])
                data=read.read(spec["size"])
                require(digest(data)==spec["sha256"]==target["source"][role],"original tensor "+role)
                return data

            def put(role,data):
                require(role not in emitted and target["outputs"][role]==[len(data),digest(data)],"target plane "+role)
                emitted.add(role)
                with (folder/(role+".bin")).open("xb") as out:
                    require(out.write(data)==len(data),"short write")

            def panel(prefix,suffix,raw,k,n):
                extent=((n+31)&~31)*k
                w,d=c.create_string_buffer(extent),c.create_string_buffer(extent//16)
                require(pack(k,n,raw,len(raw),w,len(w),d,len(d))==0,"native Q8_0 pack")
                put(f"{prefix}-w{suffix}",w)
                put(f"{prefix}-d{suffix}",d)

            for branch in ("attn","ffn"):
                panel(branch,"hd",get(f"hc_{branch}_down_inject",8192,260),8192,260)
                panel(branch,"hu",get(f"hc_{branch}_up",256,8192),256,8192)
            panel("shared","gu",get("ffn_gate_shexp",2048,512)+get("ffn_up_shexp",2048,512),2048,1024)
            panel("shared","down",get("ffn_down_shexp",512,2048),512,2048)
            put("shared-gate",get("ffn_gate_inp_shexp",2048))
            require(emitted==target["outputs"].keys(),"complete target layer")
            folder.replace(output/f"l{layer:02}")
        finish=os.fstat(read.fileno())
        require((info.st_ino,info.st_dev,info.st_size,info.st_mtime_ns)==
                (finish.st_ino,finish.st_dev,finish.st_size,finish.st_mtime_ns),"original file changed")
    (output/"manifest.json").write_bytes(manifest_raw)
    print("40 layers, 520 planes, source index",digest(source_raw))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","library","output","source","expected"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    pack_all(a.model,a.library,a.output,a.source,a.expected)
