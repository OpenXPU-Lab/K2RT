# SPDX-License-Identifier: Apache-2.0
"""Build only the two lane8 front weight sets from the pinned original GGUF."""
import argparse
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

def sha(blob):
    return sha256(blob).hexdigest()

def identity(handle):
    st=os.fstat(handle.fileno())
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","library","source","base_manifest","output"):
        parser.add_argument("--"+name.replace("_","-"),required=True,type=Path)
    args=parser.parse_args()
    base=json.loads(args.base_manifest.read_bytes())
    if base.get("source_index_sha256")!=sha(args.source.read_bytes()):
        raise ValueError("base/source identity")
    reference={r["layer"]:r["source"]["input"] for r in base["layers"] if r["layer"] in (8,17)}
    source=json.loads(args.source.read_bytes())
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("existing output")
    lib=c.CDLL(str(args.library.resolve(strict=True)))
    pack=lib.lane8_pack
    pack.argtypes=[c.c_void_p]*4
    pack.restype=c.c_int
    targets={i["layer"]:i["input"] for i in source["layers"] if i["layer"] in (8,17)}
    if len(targets)!=2 or set(reference)!={8,17}:
        raise ValueError("layer scope")
    digests=dict(schema="k2rt.q5lane8.weights.v1",source_index_sha256=base["source_index_sha256"],layers={})
    with args.model.open("rb") as model, TemporaryDirectory(dir=args.output.parent,prefix=".lane8-") as tmp:
        before=identity(model)
        if before[2]!=source["model_bytes"]:
            raise ValueError("model extent")
        pending=Path(tmp)/"weights"
        pending.mkdir()
        for layer,tensor in targets.items():
            if tensor["format"]!="Q5_K" or tensor["shape"]!=[2048,12288] or tensor["size"]!=2048*12288//256*176:
                raise ValueError("tensor contract")
            model.seek(tensor["offset"])
            raw=model.read(tensor["size"])
            if sha(raw)!=tensor["sha256"]:
                raise ValueError("tensor pin")
            if reference[layer]!=dict(bytes=tensor["size"],sha256=tensor["sha256"]):
                raise ValueError("base weight identity")
            sizes={"lane_wlo":25165824,"lane_whi":25165824,"lane_h":1572864}
            buffers=[c.create_string_buffer(n) for n in sizes]
            digests["layers"][str(layer)]={}
            if pack(raw,*buffers):
                raise ValueError("W8 split pack")
            out=pending/f"l{layer:02d}"
            out.mkdir()
            for role,buf in zip(sizes,buffers):
                body=buf.raw
                (out/(role+".bin")).write_bytes(body)
                digests["layers"][str(layer)][role]=dict(bytes=len(body),sha256=sha(body))
        if identity(model)!=before:
            raise ValueError("model identity changed during packing")
        (pending/"manifest.json").write_text(json.dumps(digests,sort_keys=True,indent=2)+"\n")
        pending.rename(args.output)
    print(json.dumps(digests,sort_keys=True))

if __name__=="__main__":
    main()
