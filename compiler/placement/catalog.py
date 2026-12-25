"""Read a little-endian GGUF v3 tensor directory without loading the weight payload."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct


def catalog(path):
    formats={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    with path.open("rb") as f:
        file_stat=os.fstat(f.fileno())
        limit=min(file_stat.st_size,64<<20)
        def take(n,keep=True):
            if n<0 or n>limit-f.tell(): raise ValueError("incomplete or oversized GGUF directory")
            if not keep:
                f.seek(n,1)
                return None
            result=f.read(n)
            if len(result)!=n: raise ValueError("truncated GGUF")
            return result
        def scalar(fmt): return struct.unpack("<"+fmt,take(struct.calcsize("<"+fmt)))[0]
        def string(keep):
            raw=take(scalar("Q"),keep)
            return raw.decode("utf8") if keep else None
        def value(kind,keep):
            if kind==8: return string(keep)
            if kind==9:
                element=scalar("I")
                n=scalar("Q")
                if n>2_000_000 or element not in {*formats,8}: raise ValueError("unsupported metadata array")
                if keep and n<=8192: return [value(element,True) for _ in range(n)]
                if element==8:
                    for _ in range(n): string(False)
                else: take(n*struct.calcsize("<"+formats[element]),False)
                return dict(type_id=element,length=n,values_omitted=True)
            if kind not in formats: raise ValueError("unsupported metadata type")
            return scalar(formats[kind])
        if take(4)!=b"GGUF" or scalar("I")!=3: raise ValueError("expected little-endian GGUF v3")
        count,meta=scalar("Q"),scalar("Q")
        if count>50000 or meta>10000: raise ValueError("directory limit")
        fields={}
        keys=set()
        alignment=32
        for _ in range(meta):
            name,kind=string(True),scalar("I")
            if name in keys: raise ValueError("duplicate metadata key")
            keys.add(name)
            keep=not name.startswith("tokenizer.")
            item=value(kind,keep)
            if name=="general.alignment":
                if kind!=4 or item not in (32,64,128,256): raise ValueError("alignment")
                alignment=item
            elif keep: fields[name]=item
        rows=[]
        names=set()
        for _ in range(count):
            name,dims=string(True),scalar("I")
            if name in names or not 1<=dims<=4: raise ValueError("invalid tensor entry")
            names.add(name)
            shape=[scalar("Q") for _ in range(dims)]
            if not all(shape): raise ValueError("empty tensor")
            rows.append(dict(name=name,shape=shape,type_id=scalar("I"),offset=scalar("Q")))
        start=(f.tell()+alignment-1)//alignment*alignment
        f.seek(0)
        digest=sha256(take(start)).hexdigest()
        final=os.fstat(f.fileno())
        if (file_stat.st_size,file_stat.st_mtime_ns)!=(final.st_size,final.st_mtime_ns):
            raise ValueError("file changed during scan")
    return dict(version=3,tensors=count,metadata=meta,alignment=alignment,data_offset=start,
                header_sha256=digest,size=final.st_size,directory=rows,fields=fields)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(catalog(args.gguf),indent=2)+"\n",encoding="utf8")
