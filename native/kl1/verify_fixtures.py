"""Replay NativeWeight against external original GGUF fixtures and plane SHA pins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile


def digest_file(path):
    h=sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20),b""):
            h.update(block)
    return h.hexdigest()


def check_case(executable,root,temp,case):
    def fixture(key):
        name=case[key]
        if not name or Path(name).name!=name:
            raise ValueError("fixture filename")
        path=root/name
        if digest_file(path)!=case[key+"_sha256"]:
            raise ValueError(f"{case['name']}: mismatched source SHA")
        return str(path)

    out=temp/"packed"
    src=fixture("raw")
    second=[fixture("raw1")] if case.get("raw1") else []
    cmd=[str(executable),str(case["num"]),str(case["k"]),str(case["n"]),src,str(out),*second]
    pack_output=subprocess.check_output(cmd,text=True)
    n_padded,*descriptors=pack_output.strip().split()
    hasher=sha256()
    planes=[]
    consumed=0
    with out.open("rb") as handle:
        for item in descriptors:
            offset,extent=map(int,item.split(":"))
            if offset!=consumed or extent<=0:
                raise ValueError("unexpected plane layout from test executable")
            plane=sha256()
            remaining=extent
            while remaining:
                block=handle.read(min(remaining,4<<20))
                if not block:
                    raise ValueError("partial packed plane")
                plane.update(block)
                hasher.update(block)
                remaining-=len(block)
            consumed+=extent
            planes.append(plane.hexdigest())
        if handle.read(1):
            raise ValueError("unrecognized packed tail")
    packed=hasher.hexdigest()
    expected=case["expected"]
    if expected["planes"]!=planes or expected.get("packed",packed)!=packed:
        raise ValueError(f"{case['name']}: final byte identity differs")
    out.unlink()
    return dict(name=case["name"],k=case["k"],n=case["n"],physical_n=int(n_padded),
                bytes=consumed,packed_sha256=packed,planes_sha256=planes,
                source_sha256=case["raw_sha256"],source2_sha256=case.get("raw1_sha256"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable",type=Path)
    p.add_argument("cases",type=Path)
    p.add_argument("--receipt",type=Path)
    args=p.parse_args()
    cases=json.loads(args.cases.read_bytes())
    records=[]
    with tempfile.TemporaryDirectory() as scratch:
        for case in cases:
            record=check_case(args.executable.resolve(),args.cases.resolve().parent,Path(scratch),case)
            records.append(record)
            print(case["name"],record["bytes"],record["packed_sha256"],flush=True)
    if args.receipt:
        with args.receipt.open("x",encoding="utf8") as handle:
            json.dump(dict(passed=True,cases=records),handle,indent=2)
            handle.write("\n")


if __name__=="__main__":
    main()
