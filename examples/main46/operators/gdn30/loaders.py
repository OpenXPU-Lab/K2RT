# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
plan=json.loads((here.parents[1]/"native/gdn/images.json").read_bytes())
out,head=map(Path,sys.argv[1:])
result=out/"admitted"
result.mkdir()
reuse={"d46quant":"quant.loader.bin","d46out":"onchip.loader.bin"}
for im in plan["images"]:
    role=im["role"]
    n=im["raw_bytes"]
    if role in reuse:
        raw=(head/reuse[role]).read_bytes()
    else:
        paths=[(out/side/role) for side in ("a","b")]
        for suffix in (".bin",".elf",".ll"):
            a,b=[p.with_suffix(suffix).read_bytes() for p in paths]
            if a!=b: raise ValueError("cold rebuild "+role+suffix)
        raw=paths[0].with_suffix(".bin").read_bytes()
    if len(raw) not in (n,im["loader_bytes"]) or any(raw[n:]) or sha256(raw[:n]).hexdigest()!=im["raw_sha256"]:
        raise ValueError("raw pin "+role)
    loader=raw.ljust(im["loader_bytes"],b"\0")
    if sha256(loader).hexdigest()!=im["loader_sha256"]: raise ValueError("loader pin "+role)
    (result/(role+".bin")).write_bytes(loader)
    print(role,im["loader_sha256"],flush=True)
