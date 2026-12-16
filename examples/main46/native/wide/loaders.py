# SPDX-License-Identifier: Apache-2.0
"""Verify raw, ELF and loader identities before publishing any loader."""
from pathlib import Path
from hashlib import sha256
import sys, json
def check(data, pin):
    if sha256(data).hexdigest()!=pin:
        raise ValueError("image drift: wanted "+pin+", got "+sha256(data).hexdigest())
def main(src, out):
    images=json.loads(Path(__file__).with_name("images.json").read_bytes())
    if sorted(images)!=["append","fold16","fold8","gather","mac16","mac8","scatter"]:
        raise ValueError("handle order")
    files={}
    for role,m in images.items():
        elf=(src/(role+".elf")).read_bytes()
        raw=(src/(role+".bin")).read_bytes()
        check(elf,m["elf_sha256"])
        check(raw,m["raw_sha256"])
        align=256 if role.startswith("mac") else 64
        if len(raw)!=m["raw_bytes"] or (len(raw)+align-1)//align*align!=m["loader_bytes"]:
            raise ValueError("image extent")
        loader=raw.ljust(m["loader_bytes"],b"\0")
        check(loader,m["loader_sha256"])
        files[role+".bin"]=loader
        files[role+".elf"]=elf
    out.mkdir()
    for name,data in files.items():
        (out/name).write_bytes(data)
        print(name,sha256(data).hexdigest())
if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
