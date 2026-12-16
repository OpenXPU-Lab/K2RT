# SPDX-License-Identifier: Apache-2.0
"""Prepare either GDN30 lane8 mode in a new tree, leaving normal10 unchanged."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil

from generate import OPERATORS,emit

def sha(data):
    return sha256(data).hexdigest()

def replace_once(text,a,b):
    if text.count(a)!=1:
        raise ValueError("base adapter drift: "+a)
    return text.replace(a,b)

def read_manifest(path):
    return json.loads(path.read_bytes())

def check_weights(root):
    m=read_manifest(root/"manifest.json")
    if set(m["layers"])!={"8","17"}:raise ValueError("lane layers")
    names=set()
    for layer,roles in m["layers"].items():
        for role,record in roles.items():
            f=root/f"l{int(layer):02d}"/f"{role}.bin"
            if f.is_symlink() or f.stat().st_size!=record["bytes"] or sha(f.read_bytes())!=record["sha256"]:
                raise ValueError("lane data integrity "+role)
            names.add(f.relative_to(root).as_posix())
    if names!={p.relative_to(root).as_posix() for p in root.rglob("*.bin")}:raise ValueError("unexpected data fields")

def prep(normal,out,mode,lane_images,weights,host_only):
    normal=normal.resolve(strict=True)
    out=out.resolve()
    if out.exists() or out.is_relative_to(normal):
        raise ValueError("new output directory outside the base")
    if not (normal/"READY").is_file():raise ValueError("normal10 READY missing")
    if not host_only:
        check_weights(weights)
    out.mkdir()
    if host_only:
        manifest=out/"synthetic-manifest.json"
        m=dict(schema="k2rt.q5lane8.weights.v1",layers={str(l):{r:dict(bytes=n,sha256=sha(f"host-{l}-{r}".encode()))
            for r,n in (("lane_wlo",25165824),("lane_whi",25165824),("lane_h",1572864))} for l in (8,17)})
        manifest.write_text(json.dumps(m,sort_keys=True)+"\n")
    else:
        manifest=weights/"manifest.json"
    meta=emit(mode,normal/"native/gdn",manifest,out/"tables")
    shutil.copytree(normal/"native",out/"native",ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(normal/"graph",out/"graph",ignore=shutil.ignore_patterns("__pycache__"))
    g=out/"native/gdn"
    for n in ("gdn46_data.inc","gdn_weights.inc","images.json"):
        shutil.copyfile(out/"tables"/n,g/n)
    for name,before,after in (
        ("gdn_owner.inc","std::size(assets)==254","std::size(assets)==256"),
        ("gdn46_plan.h","image_count=17",f"image_count={meta['image_count']}"),
    ):
        path=g/name
        path.write_text(replace_once(path.read_text(),before,after),newline="\n")
    if host_only:
        (out/"HOST_ONLY").write_text(mode+"\n")
        return
    registry=read_manifest(out/"tables/images.json")["images"]
    new=meta["images_by_role"]
    images=out/"images"
    images.mkdir()
    for item in registry:
        role=item["role"]
        if role in new:
            name=new[role]
            expected=read_manifest(OPERATORS/"manifest.json")["verification"]["built_images"][name]
            pairs=[]
            for side in ("a","b"):
                stem=lane_images/side/name
                pair=[stem.with_suffix("."+e).read_bytes() for e in ("bin","elf","ll")]
                for e,raw in zip(("bin","elf","ll"),pair):
                    if sha(raw)!=expected[e]["sha256"] or len(raw)!=expected[e]["bytes"]:
                        raise ValueError("rebuild pin "+role)
                pairs.append(pair)
            if pairs[0]!=pairs[1]:raise ValueError("cold images differ "+role)
            data=pairs[0][0].ljust(item["loader_bytes"],b"\0")
        else:
            data=(normal/"images"/(role+".bin")).read_bytes()
        n=item["raw_bytes"]
        if len(data)!=item["loader_bytes"] or any(data[n:]) or sha(data)!=item["loader_sha256"] or sha(data[:n])!=item["raw_sha256"]:
            raise ValueError("loader pin "+role)
        (images/(role+".bin")).write_bytes(data)
    stage=out/"native/gdn_stage.py"
    marker='    (out/"assets/gdn/weights").symlink_to(weights.resolve(),target_is_directory=True)'
    text=replace_once(stage.read_text(),marker,marker+
        '\n    (out/"assets/gdn/lane8").symlink_to(Path('+repr(str(weights.resolve()))+'),target_is_directory=True)')
    stage.write_text(text,newline="\n")
    (out/"READY").write_text(sha(manifest.read_bytes())+"\n")

def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("lane","canonical"))
    cli.add_argument("normal",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--lane-images",type=Path)
    cli.add_argument("--weights",type=Path)
    cli.add_argument("--host-only",action="store_true")
    a=cli.parse_args()
    if not a.host_only and (a.lane_images is None or a.weights is None):cli.error("runtime needs images and weights")
    prep(a.normal,a.out,a.mode,a.lane_images,a.weights,a.host_only)

if __name__=="__main__":
    main()
