# SPDX-License-Identifier: Apache-2.0
"""Apply the public HC40 increment after wide/overlap and GDN staging."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from layout import IMAGE_ROLES, generate

EXPECTED="94f5264150b5f646a66c51c7a076bf83dd66913cd26155a6de1289694a04b821"


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("HC40 overlay anchor: " + old[:96])
    return text.replace(old,new)


def source_overlay(resident,gdn):
    if not all(x in resident for x in ("K2RT52_OVERLAP","gdn_load();","gdn_bind();","k2rt46_top8_rows_v1")):
        raise ValueError("expected reviewed wide/overlap and GDN stage")
    resident='#include "hc.h"\n#include "shared.h"\n'+resident
    resident=once(resident,'#include "plan.inc"','#include "plan.inc"\n#include "hc46-plan.inc"')
    resident=once(resident,'#include "owner.inc"','#include "owner.inc"\n#include "owner-hc46.inc"')
    resident=once(resident,"        head_load(model);","        head_load(model);\n        hc46_load();")
    for reg,tail in (("data_report"," && !data_report.releases"),("ready_report"," &&")):
        start=resident.index(f"{reg}.allocations==")+len(f"{reg}.allocations==")
        stop=resident.index(tail,start)
        if "std::size(pools)" not in resident[start:stop]:
            raise ValueError("HC40 allocation ledger")
        resident=resident[:stop]+"+hc46_pool_count()"+resident[stop:]
    resident=once(resident,"        bound_count++;","        ++hc46_bound_per_pd[pd];\n        bound_count++;")
    report='        rc(k2rt_v04_report_state(s,&ready_report),"resident report");'
    resident=once(resident,report,"        hc46_bind();\n"+report)
    resident+="""
extern "C" int k2rt46_hc_shared_host_v1(void *ptr,uint32_t layer,uint32_t role,const float *x,float *y) try {
    auto * p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.hc46_host(layer,role,x,y);}):-1;
} catch(...){return -1;}
"""
    gdn=once(gdn,"            ++bound_count;","            ++hc46_bound_per_pd[pd];\n            ++bound_count;")
    return resident,gdn


def digest(data):
    return sha256(data).hexdigest()


def stage(out,hc,shared):
    src,assets,provider=(out/name for name in ("src","assets","provider"))
    if not all(p.is_dir() for p in (src,assets,provider)):
        raise ValueError("expected prepared src, assets and provider")
    packed=assets/"hc40/weights/manifest.json"
    # The deployed manifest is hashed in CRLF form, independent of checkout settings.
    raw=(HERE/"expected.json").read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
    if digest(raw)!=EXPECTED or raw!=packed.read_bytes():
        raise ValueError("HC40 weight manifest")
    m=json.loads(raw)
    loaders={}
    for family,role,_ in IMAGE_ROLES:
        label=family+"-"+role
        im=m[label]
        root=hc if family=="hc" else shared
        body=(root/(role+".bin")).read_bytes()
        n=im["raw_bytes"]
        if not 0<n<=len(body)==im["loader_bytes"] or any(body[n:]) or digest(body)!=im["loader_sha256"] or (
                digest(body[:n])!=im["raw_sha256"] or digest((root/(role+".elf")).read_bytes())!=im["elf_sha256"]):
            raise ValueError("HC40 loader "+label)
        loaders[assets/"hc46"/(label+".bin")]=body
    w=(shared/"ordered.bin").read_bytes()
    if w!=loaders[assets/"hc46/hc-ordered.bin"] or digest((shared/"ordered.elf").read_bytes())!=m["hc-ordered"]["elf_sha256"]:
        raise ValueError("HC40 shared SDNN handle must match HC ordered")
    r,g=source_overlay((src/"resident.cpp").read_text(encoding="utf8"),
                       (src/"gdn_owner.inc").read_text(encoding="utf8"))
    material={src/name:(HERE/name).read_bytes() for name in
              ("hc.cpp","hc.h","shared.cpp","shared.h","owner-hc46.inc","hc40.h")}
    material[src/"hc46-plan.inc"]=generate(m).encode()
    material.update(loaders)
    for path in material:
        if path.exists() or path.is_symlink():
            raise ValueError("already staged: "+path.name)
    for path,body in material.items():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as dst:
            dst.write(body)
    replace={src/"resident.cpp":r.encode(),src/"gdn_owner.inc":g.encode()}
    for path,body in replace.items():
        path.write_bytes(body)
    ledger={p.relative_to(out).as_posix():digest(b) for p,b in (material|replace).items()}
    ledger[packed.relative_to(out).as_posix()]=EXPECTED
    with (out/"hc40-stage.json").open("x",encoding="utf8") as f:
        json.dump(ledger,f,indent=2,sort_keys=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("out","hc_loaders","shared_loaders"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    stage(a.out.resolve(strict=True),a.hc_loaders.resolve(strict=True),a.shared_loaders.resolve(strict=True))
