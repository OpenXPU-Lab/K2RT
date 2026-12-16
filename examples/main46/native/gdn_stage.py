# SPDX-License-Identifier: Apache-2.0
"""Apply the repaired GDN30 plan to a newly created public MAIN46 stage."""
from hashlib import sha256
from pathlib import Path
import json
import re
import shutil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import cache_overlay
G=HERE/"gdn"

def once(text,a,b):
    if text.count(a)!=1: raise ValueError(a)
    return text.replace(a,b)

def selfcheck(m):
    data=(G/"gdn46_data.inc").read_text()
    for img in m["images"]:
        row, = [r for r in data.splitlines() if r.startswith('{"'+img["role"]+'","')]
        expect=[img["role"],img["symbol"],img["loader_sha256"]]
        rendered="{"+",".join(json.dumps(x) for x in expect)+","+",".join(map(str,[img["loader_bytes"],
          img["clusters"],img["cores"],int(img["engine"]=="sdnn"),len(img["kinds"])]))+",{"+",".join(map(str,img["kinds"]))+"}},"
        if rendered!=row: raise ValueError("GDN image ABI table "+img["role"])

def stage(out,images,weights):
    src=out/"src"
    m=json.loads((G/"images.json").read_bytes())
    selfcheck(m)
    expected=(HERE/"weights/expected.json").read_bytes()
    if (weights/"manifest.json").read_bytes()!=expected: raise ValueError("packed model manifest SHA and scope")
    resident=(src/"resident.cpp").read_text()
    resident='#include "gdn46_native.h"\n'+resident
    resident=once(resident,'#include "owner.inc"','#include "owner.inc"\n#include "gdn_owner.inc"')
    resident=once(resident,'k2rt_v04_report data_report{};','gdn_load();\n        k2rt_v04_report data_report{};')
    resident=once(resident,'head_bind();','head_bind(); gdn_bind();')
    resident+='''
extern "C" int k2rt46_gdn_v1(void *ptr,uint32_t layer,uint32_t rows,const float *x,
                 const float *r,const float *state,float *y,float *nr,float *ns) try {
    auto *p=static_cast<Session*>(ptr);
    if(!p || !rows || rows>4096 || !gdn46::get_layer(layer))return -1;
    return p->invoke([&]{return p->owner.gdn_run(layer,rows,x,r,state,y,nr,ns);});
} catch(...){return -1;}
'''
    plan=(src/"plan.inc").read_text()
    match=re.search(r"(constexpr Pool pools\[\]=\{\n)(.*?)(\n\};)",plan,re.S)
    if not match: raise ValueError("MAIN46 pools")
    entries=[int(x) for x in re.findall(r"\{(\d+),\d+,\d+ULL\}",match[2])]
    if sorted(entries)!=list(range(21)): raise ValueError("MAIN46 expected 21 pools")
    added=[]
    for pd, sizes in enumerate(m["arena_bytes"]):
        for i,n in enumerate(sizes):
            if not 0<n<2**32 or n%256: raise ValueError("GDN aperture shape")
            added.append(f"{{{21+3*pd+i},{pd},{n}ULL}},")
    p=match.end(2)
    plan=plan[:p]+"\n"+"\n".join(added)+plan[p:]
    plan+='\nnamespace plan {\nconstexpr unsigned gdn_pool_slots[2][3]={{21,22,23},{24,25,26}};\n}\n'
    material={"resident.cpp":resident.encode(),"gdn_owner.inc":(G/"gdn_owner.inc").read_bytes()}
    cache_overlay.apply(material)
    for name in ("gdn46_native.cpp","gdn46_native.h","gdn46_plan.h","gdn46_data.inc","gdn_weights.inc"):
        material[name]=(G/name).read_bytes()
    material["plan.inc"]=plan.encode()
    (out/"assets/gdn/images").mkdir(parents=True)
    for img in m["images"]:
        filename=img["role"]+".bin"
        sealed=(images/filename).read_bytes()
        n=img["raw_bytes"]
        if img["pc"]!=0 or len(sealed)!=img["loader_bytes"] or any(sealed[n:]) or (
                sha256(sealed).hexdigest()!=img["loader_sha256"] or sha256(sealed[:n]).hexdigest()!=img["raw_sha256"]):
            raise ValueError("GDN image pin "+filename)
        shutil.copyfile(images/filename,out/"assets/gdn/images"/filename)
    (out/"assets/gdn/weights").symlink_to(weights.resolve(),target_is_directory=True)
    for name,b in material.items():
        (src/name).write_bytes(b)

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        selfcheck(json.loads((G/"images.json").read_bytes()))
    else:
        stage(*(Path(x).resolve() for x in sys.argv[1:]))
