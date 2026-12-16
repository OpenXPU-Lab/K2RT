#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage the QSA owner on a reviewed HC40 Joint output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"direct"))
from apply_direct import owner,once
E1={'0bf5bbba3cc031070c35a28c04f9a5357a2f8f4c3aaf08e2ffcb4a6ca9f36090','8778cfe17514b2a7ac68eb47afbcbe1486bb992a100f5540b4ac676650602ad1','9c394637833d678765bdc555ab2dfd5616a1bfcd611c1da9b201e5734fb2aee9'}
RUNTIME='edc16912366dc53564c9985c5790c8a74406953ba0404718d1c6f630f2c1a3fa'
def contents(value):
    return value if isinstance(value,bytes) else value.read_bytes()
def check_e1(files):
    for name,value in files.items():
        data=contents(value)
        if sha256(data).hexdigest() in E1 or (
            name.endswith((".h",".inc",".cpp",".json")) and b"k2rt46_q5_w8_ew_m1" in data
        ):
            raise ValueError(f"retired E1 identity in unified stage: {name}")
def overlay(files,loaders):
    files=dict(files)
    with TemporaryDirectory() as temp:
        stage=Path(temp)
        (stage/"resident.cpp").write_bytes(contents(files["resident.cpp"]))
        owner(stage,40,64)
        resident=(stage/"resident.cpp").read_text()
        resident=once(resident,"        qsa_alloc();\n        head_load(model);\n        hc46_load();",
                      "        head_load(model);\n        hc46_load();\n        qsa_alloc();")
        if resident.count("+(qsa_slot_!=0)")!=2 or "        hc46_bind();\n        qsa_bind();" not in resident:
            raise ValueError("HC40 data or post-HC binding order changed")
        files["resident.cpp"]=resident.encode()
        files["qsa46.hpp"]=(stage/"qsa46.hpp").read_bytes()
        qsa=(stage/"qsa_owner.inc").read_text()
    qsa=once(qsa,'    rc(k2rt_v04_alloc(s,0,sizeof(qsa46::Panel),&qsa_slot_),"QSA allocation");',"""
    const auto other=std::count_if(std::begin(pools),std::end(pools),
        [](const Pool &p){return p.id && p.pd==0;});
    check(other+unsigned(hc46_pools[0].id!=0)<32,"unified QSA data slot cap");
    rc(k2rt_v04_alloc(s,0,sizeof(qsa46::Panel),&qsa_slot_),"QSA allocation");""")
    qsa=once(qsa,'          (base&0xffffffffULL)+sizeof(qsa46::Panel)<=(1ULL<<32),"QSA allocation extent");',"""
          (base&0xffffffffULL)+sizeof(qsa46::Panel)<=(1ULL<<32),"QSA allocation extent");
    const auto &hc=hc46_pools[0];
    check(!hc.id || (hc.id!=qsa_slot_ && (hc.base+hc.size<=base || base+sizeof(qsa46::Panel)<=hc.base)),
          "QSA/HC40 arena alias");
    std::fprintf(stderr,"K46 QSA unified arena pd=0 bytes=%zu\\n",sizeof(qsa46::Panel));""")
    qsa=once(qsa,'    const uint64_t mm=bind_image(0,matmul,false), sm=bind_image(0,softmax,false);',"""
    const bool hc=hc46_pools[0].id!=0;
    const unsigned expected=hc?40:34;
    const auto base=hc46_bound_per_pd[0], peer=hc46_bound_per_pd[1];
    check(hc==(hc46_pools[1].id!=0) && base==expected && peer==expected &&
          base+2<=hc46_plan::program_limit && base+peer==bound_count,"unified QSA baseline bindings");
    const uint64_t mm=bind_image(0,matmul,false), sm=bind_image(0,softmax,false);
    check(hc46_bound_per_pd[0]==base+2 && hc46_bound_per_pd[1]==peer &&
          hc46_bound_per_pd[0]+peer==bound_count,"unified QSA final bindings");
    std::fprintf(stderr,"K46 QSA unified bindings pd0_base=%u pd0_final=%u pd1=%u cap=%u\\n",
                 base,hc46_bound_per_pd[0],peer,hc46_plan::program_limit);""")
    files["qsa_owner.inc"]=qsa.encode()
    expected={"matmul":"90e315a998c3b4addd3af1af0449a796b03370fb6268e03255547c2d209769d9",
              "softmax":"c25a79a9644f10a51ea768b7fc200d4b9cbbf25e146716e9a80f10814c604176"}
    for name,pin in expected.items():
        payload=(loaders/f"{name}.bin").read_bytes()
        if sha256(payload).hexdigest()!=pin:
            raise ValueError("unified QSA image identity")
        files[f"assets/qsa/{name}.bin"]=payload
    check_e1(files)
    return files

def stage(src,assets,loaders,runtime,receipt):
    if sha256(runtime.read_bytes()).hexdigest()!=RUNTIME:
        raise ValueError("expected the reviewed 64-program runtime")
    inputs={"resident.cpp":(src/"resident.cpp").read_bytes(),
            "gdn_owner.inc":(src/"gdn_owner.inc").read_bytes(),
            "gdn46_data.inc":(src/"gdn46_data.inc").read_bytes(),
            "owner-hc46.inc":(src/"owner-hc46.inc").read_bytes()}
    if not all(token in inputs["resident.cpp"] for token in
               (b"K2RT52_OVERLAP",b"hc46_bound_per_pd",b"gdn_bind();")):
        raise ValueError("expected a qualified HC40/GDN/overlap owner")
    if receipt.exists() or any((src/name).exists() for name in ("qsa46.hpp","qsa_owner.inc")) or (assets/"qsa").exists():
        raise ValueError("QSA staging destination already exists")
    out=overlay(inputs,loaders)
    changes={name:value for name,value in out.items() if name not in inputs or value!=inputs[name]}
    if set(changes)!={"resident.cpp","qsa46.hpp","qsa_owner.inc","assets/qsa/matmul.bin","assets/qsa/softmax.bin"}:
        raise ValueError("unexpected staged QSA file set")
    (assets/"qsa").mkdir()
    for name,blob in changes.items():
        dest=assets/name.removeprefix("assets/") if name.startswith("assets/") else src/name
        dest.write_bytes(blob)
    report={"schema":"k2rt.main46.qsa.public-stage.v1","runtime_sha256":RUNTIME,
            "expected_bindings":{"candidate":[42,40],"control":[36,34]},
            "inputs":{name:sha256(blob).hexdigest() for name,blob in inputs.items()},
            "changes":{name:sha256(blob).hexdigest() for name,blob in changes.items()}}
    with receipt.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(report,out,indent=2,sort_keys=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("src","assets","loaders","runtime","receipt"):
        p.add_argument(arg,type=Path)
    stage(**vars(p.parse_args()))
