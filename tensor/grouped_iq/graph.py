"""Real hot graph capture. Default build never enters a KL1 launch path."""
import json
from pathlib import Path
import shutil
import direct
from preserve_tiled import CONTROL, native_first
from prefill_only import audit_prefill

EXPECTED=[
    "7aaaaf5607cfab2009ad3bbe507915cc1877199444c44fc81e6732e3908d8f0e",
    "fdc1283161c2854f6b81ca1a593c5575e5ad9cdabb8ece87df507a34cb8ee888",
    "ba3c623ce2f5c161f011c836defe80486492b6b592b4a22c2041a0fe7a05eed2"]
FILES=["request.bin","arena.bin","result.bin"]

def run(adapter=None):
    src=direct.HERE
    base=direct.BASE
    here=Path.cwd()/"iq-includes"
    here.mkdir()
    route=native_first((src/"route.inc").read_bytes())
    anchor='if (getenv("K2RT_IQ_GRAPH") && !params->use_ref &&'
    direct.require(route.count(anchor)==1,"dispatch anchor")
    direct.require(direct.digest(src/"grid.bin")=="05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54","grid")
    (here/"route.inc").write_text((src/"capture.inc").read_text()+"\n"+route.replace(anchor,anchor+" ids->ne[1] > 1 &&"))
    header="#include <unistd.h>\n"+(src/"iq_grouped.h").read_text()
    if adapter is not None:
        header=adapter.header(src)+header
    (here/"iq_grouped.h").write_text(header)
    shutil.copy2(src/"libk2rt_iq_grouped.so",here/"libk2rt_iq_grouped.so")
    direct.HERE=here
    direct.audit.verify=audit_prefill
    original=direct.link_iq
    def link(env,exe):
        original(env,exe)
        shutil.copy2(src/"grid.bin",base/"grid.bin")
        if adapter is not None:
            adapter.stage(src,base,env)
    direct.link_iq=link
    direct.run("G")
    path=base/"summary.json"
    d=json.loads(path.read_bytes())
    d["same_control_logits"]=tuple(d["hot_sha256"])==CONTROL
    direct.require(d["same_control_logits"],"hot four-row vocabulary")
    d["arm"]="GFX"
    d["mode"]="CPU capture at first hot L0 M1 down"
    d["hook"]=json.loads((base/"hook.json").read_bytes())
    direct.require(d["hook"]["pid"]>0 and d["hook"]["call"]==4,"hot callback")
    actual=[direct.digest(base/f) for f in FILES]
    d["hook"].update(sha256=dict(zip(FILES,actual)),matches_frozen=actual==EXPECTED,
                     activation=direct.digest(base/"activation.f32"),device_submissions=0)
    if adapter is not None:
        direct.require(actual==EXPECTED,"unexpected graph inputs")
        adapter.finish(base,d)
    path.write_text(json.dumps(d,indent=2))
    print(json.dumps(d))

if __name__=="__main__":run()
