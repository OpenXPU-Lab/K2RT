"""One fixed hot M1 child. Requires a fresh, independently accepted live window."""
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
from graph import run
from direct import digest,require
from verify_full import verify

DSO=Path((os.environ["K2RT_SDK_ROOT"] + '/xre/so'))
PINS={"k2rt-iq2-full":"9028eee33788e04051553617963cbd90831291c281ccdecb5b8a863a97da87e1",
      "libk2rt.so":"20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b",
      "iq2.bin":"e983b3aef5cf660977927dedfd8f6dc80481d0f92a7a11d04ff8591f54525d73"}
SDK="9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0"

def header(src):
    return (src/"attach.h").read_text()+"\n"

def stage(src,base,env):
    require(digest(DSO/"libxpurt.so.1")==SDK,"XRE identity")
    for name,pin in PINS.items():
        require(digest(src/name)==pin,name)
        shutil.copyfile(src/name,base/name)
        (base/name).chmod(0o500 if name=="k2rt-iq2-full" else 0o400)
        require(digest(base/name)==pin,name)
    child_env=dict(PATH="/usr/bin:/bin",LC_ALL="C",LD_LIBRARY_PATH=str(DSO))
    deps=subprocess.check_output(["/usr/bin/ldd","-r",str(base/"k2rt-iq2-full")],
        env=child_env,cwd=base,stderr=subprocess.STDOUT,timeout=10).decode()
    (base/"child.ldd").write_text(deps)
    require("not found" not in deps and "undefined symbol" not in deps and
            f"libxpurt.so.1 => {DSO}/libxpurt.so.1 " in deps and
            f"libk2rt.so => {base}/libk2rt.so " in deps,"child loader")
    (base/"child.args.json").write_text(json.dumps(dict(
        argv=["./k2rt-iq2-full","run","iq2full"],env=child_env,sha=PINS,sdk=SDK)))

def finish(base,d):
    proc=json.loads((base/"child.json").read_text())
    require(proc["child"]>0 and proc["child"]!=proc["parent"]==d["hook"]["pid"] and
            proc["status"]==0 and proc["end_ns"]>proc["start_ns"]>0,"child status")
    receipt=verify(base,"run","iq2full")
    data=(base/"published.bin").read_bytes()
    require(data==(base/"y.bin").read_bytes()==(base/"result.bin").read_bytes(),"published output")
    require(all(digest(base/n)==s for n,s in PINS.items()) and digest(DSO/"libxpurt.so.1")==SDK,
            "post-run identity")
    d["arm"]="GFL"
    d["mode"]="CPU graph, one hot L0 M1 IQ2_XXS down via PD0 child with independent vec_dot and readback"
    d["hook"].update(device_submissions=1,child=proc,child_sha256=PINS,sdk_sha256=SDK,
                     published=digest(base/"published.bin"),checked=receipt)

if __name__=="__main__":
    run(sys.modules[__name__])
