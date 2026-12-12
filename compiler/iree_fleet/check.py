"""Offline image, bytecode, interval and negative tests using build evidence."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from graph import TILES,IMAGE,emit,validate,plan
from compare import counters,require,summarize
from verify import _review,verify,OUTPUTS

MOCK_HEADER="14062bae50868bde5b1ab408a3c3309224c7d8cdbc96839d20547f600b9eba39"
MOCK_WEIGHT="caf28ccb27eca74ee32c6abcd30fdf1adc71021a391ea53dae5069f0e1a724cc"
MOCK_OUTPUT={0:OUTPUTS[0],1:OUTPUTS[1],
             8:"0b60da1bfc51229b97de46ec13dae78903a66f270ef382d7d288e346db5666b5",
             544:"1854b9426eb2cc1c50cc7f66b588ff472712e6d99e04461e54dbfdc2c0370e76"}

def reject(fn):
    try: fn()
    except ValueError: return
    raise AssertionError("tampering accepted")

def inspect(root):
    manifest=json.loads((root/"plan.json").read_bytes())
    vm=(root/"gate.vmfb").read_bytes()
    img=(root/"release/ptq.bin").read_bytes()
    require(sha256(vm).hexdigest()==manifest["vmfb_sha256"]==
            "82b84ab62d2be17286bd73ecc236bce87fe01036e04ce839979bc76c61999b9c","unreviewed VMFB")
    require(len(vm)==manifest["vmfb_bytes"] and vm.count(img)==1 and
            vm.index(img)==manifest["image_offset"] and manifest["image_sha256"]==IMAGE,"embedded image")
    require((root/"gate.mlir").read_text()==emit(img),"HAL source mismatch")
    dump=(root/"gate.dump.txt").read_text()
    funcs=dict(re.findall(r"vm.func @(\w+)\(.*?\{(.*?)\n\}",dump,re.S))
    require(set(funcs)=={"record",*TILES} and
            funcs["record"].count("@hal.command_buffer.dispatch")==1 and
            funcs["record"].count("@hal.executable.create")==1,"unexpected bytecode")
    require(set(manifest["entries"])==set(TILES),"entry names")
    for key,n in TILES.items():
        p=manifest["entries"][key]
        require(funcs[key].count("vm.call @hal.device.queue.execute(")==n==p["tiles"],"queue count")
        validate(p)
    p=plan(8)
    for field,value in (("h2d",0),("d2h",0),("peak_guarded_bytes",44159),("rows",32)):
        changed=deepcopy(p)
        changed[field]=value
        reject(lambda:validate(changed))
    for index,field,value in ((2,"offset",0),(3,"offset",p["live"][2]["offset"]),
                             (2,"last",4),(2,"last",2),(4,"first",3),(4,"size",35969)):
        changed=deepcopy(p)
        changed["live"][index][field]=value
        reject(lambda:validate(changed))
    reject(lambda:emit(img[:-1]+bytes([img[-1]^1])))
    for n in (0,True,-1,545): reject(lambda:plan(n))
    only_mock={}
    for count in (0,1,8,544):
        folder=root/"mock"/str(count)
        output=MOCK_OUTPUT[count]
        info=_review(folder,count,MOCK_HEADER,MOCK_WEIGHT,output)
        summarize(folder,info,True)
        reject(lambda:verify(folder,count))
        h=json.loads((folder/"hal.json").read_bytes())
        for field in ("matched","dispatch_records","released","queue_calls","completed","invoke_ns"):
            changed=dict(h)
            changed[field]=0 if field=="invoke_ns" else h[field]+1
            reject(lambda:counters(json.dumps(changed),count,info["timing_ns"]["stream_wall"]))
        only_mock[count]=dict(rows=info["matching_rows"],events=info["trace_events"],
                              queue_calls=h["queue_calls"],output_sha256=output)
    return dict(scope="offline mock and bytecode only",vmfb=manifest["vmfb_sha256"],
                bytes=len(vm),image_bytes=len(img),entries=TILES,descriptor_negatives=15,
                hal_receipt_negatives=24,real_weight_pin_rejections=4,mock=only_mock)
if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2))
