"""Compile the admitted PTQ32 image into a fixed synchronous tiled HAL program."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"deep"))
from planner import Range,allocate,verify,check

IMAGE="be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844"
TILES={"single":1,"eight":8,"full":544}

def plan(n):
    check(type(n) is int and n in TILES.values(),"unsupported tile count")
    # Closed epochs: stage and verify, dispatch, then read and verify all slots.
    ranges=[Range("code",0,3*n,1792),Range("x",0,3*n,5248)]
    for i in range(n):
        for name,size in (("w",35968),("y",1152)):
            ranges.append(Range(name+str(i),3*i+1,3*i+3,size))
    offsets,peak=allocate(ranges)
    check(peak==44160 and all(offsets[name+str(i)]==offsets[name+"0"]
          for name in ("w","y") for i in range(n)),"slot reuse")
    return dict(tiles=n,rows=32*n,weight_bytes=35840*n,output_bytes=128*n,
                peak_guarded_bytes=peak,h2d=7040+37120*n,d2h=88320*n,
                live=[dict(**vars(r),offset=offsets[r.name]) for r in ranges])

def validate(p):
    ref=plan(p["tiles"])
    live=p["live"]
    verify([Range(**{k:v for k,v in r.items() if k!="offset"}) for r in live],
           {r["name"]:r["offset"] for r in live},p["peak_guarded_bytes"])
    check(json.dumps(ref,sort_keys=True)==json.dumps(p,sort_keys=True),"changed transfer, layout or lifetime")

def emit(image):
    check(sha256(image).hexdigest()==IMAGE,"wrong device image")
    ir="""module @bonsai {
  hal.executable @ptq {
    hal.executable.binary @image attributes {
      data = dense<"0xHEX"> : vector<1660xi8>, format = "kl1-pd1-ptq32-v1"
    }
  }
  util.func public @record(%x: !hal.buffer, %w: !hal.buffer, %y: !hal.buffer) -> !hal.command_buffer {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %nx = arith.constant 5120 : index
    %nw = arith.constant 35840 : index
    %ny = arith.constant 1024 : index
    %aff = arith.constant 1 : i64
    %ord = arith.constant 0 : i64
    %d = hal.devices.get %z : !hal.device
    %e = hal.executable.create device(%d : !hal.device) affinity(%aff) target(@ptq::@image) : !hal.executable
    %c = hal.command_buffer.create device(%d : !hal.device) mode(None) categories("Dispatch") affinity(%aff) : !hal.command_buffer
    hal.command_buffer.dispatch<%c : !hal.command_buffer>
      target(%e : !hal.executable)[%ord] workgroups([%one, %one, %one])
      bindings([(%x : !hal.buffer)[%z, %nx], (%w : !hal.buffer)[%z, %nw], (%y : !hal.buffer)[%z, %ny]]) flags(None)
    hal.command_buffer.finalize<%c : !hal.command_buffer>
    util.return %c : !hal.command_buffer
  }
""".replace("HEX",image.hex())
    for name,n in TILES.items():
        ir+="""  util.func public @NAME(%c: !hal.command_buffer) {
    %z = arith.constant 0 : index
    %aff = arith.constant 1 : i64
    %d = hal.devices.get %z : !hal.device
    %none = util.null : !hal.fence
""".replace("NAME",name)
        ir+="""    hal.device.queue.execute<%d : !hal.device> affinity(%aff)
      wait(%none) signal(%none) commands(%c) flags("None")
"""*n
        ir+="    util.return\n  }\n"
    return ir+"}\n"

def build(image,out):
    plans={name:plan(n) for name,n in TILES.items()}
    for p in plans.values(): validate(p)
    (out/"gate.mlir").write_text(emit(image))
    subprocess.run(["iree-compile","--compile-from=hal","gate.mlir","-o","gate.vmfb"],cwd=out,check=True)
    dump=subprocess.check_output(["iree-dump-module","gate.vmfb"],cwd=out)
    (out/"gate.dump.txt").write_bytes(dump)
    vmfb=(out/"gate.vmfb").read_bytes()
    check(vmfb.count(image)==1,"missing/duplicated PTQ executable")
    digest=sha256(vmfb).hexdigest()
    (out/"graph.inc").write_text("static const unsigned char graph[] __attribute__((aligned(64))) = {"+
                                 ",".join(map(str,vmfb))+"};\n")
    (out/"plan.json").write_text(json.dumps(dict(entries=plans,vmfb_sha256=digest,
                 image_sha256=IMAGE,image_offset=vmfb.index(image),vmfb_bytes=len(vmfb)),indent=2)+"\n")
    print("VMFB",digest,len(vmfb))
if __name__=="__main__":
    build(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]))
