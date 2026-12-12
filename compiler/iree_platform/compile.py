"""Specialize the verified torch.export plan to an IREE HAL executable table."""
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct
import subprocess
import sys

PLAN="78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9"
OPS={"linear":9,"silu":11,"mul":3}


def require(value):
    if not value:
        raise ValueError("unexpected plan or HAL module")


def generate(plan):
    ir,alloc=plan["ir"],plan["allocation"]
    shape=alloc["shapes"]
    slots=alloc["slots"]
    lengths=[4*prod(s) for s in shape]
    require(len(shape)==8 and len(ir["nodes"])==5 and ir["result"]==8)
    desc=bytearray(struct.pack("<4sHH",b"KT01",len(shape),len(ir["nodes"])))
    for m,k in shape:
        desc.extend(struct.pack("<II",m,k))
    refs=[]
    active=list(range(4))+[None]*4
    for n in ir["nodes"]:
        op=OPS[n["op"]]
        operands=[n["x"]]+([] if n["w"] is None else [n["w"]])
        require(all(active[slots[i]]==i for i in operands))
        x=slots[n["x"]]
        w=slots[n["w"]] if n["w"] is not None else 255
        y=slots[n["y"]]
        require(y>=4 and y not in (x,w) and (op==11)==(w==255))
        m,k=shape[x]
        require(shape[y]==([m,shape[w][0]] if op==9 else [m,k]))
        require(op!=9 or shape[w][1]==k)
        require(op!=3 or shape[w]==shape[x])
        refs.append([slots[i] for i in operands]+[y])
        active[y]=n["y"]
        desc.extend(bytes((op,x,w,y)))
    require(active[7]==ir["result"])
    args=", ".join(f"%b{i}: !hal.buffer" for i in range(8))
    text=f"""module @ffn {{
  hal.executable @project {{
    hal.executable.binary @image attributes {{
      data = dense<"0x{desc.hex()}"> : vector<{len(desc)}xi8>, format = "k2rt-kl1-xdnn-graph-v1"
    }}
  }}
  util.func public @record({args}) -> !hal.command_buffer {{
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %aff = arith.constant 1 : i64
    %dev = hal.devices.get %z : !hal.device
    %exe = hal.executable.create device(%dev : !hal.device) affinity(%aff) target(@project::@image) : !hal.executable
    %c = hal.command_buffer.create device(%dev : !hal.device) mode(None) categories("Dispatch") affinity(%aff) : !hal.command_buffer
"""
    for i,size in enumerate(lengths):
        text+=f"    %len{i} = arith.constant {size} : index\n"
    for j,buffers in enumerate(refs):
        if j:
            text+='    hal.command_buffer.execution_barrier<%c : !hal.command_buffer> source("Dispatch") target("Dispatch") flags("None")\n'
        bindings=", ".join(f"(%b{i} : !hal.buffer)[%z, %len{i}]" for i in buffers)
        text+=f"""    %ord{j} = arith.constant {j} : i64
    hal.command_buffer.dispatch<%c : !hal.command_buffer>
      target(%exe : !hal.executable)[%ord{j}] workgroups([%one, %one, %one])
      bindings([{bindings}]) flags(None)
"""
    text+="""    hal.command_buffer.finalize<%c : !hal.command_buffer>
    util.return %c : !hal.command_buffer
  }
  util.func public @submit(%c: !hal.command_buffer) {
    %z = arith.constant 0 : index
    %aff = arith.constant 1 : i64
    %dev = hal.devices.get %z : !hal.device
    %none = util.null : !hal.fence
    hal.device.queue.execute<%dev : !hal.device> affinity(%aff)
      wait(%none) signal(%none) commands(%c) flags("None")
    util.return
  }
}
"""
    return text,bytes(desc),lengths


def build(source,out):
    data=source.read_bytes()
    require(sha256(data).hexdigest()==PLAN)
    text,desc,lengths=generate(json.loads(data))
    (out/"ffn.mlir").write_text(text)
    subprocess.run(["iree-compile","--compile-from=hal","ffn.mlir","-o","ffn.vmfb"],cwd=out,check=True)
    (out/"ffn.dump").write_bytes(subprocess.check_output(["iree-dump-module","ffn.vmfb"],cwd=out))
    vm=(out/"ffn.vmfb").read_bytes()
    require(vm.count(desc)==1)
    (out/"table.bin").write_bytes(desc)
    table=lambda arr:",".join(map(str,arr))
    (out/"graph.inc").write_text(f"""
static const uint8_t graph[] __attribute__((aligned(64))) = {{{table(vm)}}};
static const uint8_t table[] = {{{table(desc)}}};
static const uint64_t lengths[8] = {{{table(lengths)}}};
""")
    meta=dict(plan=PLAN,vmfb=sha256(vm).hexdigest(),table=sha256(desc).hexdigest(),
              table_offset=vm.index(desc),table_bytes=len(desc),vmfb_bytes=len(vm))
    (out/"build.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
