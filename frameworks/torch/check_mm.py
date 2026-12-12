"""Run a complete integer classifier with two native aten::_int_mm dispatches."""
import argparse
from pathlib import Path
import torch
from check import register

p=argparse.ArgumentParser(description=__doc__)
for n in ("plugin","fixture","output"): p.add_argument(n,type=Path)
args=p.parse_args()
register(args.plugin)

def load(name,shape):
    return torch.frombuffer(bytearray((args.fixture/name).read_bytes()),dtype=torch.int8).reshape(shape)

def execute():
    device="kunlun:0"
    x=load("x.bin",(1,64)).to(device)
    weights=load("w1.bin",(64,64)).T.contiguous().to(device)
    head=load("w2.bin",(32,64)).T.contiguous().to(device)
    projected=torch._int_mm(x,weights)
    assert projected.device.type=="kunlun" and projected.dtype==torch.int32
    # Explicit host requantization until a resident elementwise operator is ready.
    a=projected.cpu()
    hidden=(a.sign()*((a.abs()+8)//16)).clamp(-128,127).to(torch.int8)
    raw_hidden=bytes(hidden.contiguous().view(torch.uint8).flatten().tolist())
    assert raw_hidden==(args.fixture/"tmp.expected").read_bytes()
    with args.output.with_name("tmp.bin").open("xb") as out: out.write(raw_hidden)
    scores=torch._int_mm(hidden.to(device),head)
    assert scores.device.type=="kunlun"
    blob=bytes(scores.cpu().contiguous().view(torch.uint8).flatten().tolist())
    assert blob==(args.fixture/"y.expected").read_bytes()
    with args.output.open("xb") as out: out.write(blob)

execute()
torch.ops.k2rt_storage.close()
print("two native aten::_int_mm calls; three KL1 graph tiles; exact hidden and all 32 scores")
