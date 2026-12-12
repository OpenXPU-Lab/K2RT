"""Deterministic failure gates for the generic allocator and the Stream adapter."""
import sys
from pathlib import Path
from planner import Range,allocate,verify,inspect,emit

def reject(fn,*args):
    try: fn(*args)
    except ValueError: return
    raise AssertionError(f"{fn.__name__} accepted a malformed input")

a=[Range("x",0,2,96,32),Range("y",1,1,63,64),Range("z",2,4,32,32),Range("w",3,3,64,64)]
offsets,size=allocate(a)
verify(a,offsets,size)
assert offsets=={"x":0,"y":128,"z":96,"w":0} and size==192
reject(verify,a,dict(offsets,z=64),size)
reject(verify,a,dict(offsets,w=1),size)
reject(verify,a,offsets,190)
reject(verify,a,dict(offsets,y=-64),size)
reject(verify,a,dict(offsets,extra=0),size)
reject(allocate,[Range("a",2,1,3,1)])
reject(allocate,[Range("a",1,1,1,3)])
reject(allocate,[Range("a",0,1,1,1),Range("a",1,2,2,1)])
reject(allocate,[Range("a",0,1,2**64,1)])
for path in map(Path,sys.argv[1:]):
    text=path.read_text()
    p=inspect(text)
    d=p["depth"]
    assert p["arena_bytes"]==128
    for reuse in (True,False):
        out,plan=emit(text,reuse)
        assert plan["bytes"]==(128 if reuse else d*64)
        assert "util.assume.int" not in out and "stream.cmd.execute" in out
        assert out.count("stream.cmd.dispatch")==d+1
        assert "!stream.resource<transient>{%arena}" in out
    for old,new in [
            ("arith.extsi","arith.extui"), ("arith.shrui","arith.shrsi"),
            ("(%c0_i32, %c64_i32 :","(%c0_i32, %c0_i32 :"),
            ("(%c64_i32, %c0_i32 :","(%c0_i32, %c0_i32 :"),
            ("%c64_i32 = arith.constant 64","%c64_i32 = arith.constant 128"),
            ("!stream.resource<transient>{%c128}","!stream.resource<transient>{%c64}"),
            ("stream.timepoint.join max(%result_timepoint, %result_timepoint_1)","stream.timepoint.join max(%result_timepoint)"),
            ("stream.resource.dealloca","stream.resource.alloca"),
            ("stream.binding.subspan %arg3[%2#1]","stream.binding.subspan %arg3[%2#0]"),
            ("ro %arg","wo %arg"),("stream.cmd.dispatch","stream.cmd.fill"),
            ("for %c4096]","for %c2048]"),("util.return %","util.return %arg0 // %")]:
        altered=text.replace(old,new,1)
        assert altered!=text,old
        reject(inspect,altered)
    print("PASS",d,"layers, 13 Stream mutations rejected, packed and linear layouts")
print("PASS variable-size first-fit and 9 lifetime, range, alignment and overflow rejections")
