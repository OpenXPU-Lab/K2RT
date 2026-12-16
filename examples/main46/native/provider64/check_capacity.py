"""Test full program and resident tables against the actual archived owner and CPU mock XRE."""
import ctypes as c
from hashlib import sha256
from pathlib import Path
import sys
from struct import pack

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from compiler.v04.commands import BUFFER,U32,Kernel,Launch,Signature,View,Wait
from runtime.native import Arg,GraphCommand,Image,Native,NativeError

def check(cond,msg):
    if not cond: raise RuntimeError(msg)

path,limit=sys.argv[1],int(sys.argv[2])
check((c.sizeof(Arg),c.sizeof(Image),c.sizeof(GraphCommand))==(32,56,600),"public ABI not changed")
n=Native(Path(path),replay=True,sdnn=True,mixed=True)
def spec(i,kernel=None):
    if kernel is None:
        kernel=Kernel(Signature("mock",(),()),f"cap64_{i:02d}",(BUFFER,BUFFER,U32),4,1 if i%2 else 16,frozenset(),None)
    engine="sdnn" if i%2 else "cl"
    payload=b"sd!!" if i%2 else b"add!"
    return kernel,engine,payload
def direct(pd, i):
    kernel,engine,payload=spec(i)
    handle=c.c_uint64(0)
    im=Image(kernel.symbol.encode(),sha256(payload).hexdigest().encode(),0,4,kernel.core_count,3,
             (c.c_uint8*17)(BUFFER,BUFFER,U32))
    code=n.functions["bind_sd" if engine=="sdnn" else "bind"](
        n.session,pd,c.byref(im),c.c_char_p(payload),len(payload),c.byref(handle))
    return code,handle.value
def bind(pd,i):
    kernel,engine,payload=spec(i)
    n.bind(pd,kernel,dict(pc=0,sha256=sha256(payload).hexdigest()),payload,engine=engine)
    return kernel
def capacity():
    n.open([dict(pd=pd,ordinal=pd,generation=91,pci=256,model=0) for pd in (0,1)])
    for pd in (0,1):
        for i in range(32): n.allocate(pd,i,512)
        snapshot=n.report()
        extra=c.c_uint64(0)
        code=n.functions["alloc"](n.session,pd,512,c.byref(extra))
        check(code==-8 and extra.value==0 and n.report()==snapshot,"independent data cap")
    mapped=[set(),set()]
    for i in range(limit):
        for pd in (0,1):
            k=bind(pd,i)
            hid=n.kernels[pd,k.symbol].handle
            check(hid not in mapped[0] and hid not in mapped[1] and hid>0,"physical handles distinct")
            mapped[pd].add(hid)
    reported=n.report()
    check((reported["allocations"],reported["bindings"],reported["code_h2d_bytes"],reported["code_d2h_bytes"])==
          (64+2*limit,2*limit,128*limit,128*limit),"each code binding accounts once")
    for pd in (0,1):
        reported=n.report()
        code,rejected=direct(pd,limit)
        check(code==-8 and not rejected and n.report()==reported,"first excluded program must reject without mutations")
        code,reused=direct(pd,limit-1)
        check(code==0 and reused in mapped[pd] and n.report()==reported,"existing full-table bind remains reusable")
        s=View(pd,31,256,4)
        d=View(pd,30,256,4)
        n.upload(s,pack("<I",17))
        for i in (0,31,limit-2,limit-1):
            k=spec(i)[0]
            before=n.report()
            chain=(Launch(pd,k,(s,d,i+2)),Wait(pd))
            n.prevalidate(chain)
            n.execute(chain)
            after=n.report()
            check(after["launches"]-before["launches"]==after["waits"]-before["waits"]==1,"tail graph")
            check(n.download(d)==pack("<I",17+i+2),"high-index function")
    check(n.close()==0 and not n.session,"session closes")
    # Process-resident code remains, but a new session program table is empty.
    n.open([dict(pd=pd,ordinal=pd,generation=91,pci=256,model=0) for pd in (0,1)])
    reopened=n.report()
    for i in range(limit-1,-1,-1):
        for pd in (0,1): bind(pd,i)
    final=n.report()
    check(final["bindings"]-reopened["bindings"]==2*limit,"resident entries mapped to new session")
    for k in ("allocations","code_h2d_bytes","code_d2h_bytes"):
        check(final[k]==reopened[k],"resident reuse does not allocate or move code")
    check(n.close()==0 and not n.session,"reopened session closes")

capacity()
print(f"CAPACITY_PASS programs={limit}x2 data=32x2 ABI=17 retained-reopen=pass high-index=pass")
