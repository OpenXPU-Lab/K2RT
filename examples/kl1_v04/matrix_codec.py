"""Load a resident multi-plane matrix directly from its immutable Q8_0 source."""
import ctypes as c
from dataclasses import replace

class MatrixCodec:
    def __init__(self, native, terms, chunks=(), compact=()):
        from compiler.v04.commands import View
        from compiler.v04.chunk_stack import ChunkLayout
        self.compact=frozenset(compact)
        self.dual=MatrixCodec(native,4,chunks) if self.compact else None
        self.layouts={View(**v):ChunkLayout(n,count,View(**data)) for v,n,count,data in chunks}
        self.planes=3 if terms==6 else (1 if terms==1 else 2)
        self.pack=native.lib.kl1m_pack3 if self.planes==3 else native.lib.kl1m_pack
        self.pack.argtypes=(c.c_void_p,c.c_size_t,c.c_uint32,c.c_uint32,c.c_uint32,c.c_void_p,c.c_size_t)
        self.pack.restype=c.c_int

    def for_view(self,view):
        return self.dual if view in self.compact else self

    def upload(self,native,source,start,plan,limit):
        if plan.destination in self.compact:
            return self.dual.upload(native,source,start,plan,limit)
        n,k=plan.shape.outputs,plan.shape.inputs
        view=plan.destination
        if view.size!=(n*k+64)*self.planes:
            raise ValueError("weight layout size")
        source.seek(start)
        raw=source.read(plan.shape.bytes)
        packed=c.create_string_buffer(view.size)
        code=self.pack(raw,len(raw),n,k,self.planes,packed,view.size)
        if code:
            raise ValueError(f"matrix encoding returned {code}")
        if view in self.layouts:
            from compiler.v04.chunk_stack import upload_chunks
            return upload_chunks(native,view,packed,limit,self.layouts[view],self.planes)
        for offset in range(0,view.size,limit):
            size=min(view.size-offset,limit)
            sub=replace(view,offset=view.offset+offset,size=size)
            native.call("upload",native.session,*native.location(sub),c.byref(packed,offset),size)

def workspaces(calls):
    from compiler.v04.matrix import FC,Launch
    from compiler.v04.fold import PRODUCT
    from compiler.v04.stacked import PRODUCT as STACKED
    from compiler.v04.wide import PRODUCT as WIDE
    # Output max slots are write-only, initialized once before first use.
    return {replace(cmd.arguments[3],size=cmd.arguments[-1]*64) for call in calls
            for cmd in call if isinstance(cmd,Launch) and cmd.kernel in (FC,PRODUCT,STACKED,WIDE)}

def check_status(native,views,terms):
    import numpy as np
    for v in views:
        records=np.frombuffer(native.download(v),dtype="<u4").reshape(-1,64 if terms==6 else 48)
        # The scalar and vector triple encoders disagree with the CPU reference
        # for tiny magnitudes. Do not publish logits in this unqualified range.
        # Zero rows carry 1.0 in all scale slots, never the minimum high scale.
        if terms==6 and (records[:,0] < (27 << 23)).any():
            raise ArithmeticError("triple residual precision outside admitted range (< 2^-100)")
        scales=records[:,:-16].reshape(-1,16)
        if ((records[:,-16:]!=0).any() or not (scales==scales[:,:1]).all()
                or not ((scales[:,0]>0) & (scales[:,0]<0x7f800000)).all()):
            raise ArithmeticError("invalid activation or missing encoder metadata")
    return sum(v.size for v in views)
