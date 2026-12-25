"""Lower an ordered, validated graph with a per-domain, explicitly owned fast workspace."""
import ctypes as c
from compiler.v04.placement9 import relocate
from .native import Handle, U32, U64, I32


def stage(native,commands,regions,*,control=False,shadow=False):
    if shadow and control:raise ValueError("distinct controls")
    pd, = {view.owner for view,_,_ in regions}
    extents={(v.owner,v.allocation):v.size for v,_,_ in regions}
    if len(extents)!=len(regions) or any(v.offset or len(blob)!=v.size for v,blob,_ in regions):
        raise ValueError('unique whole tensors required')
    query=native.lib.k2rt_v04_workspace_budget
    query.argtypes=(Handle,U32,c.POINTER(U64))
    query.restype=I32
    alloc=native.lib.k2rt_v04_workspace_alloc
    alloc.argtypes=(Handle,U32,U64,c.POINTER(U64))
    alloc.restype=I32
    capacity=U64()
    if query(native.session,pd,c.byref(capacity)):
        raise RuntimeError('unavailable workspace attributes')
    scheduled,translate,sizes,fast=relocate(commands,extents,{pd:0 if control else capacity.value})
    if len(sizes) + sum(owner == pd for owner, _ in native.buffers) > 32:
        raise ValueError("per-domain allocation table exhausted before staging")
    actual=0
    for (owner,slot),size in sizes.items():
        if (owner,slot) in native.buffers:
            raise ValueError('nonempty graph allocation slot')
        if not shadow and fast.get(owner)==(slot,size):
            handle=U64()
            if alloc(native.session,owner,size,c.byref(handle)) or not handle.value:
                raise RuntimeError('workspace rejected, explicit replan required')
            native.buffers[owner,slot]=handle.value
            native.extents[owner,slot]=size
            actual+=size
            remaining=U64()
            if query(native.session,pd,c.byref(remaining)) or remaining.value:
                raise RuntimeError('second workspace unexpectedly available')
        else:
            native.allocate(owner,slot,size)
    for view,blob,_ in regions:
        native.upload(translate(view),blob)
    return scheduled,translate,dict(budget=capacity.value,active=actual,control=control,shadow=shadow,
                                    allocations=len(sizes),ordinary=sum(sizes.values())-actual,
                                    offsets=[(translate(v).allocation,translate(v).offset) for v,_,_ in regions])
