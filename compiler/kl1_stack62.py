# SPDX-License-Identifier: Apache-2.0
"""Describe one native Dense stack request over the existing Block compiler."""
from dataclasses import dataclass
from itertools import combinations
import os
import threading

from .kl1_block61 import (K, HostNorm, Plan as BlockPlan, Scratch, Session as BlockSession, _allocation,
                          bind_layer as bind_block, plan_layer as plan_block, scalar)
from .kl1_flash59_native import Binding, overlap, u64
from .portfolio import check, digest, pin, vector


VERSION = 'kl1-stack62-v1'
ALL, LAST, NONE = 0, 1, 2
ROW_BYTES = 4*K
# Four u32 fields, a u64 model epoch, and three {u64 owner,id,offset} regions.
REQUEST_BYTES = 96


@dataclass(frozen=True)
class FinalNorm:
    vector_sha256: str
    epsilon_bits: int

    def __post_init__(self):
        check(pin(self.vector_sha256) and scalar(self.epsilon_bits)>0,'final RMS identity or epsilon')


@dataclass(frozen=True)
class Session:
    block: BlockSession
    final_norm: FinalNorm

    def __post_init__(self):
        check(type(self.block) is BlockSession and type(self.final_norm) is FinalNorm,'native stack model manifest')
        check(self.private_bytes<=1<<30 and self.scratch_bytes<=1<<30,'Dense root plan limit')

    @property
    def signature(self):
        return digest((VERSION,self.block.signature,self.final_norm))

    @property
    def scratch(self) -> Scratch:
        return self.block.scratch

    @property
    def private_bytes(self):
        return self.block.private_bytes+ROW_BYTES

    @property
    def scratch_bytes(self):
        return self.scratch.root_bytes+2*self.scratch.hidden

    @property
    def bank_offsets(self):
        root = self.scratch
        return root.root_bytes,root.root_bytes+root.hidden

    def plan_fields(self):
        return dict(block=self.block.plan_fields(),private_bytes=self.private_bytes,
                    private_reserved=self.private_bytes+512,scratch_bytes=self.scratch_bytes,
                    scratch_reserved=self.scratch_bytes+512)

    def open_fields(self, layer_norms, final_gamma):
        """Return Block inputs and the final host gamma snapshot for Stack.open."""
        check(type(final_gamma) is HostNorm and final_gamma.vector_sha256==self.final_norm.vector_sha256,
              'final host RMS identity drift')
        fields = self.block.open_fields(layer_norms)
        return dict(config=fields['config'],layers=fields['layers'],count=fields['count'],
                    final_norm=dict(gamma=final_gamma.address,width=K,eps=scalar(self.final_norm.epsilon_bits)),
                    signature=digest((VERSION,self.signature,fields['signature'],final_gamma)))


@dataclass(frozen=True)
class Operands:
    activations: tuple
    oracles: tuple
    finite_values_proof: str

    def __post_init__(self):
        check(type(self.activations) is tuple and len(self.activations)==4 and
              type(self.oracles) is tuple and len(self.oracles)==7 and
              all(map(pin,self.activations+self.oracles)) and pin(self.finite_values_proof),
              'ordered Block operand evidence')


@dataclass(frozen=True)
class RunPlan:
    session: Session
    selection: int
    layers: tuple

    def __post_init__(self):
        check(type(self.session) is Session and type(self.selection) is int and self.selection in (ALL,LAST,NONE)
              and type(self.layers) is tuple and len(self.layers)==len(self.session.block.tail) and
              all(type(p) is BlockPlan for p in self.layers),'stack layer plan')
        for i,p in enumerate(self.layers):
            last = self.selection==LAST and i==len(self.layers)-1
            check(p.session is self.session.block and p.attention.layer==i and
                  p.attention.append.prefix==self.position and p.attention.append.rows==self.rows and
                  p.output_ids==((self.rows-1,) if last else None) and p.suffix_rows==(1 if last else self.rows),
                  'block layer, append or selection drift')

    @property
    def position(self):
        return self.layers[0].attention.append.prefix

    @property
    def rows(self):
        return self.layers[0].attention.append.rows

    @property
    def output_rows(self):
        return 0 if self.selection==NONE else self.layers[-1].suffix_rows

    @property
    def signature(self):
        return digest((VERSION,self.session.signature,self.selection,tuple(p.signature for p in self.layers)))

    def manifest(self):
        banks = self.session.bank_offsets
        routes = tuple(dict(layer=i,read_offset=None if i==0 else banks[(i-1)%2],
                            write_offset=banks[i%2],output_rows=p.suffix_rows,signature=p.signature)
                       for i,p in enumerate(self.layers))
        final = None if self.selection==NONE else dict(
            input_offset=banks[(len(self.layers)-1)%2],temp_offset=0,
            gamma_offset=self.session.block.private_bytes,rows=self.output_rows)
        return dict(version=VERSION,signature=self.signature,position=self.position,rows=self.rows,
                    selection=self.selection,input_bytes=self.rows*ROW_BYTES,
                    output_bytes=self.output_rows*ROW_BYTES,bank_offsets=banks,
                    bank_capacity=self.session.scratch.hidden,final_norm=final,layers=routes,
                    plan=self.session.plan_fields())


def plan_run(session, position, rows, selection, operands):
    """Lower all layers at the original append boundary; emit no executable steps."""
    check(type(session) is Session and vector((position,rows,selection)) and selection in (ALL,LAST,NONE)
          and 0<rows<=session.scratch.max_rows and type(operands) is tuple and
          len(operands)==len(session.block.tail) and all(type(op) is Operands for op in operands),
          'stack append, selection or model evidence')
    last = len(operands)-1
    layers = tuple(plan_block(session.block,i,position,rows,activations=op.activations,oracles=op.oracles,
                              finite_values_proof=op.finite_values_proof,
                              output_ids=(rows-1,) if selection==LAST and i==last else None)
                   for i,op in enumerate(operands))
    return RunPlan(session,selection,layers)


def _bind_regions(s, position, rows, selection, x, scratch, y, resolve):
    check(type(s) is Session and vector((position,rows,selection)) and selection in (ALL,LAST,NONE)
          and 0<rows<=s.scratch.max_rows and position+rows<=s.block.attention.kv.capacity and callable(resolve),
          'stack binding input')
    check((y is None)==(selection==NONE),'NONE has no output region')
    c = s.block.attention.context
    check(c.process==os.getpid() and c.thread==threading.get_native_id(),'Dense owner thread or process')
    spec = ((x,rows*ROW_BYTES,False),(scratch,s.scratch_bytes,True))
    if y is not None:
        spec += ((y,(1 if selection==LAST else rows)*ROW_BYTES,True),)
    roots, regions = {}, []
    for ref,n,write in spec:
        check(type(ref) is Binding and u64(ref.offset),'stack root offset')
        a = _allocation(ref.root,c,roots,resolve)
        p = a.base+ref.offset
        check(ref.offset+n<=a.bytes and p%32==0 and p>>32==(p+n-1)>>32 and
              (not write or a.writable is True),'out-of-bounds, unaligned or read-only stack region')
        regions.append((p,n))
    check(all(not overlap(*a,*b) for a,b in combinations(regions,2)),'overlapping stack regions')

    def region(ref):
        if ref is None:
            return dict(root=dict(owner=0,id=0),offset=0)
        return dict(root=dict(owner=ref.root.owner,id=ref.root.id),offset=ref.offset)

    fields = dict(bytes=REQUEST_BYTES,position=position,rows=rows,selection=selection,
                  model_epoch=s.block.attention.model_epoch,x=region(x),scratch=region(scratch),y=region(y))
    return fields,roots


def _region_signature(session, fields, roots):
    return digest((VERSION,session.signature,fields,tuple(roots.values())))


def bind_inputs(session, position, rows, selection, x, scratch, y, resolve):
    """Validate native fields and ranges before any tensor evidence exists."""
    fields,roots = _bind_regions(session,position,rows,selection,x,scratch,y,resolve)
    return dict(fields=fields,region_signature=_region_signature(session,fields,roots))


def bind_run(plan, x, scratch, y, resolve):
    """Produce the fields for one Stack.run call from current Dense root snapshots."""
    check(type(plan) is RunPlan,'planned stack binding required')
    s = plan.session
    fields,roots = _bind_regions(s,plan.position,plan.rows,plan.selection,x,scratch,y,resolve)
    banks = tuple(Binding(scratch.root,scratch.offset+offset) for offset in s.bank_offsets)
    lowered = tuple(bind_block(layer,x if i==0 else banks[(i-1)%2],banks[i%2],scratch,roots.get)['signature']
                    for i,layer in enumerate(plan.layers))
    return dict(fields=fields,layer_signatures=lowered,
                region_signature=_region_signature(s,fields,roots),
                signature=digest((VERSION,plan.signature,tuple(roots.values()),fields,lowered)))
