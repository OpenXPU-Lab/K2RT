# SPDX-License-Identifier: Apache-2.0
"""Fields and reports for the optional MAIN66 Stack program ABI."""
from dataclasses import dataclass
import os
import struct
import threading

from .kl1_flash59_native import u64
from .kl1_model63 import Cursor, _check_cursor
from .kl1_stack62 import ALL, LAST, NONE, REQUEST_BYTES, Session, RunPlan
from .portfolio import check


QKV_M1, QKV_PP, GU_M1, GU_PP = 1, 2, 4, 8
LANES = ('qkv_m1','qkv_pp','gu_m1','gu_pp')
ARITY = (3, 3, 2, 2)
LANE_FIELDS = ('attempts','declined','rejected','started','prepared','submitted','committed','failed')
PROGRESS_FIELDS = ('started','layers','projections','residuals','norms','swiglu','final_norm','output_rows',
                   'committed','reserved')
VERSION = 'kl1-stack-group66-v1'
PROGRAM_PREFIX = struct.Struct('<4I3Q')
REQUEST = struct.Struct('<4I10Q')
SELECTED = struct.Struct('<4I')
REPORT = struct.Struct('<10I32QIi')
CURSOR = struct.Struct('<3Q4I')
PROGRAM_BYTES = PROGRAM_PREFIX.size + REQUEST.size + SELECTED.size
REPORT_BYTES = REPORT.size
TABLE_BYTES = 48


def _uint(value, bits=32):
    return type(value) is int and 0<=value<1<<bits


def _fields(mapping, keys):
    check(type(mapping) is dict and set(mapping)==set(keys),'wrong native ABI field set')
    return tuple(mapping[k] for k in keys)


@dataclass(frozen=True)
class Region:
    owner: int
    id: int
    offset: int

    @classmethod
    def from_fields(cls, data):
        root,offset = _fields(data,('root','offset'))
        owner,ident = _fields(root,('owner','id'))
        check(all(u64(x) for x in (owner,ident,offset)),'invalid root fields')
        return cls(owner,ident,offset)

    def fields(self):
        return dict(root=dict(owner=self.owner,id=self.id),offset=self.offset)

    def words(self):
        return self.owner,self.id,self.offset


@dataclass(frozen=True)
class Request:
    position: int
    rows: int
    selection: int
    epoch: int
    x: Region
    scratch: Region
    y: Region

    @classmethod
    def from_fields(cls, data):
        size,pos,rows,selection,epoch,x,scratch,y = _fields(
            data,('bytes','position','rows','selection','model_epoch','x','scratch','y'))
        check(all(_uint(v) for v in (size,pos,rows,selection)) and size==REQUEST_BYTES==REQUEST.size and
              1<=rows<=129 and selection in (ALL,LAST,NONE) and u64(epoch,1),'invalid Stack request')
        return cls(pos,rows,selection,epoch,*(Region.from_fields(r) for r in (x,scratch,y)))

    @property
    def output_rows(self):
        return (self.rows,1,0)[self.selection]

    def fields(self):
        return dict(bytes=REQUEST_BYTES,position=self.position,rows=self.rows,selection=self.selection,
                    model_epoch=self.epoch,x=self.x.fields(),scratch=self.scratch.fields(),y=self.y.fields())

    def pack(self):
        return REQUEST.pack(REQUEST_BYTES,self.position,self.rows,self.selection,self.epoch,
                            *self.x.words(),*self.scratch.words(),*self.y.words())


@dataclass(frozen=True)
class Program:
    request: Request
    cursor: Cursor
    layers: int
    mask: int
    possible: tuple
    selected: tuple

    def fields(self):
        c = self.cursor
        return dict(bytes=PROGRAM_BYTES,mask=self.mask,layers=self.layers,reserved=0,generation=c.generation,
                    session=c.session,revision=c.revision,request=self.request.fields(),selected=self.selected)

    def pack(self):
        c = self.cursor
        head = PROGRAM_PREFIX.pack(PROGRAM_BYTES,self.mask,self.layers,0,c.generation,c.session,c.revision)
        return head+self.request.pack()+SELECTED.pack(*self.selected)


def make_program(session, request, cursor, *, mask=0, plan=None):
    """Use the already bound request; this step grants no group qualification."""
    check(type(session) is Session and _uint(mask) and mask<=15,'Stack session or explicit mask')
    r = Request.from_fields(request)
    attn = session.block.attention
    c = attn.context
    layers = len(session.block.tail)
    check(0<layers<1<<32 and c.process==os.getpid() and c.thread==threading.get_native_id() and
          r.epoch==attn.model_epoch and r.rows<=attn.kv.max_append and
          r.position+r.rows<=attn.kv.capacity,'Stack model, owner or append range drift')
    _check_cursor(cursor,c.generation,layers,r.position)
    roots = (r.x,r.scratch) if r.selection==NONE else (r.x,r.scratch,r.y)
    check(all(v.owner==c.dense_owner and v.id and v.offset%32==0 for v in roots) and
          (r.selection!=NONE or r.y.words()==(0,0,0)),'bound Stack region fields')
    short_last = int(r.selection==LAST and r.rows>1)
    possible = (layers,0,layers,0) if r.rows==1 else (0,layers,short_last,layers-short_last)
    if plan is not None:
        check(type(plan) is RunPlan and plan.session is session and
              (plan.position,plan.rows,plan.selection)==(r.position,r.rows,r.selection), 'run plan differs from request')
        m1_q = sum(v.attention.append.rows==1 for v in plan.layers)
        m1_gu = sum(v.suffix_rows==1 for v in plan.layers)
        check((m1_q,layers-m1_q,m1_gu,layers-m1_gu)==possible,'run plan differs from native lane widths')
    selected = tuple(n if mask&(1<<i) else 0 for i,n in enumerate(possible))
    check(all(n or not mask&(1<<i) for i,n in enumerate(possible)),'selected lane has no group in this request')
    return Program(r,cursor,layers,mask,possible,selected)


@dataclass(frozen=True)
class Outcome:
    disposition: str
    status: int
    committed_groups: tuple | None = None
    ordinary_projections: int | None = None
    declined_groups: tuple | None = None


def _report(data):
    p,raw,stage,error = _fields(data,('progress','lane','failed_stage','first_group_error'))
    progress = _fields(p,PROGRESS_FIELDS)
    check(type(raw) in (tuple,list) and len(raw)==4,'four native lanes required')
    lanes = tuple(_fields(v,LANE_FIELDS) for v in raw)
    check(all(_uint(x) for x in progress) and all(_uint(x,64) for lane in lanes for x in lane) and
          _uint(stage) and type(error) is int and -(1<<31)<=error<1<<31,'native report integer width')
    return progress,lanes,stage,error


def verify_report(program, status, report, after):
    """Validate a native return. A rejected or failed outcome cannot publish output."""
    return _verify_report(program,status,report,after,0)


def _verify_report(program, status, report, after, capture_mask):
    check(type(program) is Program and type(status) is int and -(1<<31)<=status<=0 and
          type(after) is Cursor,'native return or cursor type')
    p,lanes,stage,error = _report(report)
    started,layers,projections,residuals,norms,swiglu,final_norm,output_rows,committed,reserved = p
    before,n,r = program.cursor,program.layers,program.request
    check((after.generation,after.session)==(before.generation,before.session) and not after.reserved and
          not reserved,'native cursor identity or reserved fields')
    for i,(want,arity,lane) in enumerate(zip(program.selected,ARITY,lanes,strict=True)):
        a,d,rej,s,prep,submitted,done,failed = lane
        # Only a failed 1.2 first projection can return successfully
        # without producing a validated lease. 1.1 has no such state.
        extra=int(bool(capture_mask&(1<<i)) and status<0 and stage==2 and failed==1 and done==prep)
        check(a<=want and a==d+rej+s and done<=prep<=s and s==done+failed and
              arity*done<=submitted<=arity*prep+extra,'inconsistent group lane counters')
    if status==0:
        check(p==(1,n,7*n,2*n,2*n,n,int(r.output_rows>0),r.output_rows,1,0) and not (stage or error) and
              (after.committed,after.revision,after.pending,after.next_layer)==(r.position+r.rows,before.revision+n+2,0,0),
              'successful Stack report or cursor drift')
        check(all(lane[0]==want and not lane[2] and not lane[7] and lane[5]==arity*lane[6]
                  for want,arity,lane in zip(program.selected,ARITY,lanes,strict=True)),
              'successful group report drift')
        return Outcome('committed',status,tuple(v[6] for v in lanes),projections-sum(v[5] for v in lanes),
                       tuple(v[1] for v in lanes))
    if not started:
        check(after==before and not any(p) and not any(x for lane in lanes for x in lane) and not (stage or error),
              'preflight rejection changed native state')
        return Outcome('preflight-rejected',status)
    check(started==1 and not committed and not output_rows and layers<=after.next_layer<=min(layers+1,n) and
          (after.committed,after.pending,after.revision)==(r.position,r.rows,before.revision+1+after.next_layer) and
          7*layers<=projections<=min(7*layers+7,7*n) and
          all(2*layers<=v<=min(2*layers+2,2*n) for v in (norms,residuals)) and
          layers<=swiglu<=min(layers+1,n) and (final_norm==0 or final_norm==1 and layers==n and r.output_rows),
          'failed Stack report or cursor drift')
    failed = tuple(i for i,v in enumerate(lanes) if v[7])
    rejects = sum(v[2] for v in lanes)
    check(sum(v[7] for v in lanes)+rejects<=1,'more than one terminal group event')
    if failed:
        i, = failed
        check(error==status and stage in ((1,2,3,4,5) if i<2 else (1,2,3,5)), 'failed group stage or status drift')
    else:
        check(not (stage or error),'unbound group failure fields')
    # Some native failure paths return before taking a lane snapshot. The
    # observed partial counts must never be interpreted as successful hits.
    return Outcome('started-failed',status)


def pack_report(report):
    p,lanes,stage,error = _report(report)
    return REPORT.pack(*p,*(x for lane in lanes for x in lane),stage,error)


def pack_cursor(cursor):
    check(type(cursor) is Cursor and all(_uint(v) for v in
          (cursor.committed,cursor.pending,cursor.next_layer,cursor.reserved)),'native cursor width')
    return CURSOR.pack(cursor.generation,cursor.session,cursor.revision,cursor.committed,
                       cursor.pending,cursor.next_layer,cursor.reserved)
