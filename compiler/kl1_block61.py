# SPDX-License-Identifier: Apache-2.0
"""Immutable full-layer lowering over the existing Dense and GQA60 contracts."""
from dataclasses import asdict, dataclass
from itertools import combinations
import math
import os
import struct
import threading

from .kl1_dense import Projection
from .kl1_flash59_native import Allocation, Binding, Root, overlap, u64
from .kl1_gqa60 import (LayerPlan as AttentionPlan, Session as AttentionSession,
                       bind_layer as bind_attention, plan_layer as plan_attention)
from .portfolio import check, digest, pin, vector


VERSION = 'kl1-block61-v1'
K, KV = 2048, 256
FFN_WIDTHS = (5632, 6144)
EXTRA = ('o', 'gate', 'up', 'down')


def scalar(bits):
    check(type(bits) is int and 0 <= bits < 1 << 32, 'F32 scalar bits')
    value, = struct.unpack('<f', struct.pack('<I', bits))
    check(math.isfinite(value), 'finite F32 scalar')
    return value


@dataclass(frozen=True)
class Matrix:
    role: str
    k: int
    n: int
    weight_sha256: str
    generation: int
    owned: int = 0
    token: int = 0

    def __post_init__(self):
        check(self.role in EXTRA and vector((self.k,self.n),1) and pin(self.weight_sha256) and
              u64(self.generation,1) and u64(self.owned) and u64(self.token) and
              bool(self.owned) != bool(self.token), 'Dense weight identity or reference')

    def native_fields(self):
        return dict(token=dict(id=self.token), owned=self.owned, generation=self.generation)


@dataclass(frozen=True)
class Norm:
    role: str
    vector_sha256: str
    epsilon_bits: int

    def __post_init__(self):
        check(self.role in ('attn','ffn') and pin(self.vector_sha256) and scalar(self.epsilon_bits)>0,
              'RMS identity or epsilon')


@dataclass(frozen=True)
class HostNorm:
    """Caller-owned host F32 vector, held until the native open returns."""
    vector_sha256: str
    address: int
    bytes: int

    def __post_init__(self):
        check(pin(self.vector_sha256) and u64(self.address,1) and self.address%4==0 and
              u64(self.bytes,1) and self.bytes==4*K and u64(self.address+self.bytes,1), 'host RMS span')


@dataclass(frozen=True)
class Tail:
    matrices: tuple
    norms: tuple
    attn_scale_bits: int | None
    ffn_scale_bits: int | None
    dense_geometry_proof: str

    def __post_init__(self):
        check(type(self.matrices) is tuple and len(self.matrices)==4 and all(type(w) is Matrix for w in self.matrices)
              and tuple(w.role for w in self.matrices)==EXTRA, 'O / Gate / Up / Down binding order')
        check(type(self.norms) is tuple and len(self.norms)==2 and all(type(n) is Norm for n in self.norms)
              and tuple(n.role for n in self.norms)==('attn','ffn'), 'RMS weight order')
        f = self.ffn_width
        check(f in FFN_WIDTHS and pin(self.dense_geometry_proof) and
              tuple((w.k,w.n) for w in self.matrices)==((K,K),(K,f),(K,f),(f,K)), 'Dense FFN shape contract')
        for bits in (self.attn_scale_bits,self.ffn_scale_bits):
            if bits is not None:
                check(scalar(bits)!=0,'zero is reserved for the absence of a scale node')

    @property
    def ffn_width(self):
        return self.matrices[1].n


@dataclass(frozen=True)
class Scratch:
    max_rows: int
    max_ffn: int

    def __post_init__(self):
        check(vector((self.max_rows,self.max_ffn),1) and self.max_rows<=129 and self.max_ffn in FFN_WIDTHS,
              'block scratch bounds')

    @property
    def hidden(self):
        return 4*K*self.max_rows

    @property
    def kv(self):
        return 4*KV*self.max_rows

    @property
    def wide(self):
        return 4*self.max_ffn*self.max_rows

    @property
    def root_bytes(self):
        return max(3*self.hidden+2*self.kv,self.hidden+3*self.wide)

    @property
    def reserved_bytes(self):
        return self.root_bytes+512  # root_bytes is already a multiple of 256.

    def offsets(self):
        h,j,w = self.hidden,self.kv,self.wide
        a,b,c = h,h+w,h+2*w
        return dict(attn_tmp=0,normed=h,q=0,k_new=2*h,v_new=2*h+j,attn=2*h+2*j,
                    o=a,attn_scaled=2*h,skip=0,ffn_tmp=a,ffn_normed=c,
                    gate=a,up=b,glu=c,down=a,ffn_scaled=b)


@dataclass(frozen=True)
class Session:
    attention: AttentionSession
    tail: tuple
    graph_proof: str

    def __post_init__(self):
        check(type(self.attention) is AttentionSession and type(self.tail) is tuple and
              len(self.tail)==len(self.attention.layers) and all(type(layer) is Tail for layer in self.tail) and
              pin(self.graph_proof), 'complete block graph manifest')
        check(self.private_bytes<=1<<30,'private KV and norm root limit')
        for a,b in zip(self.attention.layers,self.tail,strict=True):
            weights = a.weight+b.matrices
            check(len({w.generation for w in weights})==len({(w.owned,w.token) for w in weights})==7,
                  'aliased layer weights or generations')

    @property
    def scratch(self):
        return Scratch(self.attention.kv.max_append,max(t.ffn_width for t in self.tail))

    @property
    def signature(self):
        return digest((VERSION,self))

    @property
    def private_bytes(self):
        return self.attention.kv.root_bytes+2*4*K*len(self.tail)

    def plan_fields(self):
        """Exact geometry returned by Block.plan, independent of live pointers."""
        s = self.scratch
        return dict(kv=self.attention.kv.c_plan_fields(), norm_bytes=2*4*K*len(self.tail),
                    private_bytes=self.private_bytes,private_reserved=self.private_bytes+512,
                    h=s.hidden,j=s.kv,w=s.wide,scratch_bytes=s.root_bytes,scratch_reserved=s.reserved_bytes)

    def open_fields(self, host_norms):
        """Bind host RMS spans for open; ownership remains with the caller."""
        check(type(host_norms) is tuple and len(host_norms)==len(self.tail),'complete host norm manifest')
        gqa = self.attention.open_fields()
        layers = []
        for a,b,v in zip(gqa['layers'],self.tail,host_norms,strict=True):
            check(type(v) is tuple and len(v)==2 and
                  all(type(h) is HostNorm and h.vector_sha256==n.vector_sha256 for h,n in zip(v,b.norms,strict=True)),
                  'host RMS identity drift')
            o,g,u,d = (w.native_fields() for w in b.matrices)
            attn_eps,ffn_eps = (scalar(n.epsilon_bits) for n in b.norms)
            scale_a,scale_f = (0.0 if x is None else scalar(x) for x in (b.attn_scale_bits,b.ffn_scale_bits))
            layers.append(dict(attention=a,o=o,gate=g,up=u,down=d,attn_norm=v[0].address,ffn_norm=v[1].address,
                               norm_width=K,ffn_width=b.ffn_width,attn_eps=attn_eps,ffn_eps=ffn_eps,
                               attn_residual=scale_a,ffn_residual=scale_f))
        return dict(config=gqa['config'],layers=tuple(layers),count=gqa['count'],
                    signature=digest((VERSION,self.signature,host_norms)))


@dataclass(frozen=True)
class Span:
    offset: int
    rows: int
    width: int
    first: int
    last: int

    @property
    def bytes(self):
        return 4*self.width*self.rows


@dataclass(frozen=True)
class Stage:
    name: str
    reads: tuple
    writes: tuple


def stages(attn_scale, ffn_scale):
    ops = [Stage('attn_rms',('x',),('attn_tmp',)),
           Stage('attn_norm_mul',('attn_tmp','attn_norm_weight'),('normed',)),
           Stage('gqa60',('normed',),('q','k_new','v_new','attn')),
           Stage('o',('attn',),('o',))]
    if attn_scale:
        ops.append(Stage('attn_scale',('o',),('attn_scaled',)))
    ops.extend((Stage('attn_add',('attn_scaled' if attn_scale else 'o','x'),('skip',)),
                Stage('ffn_rms',('skip',),('ffn_tmp',)),
                Stage('ffn_norm_mul',('ffn_tmp','ffn_norm_weight'),('ffn_normed',)),
                Stage('gate',('ffn_normed',),('gate',)),Stage('up',('ffn_normed',),('up',)),
                Stage('swiglu',('gate','up'),('glu',)),Stage('down',('glu',),('down',))))
    if ffn_scale:
        ops.append(Stage('ffn_scale',('down',),('ffn_scaled',)))
    ops.append(Stage('ffn_add',('ffn_scaled' if ffn_scale else 'down','skip'),('y',)))
    return tuple(ops)


def scratch_spans(scratch, ops, rows, suffix_rows, ffn):
    offsets = scratch.offsets()
    definitions = {name:i for i,op in enumerate(ops) for name in op.writes if name in offsets}
    last_use = definitions.copy()
    for i,op in enumerate(ops):
        for name in op.reads:
            if name in last_use:
                last_use[name]=i
    prefix = {'attn_tmp','normed','q','k_new','v_new','attn','o'}
    widths = dict(k_new=KV,v_new=KV,gate=ffn,up=ffn,glu=ffn)
    spans = tuple((name,Span(offsets[name],rows if name in prefix else suffix_rows,
                             widths.get(name,K),first,last_use[name])) for name,first in definitions.items())
    for _,s in spans:
        check(s.offset%256==0 and s.offset+s.bytes<=scratch.root_bytes and s.first<=s.last,
              'scratch bounds or stage use before definition')
    for (_,a),(_,b) in combinations(spans,2):
        concurrent = a.first<=b.last and b.first<=a.last
        check(not concurrent or not overlap(a.offset,a.bytes,b.offset,b.bytes),'simultaneously live scratch alias')
    return spans


@dataclass(frozen=True)
class Plan:
    session: Session
    attention: AttentionPlan
    dense: tuple
    output_ids: tuple | None
    suffix_rows: int
    tail_offset: int
    stages: tuple
    spans: tuple

    @property
    def signature(self):
        return digest((VERSION,self.session.signature,self.attention.signature,self.dense,self.output_ids,
                       self.suffix_rows,self.tail_offset,self.stages,self.spans))

    def manifest(self):
        a = self.attention
        scratch = self.session.scratch
        first_norm = self.session.attention.kv.root_bytes+2*4*K*a.layer
        return dict(version=VERSION,signature=self.signature,session_signature=self.session.signature,
                    gqa_signature=a.signature,step=a.append.step_fields(a.layer),
                    suffix_rows=self.suffix_rows,tail_x_o_offset=self.tail_offset,
                    input_bytes=4*K*a.append.rows,output_bytes=4*K*self.suffix_rows,
                    norm_offsets=(first_norm,first_norm+4*K),
                    root_bytes=scratch.root_bytes,reserved_bytes=scratch.reserved_bytes,
                    scratch={name:dict(**asdict(span),bytes=span.bytes) for name,span in self.spans},
                    stages=tuple(asdict(stage) for stage in self.stages),
                    projection=tuple(asdict(p.operation()) for p in a.projections+self.dense))


def plan_layer(session, layer, prefix, rows, *, activations, oracles, finite_values_proof, output_ids=None):
    """Lower one call. Activations identify n0, attention, n1, and SwiGLU inputs."""
    check(type(session) is Session and vector((layer,prefix,rows)) and layer<len(session.tail) and
          0<rows<=session.scratch.max_rows and type(activations) is tuple and len(activations)==4 and
          type(oracles) is tuple and len(oracles)==7 and all(map(pin,activations+oracles)), 'block operands')
    check(output_ids is None or (vector(output_ids) and output_ids==(rows-1,) and layer==len(session.tail)-1),
          'only the final layer may gather the final row')
    a = plan_attention(session.attention,layer,prefix,rows,activation=activations[0],oracles=oracles[:3],
                       finite_values_proof=finite_values_proof)
    t = session.tail[layer]
    suffix = rows if output_ids is None else 1
    call_rows = (rows,suffix,suffix,suffix)
    dense = tuple(Projection(w.k,w.n,m,w.weight_sha256,x,oracle,'v7-k32' if m==1 else 'v7-dual-a8')
                  for w,m,x,oracle in zip(t.matrices,call_rows,
                                         (activations[1],activations[2],activations[2],activations[3]),
                                         oracles[3:],strict=True))
    order = stages(t.attn_scale_bits is not None,t.ffn_scale_bits is not None)
    spans = scratch_spans(session.scratch,order,rows,suffix,t.ffn_width)
    return Plan(session,a,dense,output_ids,suffix,4*K*(rows-suffix),order,spans)


def _token(root):
    return dict(owner=root.owner,id=root.id)


def _allocation(token, context, cache, resolve):
    check(type(token) is Root and token.storage=='managed' and token.owner==context.dense_owner and
          all(u64(x,1) for x in (token.owner,token.id,token.generation)), 'managed root token or owner')
    if token not in cache:
        a = resolve(token)
        check(type(a) is Allocation and a.live is True and a.token==token and type(a.pd) is int and a.pd==0 and
              u64(a.context_generation,1) and a.context_generation==context.generation and
              all(u64(x,1) for x in (a.base,a.bytes,a.reserved_base,a.reserved_bytes)) and
              u64(a.reserved_base+a.reserved_bytes,1) and a.base%256==0 and a.base==a.reserved_base+256 and
              a.reserved_bytes==((a.bytes+255)//256)*256+512, 'stale root, generation or guards')
        check(all(not overlap(a.reserved_base,a.reserved_bytes,b.reserved_base,b.reserved_bytes)
                  for b in cache.values()), 'distinct tokens alias one reservation')
        cache[token]=a
    return cache[token]


def bind_layer(plan, x, y, scratch, resolve):
    """Use current Dense owner snapshots and produce k2rt_block_request_v1 fields."""
    check(type(plan) is Plan and callable(resolve),'block binding input')
    session = plan.session
    c = session.attention.context
    check(c.process==os.getpid() and c.thread==threading.get_native_id(),'Dense owner thread or process')
    spec = ((x,4*K*plan.attention.append.rows,False),(y,4*K*plan.suffix_rows,True),
            (scratch,session.scratch.root_bytes,True))
    roots, spans = {}, []
    for ref, n, write in spec:
        check(type(ref) is Binding and u64(ref.offset),'root offset')
        a = _allocation(ref.root,c,roots,resolve)
        p = a.base+ref.offset
        check(ref.offset+n<=a.bytes and p%32==0 and p>>32==(p+n-1)>>32 and
              (not write or a.writable is True),'out-of-bounds, unaligned or read-only span')
        spans.append((p,n))
    xi,yi,sr = spans
    check(all(not overlap(*a,*b) for a,b in combinations((xi,yi,sr),2)), 'overlapping block regions')
    regions = dict(plan.spans)
    names = ('normed','q','k_new','v_new','attn')
    gqa = bind_attention(plan.attention,tuple(Binding(scratch.root,scratch.offset+regions[name].offset)
                                             for name in names),roots.get)
    step = plan.attention.append.step_fields(plan.attention.layer)
    def region(ref):
        return dict(root=_token(ref.root),offset=ref.offset)
    inputs = dict(**step,selection=0 if plan.output_ids is None else 1,reserved=0,
                  x=region(x),scratch=region(scratch),y=region(y))
    return dict(fields=inputs,gqa=gqa,signature=digest((VERSION,plan.signature,x,y,scratch,tuple(roots.values()))))
