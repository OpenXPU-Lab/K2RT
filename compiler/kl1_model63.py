# SPDX-License-Identifier: Apache-2.0
"""Bind independently recorded MAIN63 CPU evidence to the existing Stack compiler."""
from ctypes import addressof, c_float
from dataclasses import dataclass, field
from hashlib import sha256
import math
import os
import struct
import sys
import threading

from .kl1_block61 import FFN_WIDTHS, HostNorm, K, KV, Matrix, Norm, Session as Block, Tail
from .kl1_flash59_native import Context, u64
from .kl1_gqa60 import GraphContract, Layer, Rotation, Session as Attention, Weight
from .kl1_kv60 import KVLayout
from .kl1_stack62 import (ALL, LAST, NONE, FinalNorm, Operands, RunPlan, Session as Stack,
                          bind_run, plan_run)
from .portfolio import check, digest, pin, vector


VERSION = 'kl1-model63-v1'
FRONT = 'f68cd9fffdbb8fa995ef0b912da33eeaafba004e'
ROLES = ('q','k','v','o','gate','up','down')
NAMES = ('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down')
ACTIVATIONS = ('normed_qkv','attention_output','normed_ffn','swiglu')
ROTATED = ('q','k')
SOURCE_CHUNK = 8 << 20


def _bits(f):
    return struct.unpack('<I',struct.pack('<f',f))[0]


def _f32(f):
    return struct.unpack('<f',struct.pack('<f',f))[0]


def _buffer(data, size):
    try:
        value = memoryview(data).cast('B')
    except (TypeError,ValueError) as error:
        raise ValueError('expected contiguous recorded bytes') from error
    check(value.nbytes==size,'recorded byte extent')
    return value


def _source_bytes(read_span, offset, size):
    value = _buffer(read_span(offset,size),size)
    check(value.readonly,'GGUF source must be a read-only view')
    return value


def _f32_sha(data, size, *, half=False):
    # Use one immutable payload for both the finite check and the digest.
    value = bytes(_buffer(data,size))
    check(all(math.isfinite(f) and (not half or abs(f)<=65504.0)
              for f, in struct.iter_unpack('<f',value)),'nonfinite F32 or unqualified half conversion')
    return sha256(value).hexdigest()


def _prefix_sha(data, position, vocab):
    value = bytes(_buffer(data,position*4))
    check(all(0<=token<vocab for token, in struct.iter_unpack('<i',value)),'committed token range')
    return sha256(value).hexdigest()


@dataclass(frozen=True)
class TensorSource:
    name: str
    offset: int
    size: int
    shape: tuple
    dtype: str


@dataclass(frozen=True)
class LayerSource:
    matrices: tuple
    norms: tuple


@dataclass(frozen=True)
class Program:
    model_sha256: str
    header_sha256: str
    header_bytes: int
    file_bytes: int
    vocab: int
    kv: KVLayout
    rope: Rotation
    epsilon_bits: int
    layers: tuple
    embedding: TensorSource
    final_gamma: TensorSource
    head: TensorSource

    @property
    def signature(self):
        return digest((VERSION,FRONT,self))


def _source(entry, name, shape, dtype, header_bytes, file_bytes):
    block, wire = {'Q4_0':(32,18),'F32':(1,4),'Q6_K':(256,210)}[dtype]
    size = (shape[0]//block)*wire*math.prod(shape[1:])
    check(type(entry) is dict and entry.get('tensor')==name and entry.get('dtype')==dtype and
          entry.get('gguf_shape')==list(shape) and type(entry.get('bytes')) is int and
          entry['bytes']==size and u64(entry.get('file_offset')) and
          header_bytes<=entry['file_offset']<=file_bytes-size,'private GGUF role, offset or extent')
    return TensorSource(name,entry['file_offset'],size,shape,dtype)


def program_from_roles(desc, model_sha256, *, header_fields, edition, capacity, max_append):
    """Consume the private describe() result and fields of the same parsed header."""
    check(type(desc) is dict and type(header_fields) is dict and pin(model_sha256) and
          desc.get('architecture')=='llama' and desc.get('frontend_commit')==FRONT and
          desc.get('format')=='little_endian_gguf' and type(desc.get('gguf_version')) is int and
          desc['gguf_version'] in (2,3) and
          desc.get('file_type')==2 and desc.get('blocked')==[] and pin(desc.get('header_sha256')),
          'qualified private MAIN61 llama description required')
    keys = ('header_bytes','file_bytes','vocab','layers','hidden','ffn','heads','kv_heads','d_k','d_v',
            'rope_dimensions','train_context')
    dims = tuple(desc.get(k) for k in keys)
    check(vector(dims,1) and type(capacity) is int and capacity<=desc['train_context'],
          'GGUF dimensions or context limit')
    hb,fb,vocab,count,hidden,f,heads,hk,d,dv,rot,_ = dims
    check(hb<fb and 1<=count<=512 and hidden==K and d==dv==rot and d*heads==K and d*hk==KV and
          f in FFN_WIDTHS and desc.get('matrix_role_order')==list(ROLES) and
          desc.get('norm_role_order')==['attn','ffn'],'plain Dense/GQA geometry or role order')
    graph = desc.get('graph')
    check(type(graph) is dict and graph.get('class')=='llama_model_llama' and graph.get('builder')=='graph<false>' and
          graph.get('activation')=='SiLU parallel gate/up' and graph.get('norm')=='RMS then multiply' and
          graph.get('tail_selection')=='final layer after attention output projection before residual and FFN' and
          graph.get('rope_freq_base_defaulted') is False and graph.get('rope_mode')==0 and
          graph.get('rope_freq_scale_bits')==graph.get('rope_attn_factor_bits')==_bits(1.0) and
          graph.get('rope_ext_factor_bits')==0 and graph.get('attn_residual_scale_bits',False) is None and
          graph.get('ffn_residual_scale_bits',False) is None and
          graph.get('default_qk_scale_bits')==_bits(1/_f32(math.sqrt(d))), 'plain graph arithmetic')
    base = header_fields.get('llama.rope.freq_base')
    eps = header_fields.get('llama.attention.layer_norm_rms_epsilon')
    count_rope = header_fields.get('llama.rope.dimension_count')
    check(type(base) in (int,float) and type(eps) in (int,float) and
          1<base<=3.4028234663852886e38 and 0<eps<=3.4028234663852886e38 and
          _bits(base)==graph.get('rope_freq_base_bits') and _bits(eps)==graph.get('rms_epsilon_bits') and
          _bits(eps)>0 and type(count_rope) is int and count_rope==d and
          'llama.rope.scaling.type' not in header_fields, 'explicit host RoPE and RMS parameters required')
    kv = KVLayout(edition,count,capacity,max_append,d,heads,hk,'f32-set-rows',graph['default_qk_scale_bits'])
    rope = Rotation(d,0,0,_bits(base),_bits(1.0),_bits(1.0))
    shapes = ((K,K),(K,KV),(K,KV),(K,K),(K,f),(K,f),(f,K))
    entries = desc.get('layer_roles')
    check(type(entries) is list and len(entries)==count,'complete GGUF layer roles')
    layers = []
    for i,layer in enumerate(entries):
        check(type(layer) is dict and layer.get('layer')==i and type(layer.get('matrices')) is dict and
              type(layer.get('norms')) is dict and set(layer['matrices'])==set(ROLES) and
              set(layer['norms'])=={'attn','ffn'}, 'named GGUF layer roles')
        prefix = f'blk.{i}.'
        matrices = tuple(_source(layer['matrices'][role],prefix+name+'.weight',shape,'Q4_0',hb,fb)
                         for role,name,shape in zip(ROLES,NAMES,shapes,strict=True))
        norms = tuple(_source(layer['norms'][r],prefix+r+'_norm.weight',(K,),'F32',hb,fb) for r in ('attn','ffn'))
        layers.append(LayerSource(matrices,norms))
    outside = desc.get('outside_block')
    check(type(outside) is dict and set(outside)=={'token_embd.weight','output_norm.weight','output.weight'},
          'embedding, output norm and Q6_K head roles')
    externals = tuple(_source(outside[name],name,shape,dtype,hb,fb) for name,shape,dtype in
                      (('token_embd.weight',(K,vocab),'Q4_0'),('output_norm.weight',(K,),'F32'),
                       ('output.weight',(K,vocab),'Q6_K')))
    spans = sorted((*externals,*(t for l in layers for t in l.matrices+l.norms)),key=lambda t:t.offset)
    check(all(a.offset+a.size<=b.offset for a,b in zip(spans,spans[1:])), 'overlapping GGUF role spans')
    return Program(model_sha256,desc['header_sha256'],hb,fb,vocab,kv,rope,_bits(eps),tuple(layers),*externals)


@dataclass(frozen=True)
class CpuExecution:
    layout: str
    stack_artifact: str
    reference_artifact: str
    profile_sha256: str
    graph_sha256: str

    def __post_init__(self):
        check(self.layout in ('raw','repack') and self.stack_artifact!=self.reference_artifact and
              all(map(pin,(self.stack_artifact,self.reference_artifact,self.profile_sha256,self.graph_sha256))),
              'independent CPU-only artifacts, profile and graph receipt')

    def signature(self, program, *, reference=False):
        engine, artifact = ('reference',self.reference_artifact) if reference else ('stack',self.stack_artifact)
        return digest((VERSION,'host-cpu',engine,artifact,self.layout,self.profile_sha256,self.graph_sha256,
                       program.signature))


@dataclass(frozen=True)
class Upload:
    tensor: str
    offset: int
    size: int
    raw_sha256: str
    owned: int
    token: int
    generation: int

    def __post_init__(self):
        check(type(self.tensor) is str and self.tensor and u64(self.offset) and u64(self.size,1) and
              pin(self.raw_sha256) and u64(self.owned) and u64(self.token) and
              bool(self.owned)!=bool(self.token) and u64(self.generation,1), 'actual native upload receipt')


def _live(upload, resolve_upload):
    snapshot = resolve_upload(upload.owned,upload.token)
    check(type(snapshot) is Upload and snapshot==upload,'stale upload generation or wrong native source role')


def _ordered_uploads(program, uploads):
    sources = tuple(t for l in program.layers for t in l.matrices)
    check(type(uploads) is tuple and len(uploads)==len(sources) and all(type(u) is Upload for u in uploads) and
          len({u.tensor for u in uploads})==len({(u.owned,u.token) for u in uploads})==
          len({u.generation for u in uploads})==len(sources), '7 unique live uploads per layer')
    by_name = {u.tensor:u for u in uploads}
    check(set(by_name)=={t.name for t in sources},'complete named native uploads')
    return by_name


def _source_identity(program, read_span):
    whole,header = sha256(),sha256()
    for pos in range(0,program.file_bytes,SOURCE_CHUNK):
        count = min(SOURCE_CHUNK,program.file_bytes-pos)
        span = _source_bytes(read_span,pos,count)
        whole.update(span)
        if pos<program.header_bytes:
            header.update(span[:min(count,program.header_bytes-pos)])
    check(header.hexdigest()==program.header_sha256,'GGUF header bytes changed')
    check(whole.hexdigest()==program.model_sha256,'whole GGUF bytes changed')


def _raw_upload(source, upload, read_span):
    check((upload.offset,upload.size)==(source.offset,source.size) and
          sha256(_source_bytes(read_span,source.offset,source.size)).hexdigest()==upload.raw_sha256,
          'uploaded raw GGUF slice identity changed')


def _norm(source, read_span):
    value = bytes(_source_bytes(read_span,source.offset,source.size))
    proof = _f32_sha(value,source.size)
    backing = (c_float*K).from_buffer_copy(value)
    return HostNorm(proof,addressof(backing),source.size),backing


@dataclass(frozen=True)
class Bound:
    program: Program
    execution: CpuExecution
    stack: Stack
    uploads: tuple
    layer_norms: tuple = field(repr=False)
    final_gamma: HostNorm = field(repr=False)
    _backing: tuple = field(repr=False,compare=False)

    @property
    def execution_signature(self):
        return self.execution.signature(self.program)

    @property
    def reference_signature(self):
        return self.execution.signature(self.program,reference=True)

    @property
    def signature(self):
        return digest((VERSION,self.execution_signature,self.stack.signature,self.uploads))

    def open_fields(self):
        c = self.stack.block.attention.context
        check(c.process==os.getpid() and c.thread==threading.get_native_id(),'original native owner thread')
        return self.stack.open_fields(self.layer_norms,self.final_gamma)


def bind_open(program, context, epoch, execution, uploads, read_span, resolve_upload):
    """Build a Stack.Session from one CPU process and freshly observed uploads."""
    check(type(program) is Program and type(context) is Context and type(execution) is CpuExecution and
          context.artifact==execution.stack_artifact and context.edition==program.kv.edition and
          type(context.pd) is int and context.pd==0 and u64(context.common_runtime,1) and
          u64(context.dense_owner,1) and u64(context.generation,1) and
          context.process==os.getpid() and context.thread==threading.get_native_id() and
          u64(epoch,1) and sys.byteorder=='little' and callable(read_span) and callable(resolve_upload),
          'same process, CPU stack build and native owner required')
    by_name = _ordered_uploads(program,uploads)
    _source_identity(program,read_span)
    a_layers, tails, layer_norms, backing, ordered = [],[],[],[],[]
    for layer in program.layers:
        weights = []
        for role,source in zip(ROLES,layer.matrices,strict=True):
            u = by_name[source.name]
            _raw_upload(source,u,read_span)
            ordered.append(u)
            kind = Weight if role in ROLES[:3] else Matrix
            weights.append(kind(role,*source.shape,u.raw_sha256,u.generation,owned=u.owned,token=u.token))
        a_layers.append(Layer(tuple(weights[:3]),program.rope))
        n = tuple(_norm(t,read_span) for t in layer.norms)
        norms = tuple(Norm(role,h.vector_sha256,program.epsilon_bits) for role,(h,_) in zip(('attn','ffn'),n,strict=True))
        tails.append(Tail(tuple(weights[3:]),norms,None,None,execution.graph_sha256))
        layer_norms.append(tuple(h for h,_ in n))
        backing.extend(b for _,b in n)
    gamma, buf = _norm(program.final_gamma,read_span)
    backing.append(buf)
    attention = Attention(program.kv,context,epoch,GraphContract(execution.graph_sha256,True),tuple(a_layers))
    stack = Stack(Block(attention,tuple(tails),execution.graph_sha256),FinalNorm(gamma.vector_sha256,program.epsilon_bits))
    for u in ordered:
        _live(u,resolve_upload)
    return Bound(program,execution,stack,tuple(ordered),tuple(layer_norms),gamma,tuple(backing))


@dataclass(frozen=True)
class LayerCapture:
    layer: int
    activations: tuple
    oracles: tuple
    rotated_qk: tuple


@dataclass(frozen=True)
class Cursor:
    generation: int
    session: int
    revision: int
    committed: int
    pending: int = 0
    next_layer: int = 0
    reserved: int = 0

    def __post_init__(self):
        check(all(u64(v,1) for v in (self.generation,self.session,self.revision)) and
              vector((self.committed,self.pending,self.next_layer,self.reserved)), 'live KV cursor fields')


def _check_cursor(cursor, generation, layers, position, original=None):
    check(type(cursor) is Cursor and cursor.generation==generation and cursor.committed==position and
          cursor.pending==cursor.next_layer==cursor.reserved==0 and cursor.revision<=(1<<64)-3-layers,
          'current idle Stack cursor required')
    if original is not None:
        check(cursor.session==original.session and cursor.revision>=original.revision,
              'Stack session changed or cursor revision rolled back')


def _layer_hashes(c, layer, layer_count, f, rows, selection):
    check(type(c) is LayerCapture and type(c.layer) is int and c.layer==layer and layer<layer_count and
          type(c.activations) is type(c.oracles) is type(c.rotated_qk) is tuple and
          (len(c.activations),len(c.oracles),len(c.rotated_qk))==(4,7,2),'ordered recorded layer tensors')
    suffix = 1 if selection==LAST and layer+1==layer_count else rows
    nx = (rows*K,rows*K,suffix*K,suffix*f)
    ny = (rows*K,rows*KV,rows*KV,rows*K,suffix*f,suffix*f,suffix*K)
    act = tuple(_f32_sha(v,4*n) for v,n in zip(c.activations,nx,strict=True))
    out = tuple(_f32_sha(v,4*n,half=(i==2)) for i,(v,n) in enumerate(zip(c.oracles,ny,strict=True)))
    post = tuple(_f32_sha(v,4*n,half=True) for v,n in zip(c.rotated_qk,(rows*K,rows*KV),strict=True))
    return act,out,post


@dataclass(frozen=True)
class RecordedRun:
    bound: Bound = field(repr=False)
    plan: RunPlan = field(repr=False)
    input_sha256: str
    prefix_sha256: str
    cursor: Cursor
    source: str = 'reference'
    source_signature: str | None = None

    @property
    def signature(self):
        parts = (VERSION,self.bound.signature,self.plan.signature,self.input_sha256,self.prefix_sha256,self.cursor)
        return digest(parts if self.source=='reference' else (*parts,self.source))


class Recorder:
    """Consume one measured layer per callback and release its raw payload."""

    def __init__(self, bound, position, rows, selection, input_f32, committed_ids, *, reference_signature, cursor):
        check(type(bound) is Bound and reference_signature==bound.reference_signature,'same independent CPU reference')
        self._start(bound,position,rows,selection,input_f32,committed_ids,reference_signature,cursor,'reference')

    @classmethod
    def for_execution(cls, bound, position, rows, selection, input_f32, committed_ids, *, cursor):
        check(type(bound) is Bound,'same native CPU stack required')
        rec = cls.__new__(cls)
        rec._start(bound,position,rows,selection,input_f32,committed_ids,bound.execution_signature,cursor,'execution')
        return rec

    def _start(self, bound, position, rows, selection, input_f32, committed_ids, signature, cursor, source):
        check(vector((position,rows,selection)) and selection in (ALL,LAST,NONE) and
              0<rows<=bound.program.kv.max_append and position+rows<=bound.program.kv.capacity,
              'CPU stack append boundary')
        self._count = len(bound.program.layers)
        _check_cursor(cursor,bound.stack.block.attention.context.generation,self._count,position)
        self._input_sha = _f32_sha(input_f32,rows*4*K)
        self._prefix_sha = _prefix_sha(committed_ids,position,bound.program.vocab)
        self._bound = bound
        self._position = position
        self._rows = rows
        self._selection = selection
        self._source_signature = signature
        self._source = source
        self._cursor = cursor
        self._operands = []
        self._state = 'ready'

    def _close(self, state):
        self._operands.clear()
        self._state = state

    def _ready(self):
        check(self._state=='ready',f'reference recorder is {self._state}')

    def abort(self):
        if self._state=='ready':
            self._close('failed')

    def push(self, capture):
        """Return normalized-input, projection-output and post-RoPE SHA tuples."""
        self._ready()
        try:
            layer = len(self._operands)
            check(layer<self._count,'excess recorded layers')
            f = self._bound.stack.block.tail[layer].ffn_width
            act,out,post = _layer_hashes(capture,layer,self._count,f,self._rows,self._selection)
            finite = digest((self._source_signature,self._input_sha,self._prefix_sha,self._position,
                             self._rows,self._selection,layer,act,out,post))
            self._operands.append(Operands(act,out,finite))
            return act,out,post
        except BaseException:
            self._close('failed')
            raise

    def finish(self):
        self._ready()
        try:
            check(len(self._operands)==self._count,'incomplete reference capture')
            plan = plan_run(self._bound.stack,self._position,self._rows,self._selection,tuple(self._operands))
            result = RecordedRun(self._bound,plan,self._input_sha,self._prefix_sha,self._cursor,
                                 self._source,self._source_signature)
        except BaseException:
            self._close('failed')
            raise
        self._close('finished')
        return result


def plan_recorded(bound, position, rows, selection, input_f32, committed_ids, captures, *, reference_signature, cursor):
    """Hash each real reference layer as it arrives. Retain digests, not payloads."""
    rec = Recorder(bound,position,rows,selection,input_f32,committed_ids,
                   reference_signature=reference_signature,cursor=cursor)
    for capture in captures:
        rec.push(capture)
        del capture
    return rec.finish()


def bind_recorded(record, x, scratch, y, resolve_root, read_x, committed_ids, resolve_upload, *, cursor):
    """Recheck current CPU input, prefix, roots and live uploads before replay."""
    check(type(record) is RecordedRun and record.source=='reference' and
          record.source_signature==record.bound.reference_signature and callable(read_x) and callable(resolve_upload),
          'independent reference capture required')
    plan, bound = record.plan,record.bound
    _check_cursor(cursor,bound.stack.block.attention.context.generation,len(plan.layers),plan.position,record.cursor)
    args = bind_run(plan,x,scratch,y,resolve_root)
    check(plan.session is bound.stack and _prefix_sha(committed_ids,plan.position,bound.program.vocab)==record.prefix_sha256,
          'live CPU prefix or stack drift')
    count = plan.rows*4*K
    check(_f32_sha(read_x(x,count),count)==record.input_sha256,'current Dense X differs from recorded input')
    for u in bound.uploads:
        _live(u,resolve_upload)
    return dict(fields=args['fields'],signature=digest((record.signature,args['signature'],cursor)))
