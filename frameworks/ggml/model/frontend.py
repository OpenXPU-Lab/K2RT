# SPDX-License-Identifier: Apache-2.0
"""One request for dense GGUF applications. No backend/registry initialization."""
from dataclasses import dataclass
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_evidence import (ROOT, canonical, decode, need, physical_source, sha, stamp,
                            source_wire, projection_shapes, layout)
from model_teacher import (SELECTIONS, calls as graph_calls, widths as graph_widths,
                           signature, scope, graph_completion)
from model_generation import bounds as generation_bounds, generate_completion
from model_feedback import feedback_completion, feedback_report
from model_geometry import from_program, full_declaration, declaration, corpus_declaration
from model_prefill import completion as prefill_completion
from compiler.kl1_header63 import dense_header, header_guard
from compiler.kl1_model63 import program_from_roles
if __package__:
    from .strata_inputs import strata_inputs
else:
    from strata_inputs import strata_inputs

STANDARD = ('cpu', 'plain', 'project', 'capture', 'duo')
GREEDY = ('stack-generate', 'stack-feedback')
TRAJECTORIES = ('stack-audit', *GREEDY)


@dataclass(frozen=True)
class Geometry:
    """Source-level eligibility only, before layout, policy and graph scheduling."""
    version: int
    default_rope_base: bool
    projections: int
    model_slots: int
    group_input_shape: bool
    native_head_shape: bool


def _geometry(desc):
    # CommonQ4 supports more widths than the model token API. Count only
    # projections that can enter both plan_impl and model_attach_impl.
    matrices = [role['gguf_shape'] for layer in desc['layer_roles']
                for role in layer['matrices'].values()]
    slots = sum(32 <= k <= 16384 and k % 32 == 0 and 64 <= n <= 16384 and n % 64 == 0
                for k, n in matrices)
    # Keep these restrictions at the operation, not the whole model.
    group = any(k == 2048 and n in (2048, 256, 5632, 6144) for k, n in matrices)
    head = desc['hidden'] in (2048, 4096) and desc['vocab'] == 32000
    return Geometry(desc['gguf_version'], desc['graph']['rope_freq_base_defaulted'],
                    len(matrices), slots, group, head)


@dataclass(frozen=True)
class Invocation:
    route: str
    args: tuple
    wire: str
    calls: tuple
    model_sha256: str
    input_sha256: str
    vocab: int
    head: str
    geometry: Geometry
    end_ids: tuple = ()
    end_sha256: str = ''

    @property
    def inspection(self):
        """Inspection argv for the same Stack executable, or None for standard GGML."""
        if self.route in STANDARD:
            return None
        need(self.route in (*TRAJECTORIES, 'stack-short', 'stack-long', 'stack-corpus'), 'unknown client')
        return ('k2rt-model', *self.args)

    @property
    def widths(self):
        """Per-append delivery and head widths, available for complete teacher trajectories."""
        need(self.route=='stack-audit','teacher widths only')
        return graph_widths(self.verify_plan(self.wire))

    def verify_plan(self, observed):
        """Check the owner's Stack declaration and request shapes. No execution authority."""
        need(self.route in (*TRAJECTORIES, 'stack-short', 'stack-long', 'stack-corpus') and
             type(observed) is str and '\n' not in observed and '\r' not in observed,
             'single Stack plan line required')
        p = decode(observed)
        need((observed if self.route in TRAJECTORIES else canonical(p)) == self.wire,
             'Stack executable declaration mismatch')
        src = p['source']
        projection_shapes(src)
        need(self.vocab==src['vocab'] and self.head=='cpu-q6_k-4' and
             self.geometry.projections==src['layers']*7, 'Stack metadata')
        prefix = p['prefix']
        if self.route=='stack-corpus':
            need(self.args[:2]==('corpus','--plan-corpus') and len(self.args)==4 and
                 canonical(corpus_declaration(src,p['blocks']))==self.wire,'corpus request')
            calls = _corpus_calls(p['blocks'])
        elif self.route=='stack-audit':
            cap = p.get('capacity',256)
            scope(p,cap)
            need(self.args[:2]==('graph','--plan512' if cap==512 else '--plan') and
                 self.args[4:]==tuple(map(str,(prefix,p['selection'],p['dirty']))), 'audit args')
            calls = tuple(graph_calls(p))
        elif self.route in GREEDY:
            generation_bounds(p,list(self.end_ids))
            feedback = self.route=='stack-feedback'
            pair = ('feedback','--plan-feedback') if feedback else ('generate','--plan')
            need((p.get('kind')=='feedback73' if feedback else 'kind' not in p) and
                 self.args[:2]==pair and len(self.args)==7 and
                 self.args[4:6]==(str(prefix),str(p['limit'])) and
                 sha(struct.pack('<%di'%len(self.end_ids), *self.end_ids))==self.end_sha256,
                 'generation args')
            calls = _calls(256,64,src['m'],prefix,'last',prefix)
        else:
            m = src['m']
            if m==64:
                need(self.route=='stack-short' and self.args[:2]==('full','--plan-full') and
                     len(self.args)==4 and src['input'][2]==2048 and
                     layout(src['layers'],src['ff'],m,capacity=512).items()<=src.items(),
                     'short layout')
                expected = full_declaration(src)
            else:
                need(self.args[:3]==('wide','--plan-wide',str(m)) and len(self.args)==5,
                     'wide args')
                expected = declaration(src,prefix,self.route[6:])
            need(canonical(expected)==self.wire, 'full prefill')
            calls = _calls(p['capacity'],512,m,prefix,'all',prefix)
        need(canonical(self.calls)==canonical(calls), 'call sequence')
        return p

    def verify_inspection(self, observed):
        """The executable compares plan bytes, unlike a canonical compiler key."""
        p = self.verify_plan(observed)
        if self.route not in TRAJECTORIES:
            src = source_wire(p['source'])
            plan = (corpus_declaration(src,p['blocks']) if self.route=='stack-corpus' else
                    full_declaration(src) if src['m']==64 else
                    declaration(src,p['prefix'],p['edition']))
            need(observed==json.dumps(plan,separators=(',',':'),allow_nan=False),
                 'expected original prefill inspection order')
        return p

    def command(self, scores, *, hidden=None, bdf=None, observed=None, steps=None, fixed=None,
                repeats=None):
        """Return executable name, arguments and binding variables to the original owner."""
        need(repeats is None or self.route=='plain', 'hot teacher requires plain GGML')
        generate = self.route in GREEDY
        feedback = self.route == 'stack-feedback'
        if feedback:
            need(type(fixed) is tuple and len(fixed)==3 and all(fixed), 'fixed trace and endpoints')
        else:
            need(fixed is None, 'unexpected feedback outputs')
        need(bool(steps) if generate else steps is None, 'trace output')
        if self.route in STANDARD:
            need(hidden is None and bdf is None and observed is None, 'GGML owns placement')
            request = _standard_request(self)
            mode, model, ids, *rest = self.args
            if repeats is not None:
                _hot_teacher_request(request,repeats)
                rest.append(str(repeats))
            return ('k2rt-ggml', mode, model, ids, str(scores), *rest), {
                'K2RT_GGML_REQUEST': self.wire,
            }
        self.verify_inspection(observed)
        need(bdf and hidden and str(hidden) != str(scores), 'Stack endpoints')
        client, variant, inspect, *rest = self.inspection
        env = dict(GRAPH73_MODEL_SHA256=self.model_sha256, GRAPH73_INPUT_SHA256=self.input_sha256)
        if generate:
            if feedback:
                files = tuple(map(str,(steps,scores,hidden,*fixed)))
                need(all(files) and len(set(files))==6, 'feedback output alias')
                env.update(GEN73_FEEDBACK_PLAN=observed, GEN73_END_SHA256=self.end_sha256)
                return (client,variant,'--feedback',bdf,*rest,*files),env
            need(str(steps) not in (str(scores),str(hidden)), 'trace alias')
            mode = '--decode'
            env.update(GEN73_PLAN=observed, GEN73_END_SHA256=self.end_sha256)
            rest.append(str(steps))
        elif variant == 'corpus':
            mode = '--corpus'
            env['CORPUS_PLAN'] = observed
        elif variant == 'graph':
            suffix = '512' if inspect == '--plan512' else ''
            mode = '--audit'+suffix
            env['GRAPH73_PLAN'+suffix] = observed
        else:
            mode = '--'+variant
            env['FULL75_PLAN' if variant == 'full' else 'WIDE76_PLAN'] = observed
        return (client, variant, mode, bdf, *rest, str(scores), str(hidden)), env


def _calls(capacity, batch, width, prefix, output, tokens):
    need(all(type(x) is int for x in (capacity, batch, width, prefix, tokens)) and
         capacity in (256, 512, 768, 1024) and 64 <= batch <= capacity and
         1 <= width <= batch and 1 <= prefix <= tokens <= capacity, 'call shape')
    need(output in ('all', 'last') or (output == 'score' and prefix == 512), 'mask')
    first = {'all': 0, 'last': prefix-1, 'score': 256}[output]
    starts = [*range(0, prefix, width), *range(prefix, tokens)]
    return tuple((a, b-a, min(b-a, max(0, first-a)), max(0, b-first))
                 for a, b in zip(starts, [*starts[1:], tokens], strict=True))


def _corpus_calls(blocks):
    need(type(blocks) is int and 1<=blocks<=12, 'corpus count')
    return _calls(512,512,128,512,'all',512)*blocks


def _standard_request(job):
    """Validate the existing standard request wire, including unreturned input rows."""
    need(job.route in STANDARD and job.head=='ggml-scheduled-q6_k', 'GGML only')
    req=decode(job.wire)
    need(type(req) is list and len(req)==11 and canonical(req)==job.wire, 'GGML request')
    mode,cap,batch,width,prefix,mask,layers,hidden,vocab,model,ids=req
    for stamp_fields in (model,ids):
        need(type(stamp_fields) is list and len(stamp_fields)==7 and
             all(type(x) is int for x in stamp_fields) and stamp_fields[2]>0, 'source stamp')
    need(mode==job.route and len(job.args)==11 and job.args[0]==mode and
         job.args[3:]==tuple(map(str,req[1:9])) and
         all(type(x) is int and x>0 for x in (layers,hidden,vocab)) and vocab==job.vocab and
         layers*7==job.geometry.projections and ids[2]%4==0, 'GGML arguments')
    calls=_calls(cap,batch,width,prefix,mask,ids[2]//4)
    need(canonical(calls)==canonical(job.calls), 'GGML input schedule')
    return req


def _hot_teacher_request(request,repeats):
    mode,cap,batch,width,prefix,mask,_,_,vocab,_,ids=request
    need(type(repeats) is int and 1<=repeats<=32 and mode=='plain' and
         cap in (256,1024) and batch<=512 and prefix in (17,128,512) and
         width>=prefix and mask=='last' and ids[2]==4*(prefix+6) and
         2<=vocab<=131072, 'hot teacher shape')


def teacher_window(ids, *, prefix, steps, vocab, capacity, batch, final_only, decimal_sha256=None):
    """Map one legacy teacher request to raw IDs, labels and prepare() options.

    Pass either an integer sequence or immutable ASCII file bytes with the
    independent decimal_sha256. Keep the complete source pin for all labels.
    The last label is never fed. The legacy non-final mask only coincides
    with LAST on a single prefix wave. Do not emulate it by changing masks.
    """
    need(all(type(v) is int for v in (prefix, steps, vocab, capacity, batch)) and
         type(final_only) is bool and 1 <= steps <= 512 and 1 <= prefix <= capacity-steps and
         2 <= vocab < 1 << 20 and 64 <= batch <= 512 and
         (final_only or prefix <= batch), 'legacy teacher geometry or mask')
    _calls(capacity, batch, batch, prefix, 'last', prefix+steps-1)
    if isinstance(ids,bytes):
        need(sha(ids)==decimal_sha256, 'decimal token digest')
        words = ids.split(None,1_000_000)
        need(prefix+steps<=len(words)<=1_000_000, 'decimal token count')
        # Check the whole source, even the unconsumed tail. The original
        # fixtures use unsigned decimal ASCII separated by whitespace.
        window = []
        for word in words:
            need(word.isdigit() and len(word)<=7, 'decimal token')
            token = int(word)
            need(token<vocab, 'decimal token range')
            if len(window)<prefix+steps:
                window.append(token)
        window = tuple(window)
    else:
        need(decimal_sha256 is None and not isinstance(ids,(bytearray,memoryview)), 'integer token sequence')
        window = tuple(ids[:prefix+steps])
    need(len(window) == prefix+steps and all(type(t) is int and 0 <= t < vocab for t in window),
         'teacher input or label')
    raw = struct.pack('<'+'i'*(len(window)-1), *window[:-1])
    return raw, window[prefix:], dict(prefix=prefix, capacity=capacity, batch=batch,
                                     width=batch, output='last', input_sha256=sha(raw))


def _trajectory(desc, fields, sm, si, raw, *, route, model, ids, model_sha256, input_sha256,
                prefix, width, capacity, batch, output, dirty, limit, stop):
    m = min(prefix,64)
    need(0<prefix<=capacity and capacity in (256,512) and batch==64 and width in (m,64) and
         sm[2]<=8<<30 and int(model_sha256[:16],16), 'short Stack geometry')
    program = program_from_roles(desc,model_sha256,header_fields=fields,edition='short',
                                 capacity=capacity,max_append=m)
    end, eh = [], ''
    if route=='stack-audit':
        need(limit is None and stop is None and output in SELECTIONS, 'teacher mode')
        select = SELECTIONS.index(output)
        if dirty:
            need(raw[-48:-24]!=raw[-24:], 'identical pollution')
        p = signature(program,sm,si,prefix,select,int(dirty),capacity=capacity)
        args = ('graph','--plan512' if capacity==512 else '--plan',str(model),str(ids),
                str(prefix),str(select),str(int(dirty)))
        calls = tuple(graph_calls(p))
        if capacity==512:
            p = {'capacity':capacity, **p}
    else:
        need(not dirty and capacity==256 and output=='last' and stop is not None, 'greedy mode')
        path, se, data, eh = stop
        need(len(data)==se[2] and 0<len(data)<=256 and len(data)%4==0 and
             sha(data)==eh and tuple(se[:2]) not in (tuple(sm[:2]),tuple(si[:2])), 'EOG file')
        end = [i for i, in struct.iter_unpack('<i',data)]
        p = dict(prefix=prefix,limit=limit,end=se,source=physical_source(program,sm,si,m))
        generation_bounds(p,end)
        mode = ('generate','--plan')
        if route=='stack-feedback':
            p = dict(kind='feedback73',**p)
            mode = ('feedback','--plan-feedback')
        args = (*mode,str(model),str(ids),str(prefix),str(limit),str(path))
        # Only prefill is certain before the first decision. EOG can stop the decode.
        calls = _calls(capacity,batch,m,prefix,output,prefix)
    p['source'] = source_wire(p['source'])
    wire = json.dumps(p,separators=(',',':'),allow_nan=False)
    return Invocation(route,args,wire,calls,model_sha256,input_sha256,desc['vocab'],
                      'cpu-q6_k-4',_geometry(desc),tuple(end),eh)


def _directory_reader(read_span, size):
    """One mapping, distinct upstream and strict Stack directory validation."""
    parsed = {}

    def read(standard):
        if standard not in parsed:
            parsed[standard] = (dense_header(read_span,size,ROOT,upstream=True)
                                if standard else header_guard(read_span,size,ROOT))
        return parsed[standard]
    return read


def _lower(read_span, sm, si, raw, **request):
    """Single-directory path for metadata-only callers."""
    return _lower_bound(_directory_reader(read_span,sm[2]), sm,si,raw,**request)


def _lower_bound(directory, sm, si, raw, *, route, model, ids, model_sha256, input_sha256,
           prefix, width, capacity, batch, output, dirty=False, limit=None, stop=None):
    need(route in (*STANDARD, *TRAJECTORIES, 'stack-short', 'stack-long', 'stack-corpus'), 'explicit backend required')
    need(type(dirty) is bool and (route in TRAJECTORIES or
         (not dirty and limit is None and stop is None)), 'unexpected trajectory arguments')
    corpus = route=='stack-corpus'
    need(len(raw) == si[2] and 0 < len(raw) <= (12*2048 if corpus else 4096) and not len(raw) % 4 and
         sha(raw) == input_sha256, 'IDs')
    tokens = len(raw)//4
    if corpus:
        need(all(type(x) is int for x in (capacity,batch,width,prefix)) and
             (capacity,batch,width,prefix,output)==(512,512,128,512,'all') and tokens%512==0,
             'corpus must contain complete independent blocks')
        calls = _corpus_calls(tokens//512)
    elif route in TRAJECTORIES:
        need(all(type(x) is int for x in (capacity,batch,width,prefix)) and
             1<=prefix<=tokens, 'prompt shape')
    else:
        calls = _calls(capacity, batch, width, prefix, output, tokens)
    standard = route in STANDARD
    desc, fields = directory(standard)
    v = desc['vocab']
    need((standard or desc['gguf_version'] == 3) and 2 <= v < 1 << 20 and
         desc['train_context'] >= capacity and all(0 <= x < v for x, in struct.iter_unpack('<i', raw)),
         'GGUF context or token')
    spm = standard and fields.get('tokenizer.ggml.model') == 'llama'
    add_bos = fields.get('tokenizer.ggml.add_bos_token', spm)
    need(type(add_bos) is bool, 'BOS policy')
    if add_bos:
        bos = fields.get('tokenizer.ggml.bos_token_id', 1 if spm else None)
        starts = range(0,len(raw),2048) if corpus else (0,)
        need(type(bos) is int and all(bos == struct.unpack_from('<i',raw,a)[0] for a in starts),'BOS')
    if route in TRAJECTORIES:
        return _trajectory(desc,fields,sm,si,raw,route=route,model=model,ids=ids,
                           model_sha256=model_sha256,input_sha256=input_sha256,prefix=prefix,
                           width=width,capacity=capacity,batch=batch,output=output,
                           dirty=dirty,limit=limit,stop=stop)
    geometry = _geometry(desc)
    if route in ('project', 'capture', 'duo'):
        need(geometry.model_slots, 'no model projection fits the Q4 owner')
    if standard:
        dims = desc['layers'], desc['hidden'], v
        args = (route, str(model), str(ids), *map(str, (capacity, batch, width, prefix, output, *dims)))
        wire = [route, capacity, batch, width, prefix, output, *dims, sm, si]
        head = 'ggml-scheduled-q6_k'
    else:
        need(output == 'all' and (corpus or prefix == tokens) and batch == 512 and
             capacity == max(512,prefix) and (prefix <= 512 or route == 'stack-long') and
             width in (64, 128, 129) and sm[2] <= 8 << 30 and int(model_sha256[:16], 16),
             'direct Stack full-prefix contract')
        program = program_from_roles(desc, model_sha256, header_fields=fields,
                                     edition='short' if corpus else route[6:], capacity=capacity, max_append=width)
        if corpus:
            wire = from_program(program,sm,si,prefix,blocks=tokens//512)
            args = ('corpus','--plan-corpus',str(model),str(ids))
        elif width == 64:
            need(route == 'stack-short' and tokens == 512, 'short edition and eight calls')
            wire = full_declaration(physical_source(program, sm, si, width, capacity=capacity))
            args = ('full', '--plan-full', str(model), str(ids))
        else:
            wire = from_program(program, sm, si, prefix)
            args = ('wide', '--plan-wide', str(width), str(model), str(ids))
        head = 'cpu-q6_k-4'
    return Invocation(route, args, canonical(wire), calls, model_sha256, input_sha256, v, head, geometry)


def prepare(model, ids, *, route, model_sha256, input_sha256,
            prefix, width, capacity=512, batch=512, output='all', dirty=False, limit=None,
            eog=None, eog_sha256=None):
    """Bind immutable local files. The controller still authenticates their use at entry."""
    req = dict(ids=ids, route=route, input_sha256=input_sha256, prefix=prefix, width=width,
               capacity=capacity, batch=batch, output=output, dirty=dirty, limit=limit,
               eog=eog, eog_sha256=eog_sha256)
    return prepare_many(model, (req,), model_sha256=model_sha256)[0]


def prepare_many(model, requests, *, model_sha256):
    """Plan one group on a single read-only GGUF. No state survives the call."""
    model = Path(model)
    with ExitStack() as held:
        sources = {}

        def bind(path):
            path = Path(path)
            need(not path.is_symlink() and path.is_file(), 'source')
            key = str(path)
            if key in sources:
                # Widths sharing one token file use one descriptor. Every
                # request still checks its own byte count and digest.
                _, fp, st = sources[key]
                need(st == stamp(fp), 'source drift')
                fp.seek(0)
                return fp, st
            fp = held.enter_context(path.open('rb'))
            st = stamp(fp)
            sources[key] = (path,fp,st)
            return fp,st

        weights, sm = bind(model)
        data = held.enter_context(mmap.mmap(weights.fileno(), 0, access=mmap.ACCESS_READ))
        directory = _directory_reader(lambda off,n: data[off:off+n], sm[2])

        def one(*, ids, route, input_sha256, prefix, width, capacity=512, batch=512,
                output='all', dirty=False, limit=None, eog=None, eog_sha256=None):
            need(sm == stamp(weights), 'model drift')
            ids = Path(ids)
            tokens, si = bind(ids)
            stop = None
            if route in GREEDY:
                need(eog is not None, 'EOG')
                f, se = bind(eog)
                stop = (eog, se, f.read(257), eog_sha256)
            else:
                need(eog is None and eog_sha256 is None, 'unexpected EOG')
            return _lower_bound(directory, sm, si, tokens.read(12*2048+1 if route=='stack-corpus' else 4097),
                                route=route, model=model, ids=ids, model_sha256=model_sha256,
                                input_sha256=input_sha256, prefix=prefix, width=width, capacity=capacity,
                                batch=batch, output=output, dirty=dirty, limit=limit, stop=stop)

        jobs = tuple(one(**r) for r in requests)
        need(jobs, 'empty request group')
        need(sm == stamp(weights), 'model drift')
        need(sha(data) == model_sha256, 'GGUF digest')
        for path,fp,st in sources.values():
            need(st == stamp(fp) and os.path.samestat(os.fstat(fp.fileno()),
                 path.stat(follow_symlinks=False)), 'source drift')
        return jobs


def standard_completion(invocation, report, *, repeats=None):
    """Check application calls only. Bridge, roots, weights and score content are independent."""
    request = _standard_request(invocation)
    rows = invocation.calls[-1][-1]
    expected = dict(request=request, calls=invocation.calls, rows=rows, closed=True)
    if repeats is not None:
        _hot_teacher_request(request,repeats)
        timing_keys={'pp_decode6_ns','reset_ns'}
        expected.update(warmups=1,repeats=repeats,matched_warmup=True,kv_reset='data')
        need(type(report) is dict and report.keys()==expected.keys()|timing_keys and rows==7,
             'hot teacher record')
        resets,pairs=report['reset_ns'],report['pp_decode6_ns']
        def duration(value):
            return type(value) is int and 0<value<2**64
        need(type(resets) is list and len(resets)==repeats and all(map(duration,resets)) and
             type(pairs) is list and len(pairs)==repeats and
             all(type(pair) is list and len(pair)==2 and all(map(duration,pair)) for pair in pairs),
             'hot teacher intervals')
        expected.update(reset_ns=resets,pp_decode6_ns=pairs)
    need(canonical(report) == canonical(expected), 'GGML call stream')
    return dict(rows=rows, bytes=rows * invocation.vocab * 4, head=invocation.head,
                provider_verified=False, price=None)
