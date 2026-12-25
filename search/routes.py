# SPDX-License-Identifier: Apache-2.0
"""Structural comparisons between GGML controls and Stack waves. No scheduler or runtime calls."""
from hashlib import sha256
from compiler.ir.schedule import Stage, Edge, pipeline
from compiler.kl1_model63 import Program
from compiler.kl1_flash59_native import REQUIRED_ENV
from compiler.kl1_pool_history import flash_bytes
from .placement import AUTO, EVO, placement, cold
from compiler.portfolio import check,digest,pin,vector

COLUMNS = ('community','main54','current','fast')
CONTRACT = 'route76-all-v1'


def _arm(identity,model,shape,parts,mechanism,detail,*,blocked=None):
    check(set(identity)=={'source','build','order','projection'} and
          all(pin(identity[k]) for k in ('source','projection')) and
          all(identity[k] is None or pin(identity[k]) for k in ('build','order')),'arm identity')
    calls = []
    at = 0
    for pos,m in parts:
        check(type(pos) is type(m) is int and pos==at and 1<=m<=512-at,'ordered ALL partition')
        calls.append([at,m,sha256(bytes([1])*m).hexdigest(),digest([identity['projection'],shape,m])])
        at += m
    check(at and pin(model),'empty or anonymous plan')
    route = digest([CONTRACT,model,mechanism,detail,calls])
    expected = dict(source=identity['source'],build=identity['build'],order=identity['order'],
                    calls=calls,route=route)
    return dict(model=model,shape=list(shape),rows=at,mechanism=mechanism,detail=detail,
                expected=expected,blocked=blocked,dispatch=False,deploy=False,price_ns=None)


def frontend(eligibility,shape,widths,*,family,env,model,identity,capacity=512):
    """Retain original GGML even when its optional full graph matcher declines."""
    check(family in COLUMNS[:2] and vector(shape,1) and len(shape)==6
          and vector(widths,1) and max(widths)<=512,'frontend bindings')
    check(all(env.get(k,'0')=='0' for k in (AUTO,EVO)),'separate placement required')
    l,d,h,hk,f,v = shape
    parts,screen = [],[]
    pos = 0
    for m in widths:
        r = eligibility((l,d,h,hk,f,capacity,max(widths),m,v),family=family,env=env,pos=pos)
        check(r['frontend'] and not r['verified'],'matcher cannot attest execution')
        screen.append(r)
        parts.append((pos,m))
        pos += m
    return _arm(identity,model,shape,parts,family,dict(geometry=screen,capacity=capacity,env=env))


def _shape(p):
    check(type(p) is Program,'Compiler program required')
    k = p.kv
    return (k.layers,k.dim,k.heads,k.kv_heads,p.layers[0].matrices[4].shape[1],p.vocab)


def resident(eligibility,p,job,*,env,identity):
    """Independent GGML provider policy. Never add a cache to an unmodified Stack image."""
    widths = tuple(job['widths'])
    original = placement(p,widths,job['mode'],terms=tuple(tuple(r) for r in job['terms']),
                         budget=job['budget'])
    check(all(digest(job[k])==digest(v) for k,v in original.items()),'partial owner or placement drift')
    base = frontend(eligibility,_shape(p),widths,family='main54',env=env,model=p.model_sha256,identity=identity)
    terms = ','.join(f'{k}x{n}x{m}:{rule}' for k,n,m,rule in job['terms'])
    policy = {AUTO:'1' if job['mode']=='auto54' else '0',EVO:terms or '0'}
    detail = dict(base['detail'],allocation=original,policy=policy)
    conflict = any(env.get(k,v)!=v for k,v in (
        ('KUNLUN_W8_PP','1'),('KUNLUN_W8_PT','1'),('KUNLUN_W8_PERROW','all'),
        ('KUNLUN_W8_QUANT_SDNN','1'),('KUNLUN_W8_SCRATCH_MB','8'),('KUNLUN_W8_SCRATCH_HBM','0'),
        ('KUNLUN_V7_WAVE102','1'),('KUNLUN_V7_GEMV','1'),('KUNLUN_PP_W8','0'),('KUNLUN_PP_W4','0')))
    reason = 'unsupported placement policy' if conflict else job['reason']
    return _arm(identity,p.model_sha256,_shape(p),[(x[0],x[1]) for x in base['expected']['calls']],
                job['mode'],detail,blocked=reason)


def _schedule(parts,overlap):
    # Stage indices are IR dependencies, never a prediction in nanoseconds.
    stages = (Stage('prepare',0),Stage('run_io',1,(Edge(0,2,'input'),)),
              Stage('head',2,(Edge(1,2,'hidden'),)))
    if overlap:
        events = list(pipeline(stages,len(parts)))
    else:
        events = [(i*3+t,s,i) for i in range(len(parts)) for t,s,_ in pipeline(stages,1)]
    return dict(stages=[s.role for s in stages],events=[list(x) for x in events],
                input_slots=2 if overlap else 1,hidden_slots=2 if overlap else 1)


def wide_arm(api,p,stamps,prefix,*,identity,env,overlap=False):
    """api = (wide76, eligibility, capacity.state, scratch.panels), pinned by the parent."""
    wide,eligible,state,panels = api
    shape = _shape(p)
    l,d,h,hk,f,v = shape
    check(type(overlap) is bool and all(env.get(k)==val for k,val in REQUIRED_ENV),'Stack environment')
    check(all(env.get(k,'0')=='0' for k in ('K2RT73_TAIL','K2RT73_W8_LIMIT','K2RT76_FFN',
          'K2RT73_DUO_KV','KUNLUN_HPC55_TRACE','KUNLUN_HPC54','KUNLUN_HPC54_WIDE',AUTO,EVO)),
          'incompatible owner overlays')
    wire = wide.from_program(p,*stamps,prefix)
    src = wire['source']
    g = wide.geometry(src,prefix)
    parts = wide.waves(prefix,src['m'])
    for (pos,m),event in zip(parts,g['waves'],strict=True):
        status = eligible((l,d,h,hk,f,512,src['m'],m,v),family='current',env=env,pos=pos)
        check(status['stack'] and not status['verified'] and
              (event['position'],event['m'],event['selection'],event['flash_request'])==
              (pos,m,0,flash_bytes(d,pos,m)),'Stack owner or Flash request drift')
    perf = state.study(panels,d,f,l,[(pos,m,0) for pos,m in parts])
    check(not perf['measured'] and perf['price'] is None and
          perf['calls']==sum(x['submissions'] for x in g['waves']),'wrong PP ledger')
    detail = dict(program=p.signature,edition=wire['edition'],plan=digest(wire),geometry=g,
                  pool=perf,env=env,mask=0,capture=0,schedule=_schedule(parts,overlap))
    # Each recursive slice overwrites Flash.workspace, while the shared pool may stay large.
    detail['workspace'] = [[pos,m,flash_bytes(d,pos+m-last,last),mark[5]] for
        (pos,m),event,mark in zip(parts,g['waves'],perf['marks'],strict=True)
        for last in (event['query_tiles'][-1],)]
    return _arm(identity,p.model_sha256,shape,parts,'pipeline' if overlap else 'wide76',detail,
                blocked='synchronous owner lacks overlap contract' if overlap else None)


def ffn_filter(eligibility,p,pos,m,selection,*,env,mode):
    """Actual single-row layers only, including LAST narrowing. Separate from wide ALL."""
    l,d,h,hk,f,v = _shape(p)
    check(type(mode) is int and mode in (1,2) and p.kv.edition=='short','independent FFN build')
    out = eligibility((l,d,h,hk,f,p.kv.capacity,p.kv.max_append,m,v),family='fast',env=env,
                      pos=pos,selection=selection)
    return dict(out,compile_ffn=mode,eligible=bool(out['ffn_layers']),dispatch=False,price_ns=None)


def full_arm(api,full,p,stamps,*,identity,env):
    """Preserve the original FULL75 partition as an independent control."""
    _,eligible,state,panels = api
    shape = _shape(p)
    l,d,h,hk,f,v = shape
    check(p.kv.edition=='short' and stamps[1][2]==2048 and
          all(env.get(k,'0')=='0' for k in ('K2RT73_TAIL','K2RT73_W8_LIMIT','K2RT76_FFN',
                                            'K2RT73_DUO_KV','KUNLUN_HPC55_TRACE')),'FULL75 only')
    src = full.physical_source(p,*stamps,64,capacity=512)
    wire = full.declaration(src)
    parts = tuple((i,64) for i in range(0,512,64))
    for pos,m in parts:
        status = eligible((l,d,h,hk,f,512,64,m,v),family='current',env=env,pos=pos)
        check(status['stack'] and not status['verified'],'ordinary FULL75 owner')
    perf = state.study(panels,d,f,l,[(pos,m,0) for pos,m in parts])
    detail = dict(program=p.signature,edition='short',plan=digest(wire),pool=perf,env=env,
                  mask=0,capture=0,schedule=_schedule(parts,False))
    return _arm(identity,p.model_sha256,shape,parts,'full75',detail)


def inventory(api,full,base,wide,stamps,*,profiles,owner_env,frontend_env,budget,batches=(512,)):
    """Form cold four-column comparisons from separately bound Compiler programs.
    profiles keys are community, main54, current, auto54, evo55 and (edition,width).
    Missing controls remain visible. A profile without a build is only a source proposal.
    """
    shape = _shape(base)
    check(vector(batches,1) and sum(batches)==512 and type(wide) is tuple,'512 ALL request')
    _,eligible,_,_ = api
    controls = dict.fromkeys(COLUMNS[:-1])
    for name in COLUMNS[:2]:
        if profiles.get(name):
            controls[name] = frontend(eligible,shape,batches,family=name,env=frontend_env[name],
                                      model=base.model_sha256,identity=profiles[name])
    if profiles.get('current'):
        controls['current'] = full_arm(api,full,base,stamps,identity=profiles['current'],env=owner_env)
    options = []
    for p in wide:
        check(_shape(p)==shape and p.model_sha256==base.model_sha256 and
              p.header_sha256==base.header_sha256 and p.layers==base.layers,'different source program')
        ident = profiles[p.kv.edition,p.kv.max_append]
        for overlap in (False,True):
            options.append(wide_arm(api,p,stamps,512,identity=ident,env=owner_env,overlap=overlap))
    for job in cold(base,batches,budget=budget):
        family = 'evo55' if job['mode']=='online' else job['mode']
        if profiles.get(family):
            options.append(resident(eligible,base,job,env=frontend_env[family],identity=profiles[family]))
    return controls,options
