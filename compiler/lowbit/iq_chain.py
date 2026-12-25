# SPDX-License-Identifier: Apache-2.0
"""Original Native17 two-projection IQ component with a slot-wise SwiGLU.

Use the parent-authenticated tensor and activation records for one callback.
A chunk and its scalar tail retain the input (row, rank) order. Emitting a
stream does not bind memory, register a kernel or grant launch permission.
"""
from collections import defaultdict
from hashlib import sha256
from math import isfinite, fsum
import re
import struct

from compiler.ir.commands import View, BUFFER, U32, Signature, Kernel, Operation, Launch, Wait, lower
from compiler.kl1_iq_program import ROM, SHAPES as DIMS
from compiler.portfolio import check, digest, pin
from .formats import FORMATS as layouts

FORMATS = {f: (layouts[f].type_id, layouts[f].block_bytes) for f in ROM}
OUT = tuple(s+r for s in DIMS for r in ('q','da','status','w','p','y')) + ('h',)


def scope(tensors,limit):
    check(type(limit) is int and limit > 0, 'file extent')
    layer = count = None
    spans, formats = [], []
    for key,t in zip(('gate','up','down'),tensors,strict=True):
        match=re.fullmatch(r'blk\.(0|[1-9][0-9]*)\.ffn_'+key+r'_exps\.weight',t['name'])
        check(match and t['format'] in FORMATS,'expert tensor')
        l=int(match[1]);kind,block=FORMATS[t['format']]
        k,n,e=t['shape']
        check(all(type(z) is int for z in (k,n,e,t['type_id'],t['block'],t['block_bytes'],
                                           t['size'],t['expert_stride_bytes'],t['offset'])), 'tensor fields')
        if layer is None:layer,count=l,e
        check(layer==l and e==count and 8<=e<=2**31-1 and (k,n)==((512,2048) if key=='down' else (2048,512)),'geometry')
        stride=k*n//256*block
        check((t['type_id'],t['block'],t['block_bytes'],t['size'],t['expert_stride_bytes'])==
                (kind,256,block,e*stride,stride),'layout')
        lo=t['offset'];hi=lo+t['size']
        check(0<=lo<hi<=limit and all(a>=hi or lo>=b for a,b in spans),'alias')
        spans.append((lo,hi));formats.append(t['format'])
    check(formats[0]==formats[1],'mixed GU')
    return layer,count,formats[0],formats[2]


def plan(ids,coeff,x,count,widths=(8,4)):
    check(type(count) is int and 8 <= count <= 2**31-1, 'expert count')
    check(widths in ((8,4),(8,),(4,)) and all(type(w) is int for w in widths), 'widths')
    rows=len(ids)//32
    check(rows and len(ids)==len(coeff)==32*rows and len(x)==8192*rows,'callback')
    live = defaultdict(list)
    seen = set()
    for i,(route,weights) in enumerate(zip(struct.iter_unpack('<8i',ids),struct.iter_unpack('<8f',coeff),strict=True)):
        check(len(set(route))==8 and min(route)>=0 and max(route)<count,'ids')
        check(all(isfinite(w) and w>=0 for w in weights) and abs(fsum(weights)-1)<=2**-19,'coeff')
        row=x[8192*i:8192*(i+1)]
        check(row not in seen,'repeated row')
        seen.add(row)
        valid=all(not (b&0x7fffffff) or 0x2b800000<=b&0x7fffffff<=0x5f800000 for b, in struct.iter_unpack('<I',row))
        if valid:
            for rank,e in enumerate(route):
                if weights[rank]>0:live[e].append((i,rank))
    # Preserve first-expert order. Slice each selected run exactly once.
    chunks, claimed = [], set()
    for e, items in live.items():
        start = 0
        for width in widths:
            while start + width <= len(items):
                points = items[start:start+width]
                start += width
                chunks.append((e, points))
                claimed.update(points)
    tail=[(i,r) for i in range(rows) for r in range(8) if (i,r) not in claimed]
    check(sum(len(v) for _,v in chunks)+len(tail)==8*rows,'partition')
    return chunks,tail


def select(ids,coeff,x,count,expert,points):
    chunks,_=plan(ids,coeff,x,count,(len(points),))
    check((expert,points) in chunks,'route')
    return b''.join(x[i*8192:(i+1)*8192] for i,r in points)


def layout(m,formats):
    check(type(m) is int and m in (4,8) and len(formats)==2 and
          all(f in FORMATS for f in formats), 'component shape')
    sizes=dict(x=m*8192,coef=64,h=16384)
    for (s,(k,n)),fmt in zip(DIMS.items(),formats,strict=True):
        for name,z in dict(raw=k*n//256*FORMATS[fmt][1],rom=ROM[fmt],q=m*k*32,da=m*256,
          status=m*256,w=k*n,p=m*k*n//4,y=32768 if s=='g' else m*n*4).items():sizes[s+name]=z
    return sizes


def schedule(mode,m):
    a,b=6*m+3,4*m+5
    if mode=='precision':return [('A',a),('B.gu',m+2),('B.middle',2*m+3),('B.down',m),('B',b)]
    check(mode=='paired','mode')
    return [(key,a if key=='A' else b) for key in 'ABABBABAAB']


def estimate(mode,m,formats):
    sizes = layout(m, formats)
    mix = len(set(formats)) == 2
    images=3+1+2*(1+int(mix))
    code=5760+2560+(3328 if m==4 else 4096)+3072+sum(
        {'IQ2_S':3648+7552,'IQ3_XXS':3264+7744}[fmt] for fmt in set(formats))
    base=sum(sizes.values())+512*len(sizes)
    stages=schedule(mode,m)
    resets=2 if mode=='precision' else 9
    extra=resets*sum(sizes[k]+512 for k in OUT)
    calls=sum(n for _,n in stages)
    return dict(reads=(1+len(stages))*len(sizes)+resets*len(OUT),data=base,code=code,
       peak_4k=sum((z+4607)//4096*4096 for z in sizes.values())+images*16384,
       counters=dict(h2d_bytes=base+extra,d2h_bytes=base*(1+len(stages))+extra,copy_bytes=0,
        allocations=images+len(sizes),releases=0,bindings=images,code_h2d_bytes=code,code_d2h_bytes=code,
        launch_attempts=calls,launches=calls,waits=len(stages)))


def emit(m,formats,desc,full,pd=0):
    """full maps names to disjoint guarded K2RT Views. Commands have only a terminal fence."""
    sizes=layout(m,formats)
    check(type(pd) is int and pd in (0,1) and set(full)==set(sizes),'scope')
    caps={}
    for key,v in full.items():
        check(v.size==sizes[key]+512 and v.offset==0 and v.owner==pd and (pd,v.allocation) not in caps,'banks')
        caps[pd,v.allocation]=v.size
    registry, dispatch = {}, {}
    def view(name,i=0,pitch=None,span=None):
        v=full[name];pitch=pitch or sizes[name];span=span or pitch
        check(i>=0 and 0<span<=sizes[name]-i*pitch,'row')
        return View(pd,v.allocation,256+i*pitch,span)
    def op(role,views,scalars):
        image=desc[role]
        sig=Signature('moe',scalars,(role,))
        def spans(actual):
            check(actual==scalars,'scalar')
            return tuple(v.size for v in views)
        kernel=Kernel(sig,image['symbol'],(BUFFER,)*len(views)+(U32,)*len(scalars),4,image['cores'],
          frozenset({'kl1.'+image['engine']}),spans,pointer_alignment=256)
        registry.setdefault(role,kernel)
        dispatch.setdefault(sig,kernel)
        return Operation(pd,sig,views+scalars)
    def project(side,fmt,wide):
        k,n=DIMS[side];src='x' if side=='g' else 'h'
        def arg(name,*args):return view(side+name,*args)
        prep=[op('enc',(view(src,i,k*4),arg('q',i,k*32),arg('da',i,256),arg('status',i,256,64)),(k,1))
              for i in range(m)]
        prep.append(op('dec'+fmt,(arg('raw'),arg('rom'),arg('w')),(k,n)))
        if wide:prep.append(op('wide',(arg('q'),arg('w'),arg('p')),(k,n)))
        else:
            prep.extend(op('sdnn',(arg('q',i,k*32),arg('w'),arg('p',i,k*n//4)),(k,n)) for i in range(m))
        tail=[op('fold'+fmt,(arg('raw'),arg('p',i,k*n//4),arg('da',i,256),arg('y',i,n*4)),(k,n)) for i in range(m)]
        return prep,tail
    arms={}
    for label in ('A','B'):
        gu,fold=project('g',formats[0],label=='B')
        down,end=project('d',formats[1],label=='B')
        mid=fold+[op('combine',(view('gy'),view('coef'),view('h')),(0,))]+down
        arms[label]=gu+mid+end
        if label=='B':arms.update({'B.gu':gu,'B.middle':mid,'B.down':end})
    check(set(registry)==set(desc) and len({d['symbol'] for d in desc.values()})==len(desc),'binding')
    cmds={}
    for name,n in schedule('precision',m):
        cmd=lower(arms[name],list(dispatch.values()),caps,{pd:{'kl1.cl','kl1.sdnn'}})
        check(len(cmd)==n+1 and cmd[-1]==Wait(pd) and all(isinstance(x,Launch) for x in cmd[:-1]),'stream')
        cmds[name]=cmd
    check(cmds['B'][:-1]==sum((cmds['B.'+key][:-1] for key in ('gu','middle','down')),()),'fence')
    return registry,cmds


def sha(b):
    return sha256(b).hexdigest()


def emit_chain(study,recipe,*,model,ref,desc,full,code,pack_sha,runtime_sha):
    """Use verified setup() outputs, the attested model SHA and the caller's borrowed views."""
    p=study.region
    check(study.kind=='chain' and recipe in study.recipes and p.sample=='callback','chain only')
    check(pin(model) and p.model==digest(['iq57-model',model]) and p.rows==ref['m']
          and list(p.formats)==ref['formats'] and len(ref['points'])==len({i for i,_ in ref['points']})==p.rows
          and p.routing==digest(['route',[ref['ledger'],ref['event'],ref['points'],ref['step']]])
          and p.activation==digest(['activation',ref['blobs']['x'][1]])
          and p.oracle==digest(['oracle',ref['blobs']['dy'][1]])
          and p.weight==tuple(digest(['w',t]) for t in (ref['slices'][:2],ref['slices'][2:])), 'operands')
    check(pin(pack_sha) and pin(runtime_sha) and study.artifact==digest(['Native17-IQ',desc,pack_sha,runtime_sha])
          and set(desc)==set(code) and desc['wide']['symbol']==f'k2rt_iq56_m{p.rows}'
          and desc['combine']['symbol']=='k2rt_hpc_moe_combine','bindings')
    for name,t in desc.items():
        b=code[name]
        sdnn=name in ('wide','sdnn')
        check((t['pc'],t['clusters'],t['cores'],t['engine'])==(0,4,1 if sdnn else 16,'sdnn' if sdnn else 'cl')
              and type(b) is bytes and 0<t['raw_bytes']<=len(b)==t['loader_bytes']<=16384
              and not any(b[t['raw_bytes']:]) and sha(b)==t['loader_sha256']
              and sha(b[:t['raw_bytes']])==t['raw_sha256'],'code')
    bindings,streams=emit(p.rows,list(p.formats),desc,full,pd=0)
    i=study.recipes.index(recipe)
    commands=streams['AB'[i]]
    check(len(commands)==sum(study.geometry[i][2:]),'stream')
    return bindings,commands
