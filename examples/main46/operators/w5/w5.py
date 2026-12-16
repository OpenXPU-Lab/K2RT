# SPDX-License-Identifier: Apache-2.0
"""Native17 view-only GDN projections. No allocation, transfer or wait."""
from hashlib import sha256
import json
from pathlib import Path

SIZES = dict(x=8192,qkvz=49152,ba=256,mid=16384,y=8192,
             fw=25165824,fh=1572864,baw=262144,bw=8388608,bh=524288,
             fq=65536,faux=320,fp=3145728,bq=131072,baux=576,bp=1048576)
WEIGHTS = ('fw','fh','baw','bw','bh')
SYMBOLS = dict(w5enc='k2rt46_w8_q5_encode_m1',w5mac='k2rt46_w8_q5_partial_m1',
               w5fold='k2rt46_w8_q5_fold_m1',d46ba='k2rt46_bf16_beta_alpha_m1')
FRONT = tuple(SYMBOLS)
BACK = FRONT[:3]
ROLES = FRONT + BACK
IMAGES = FRONT
ARGS = (('x','fq','faux',2048,12288),
        ('fp','fw','fq',2048,12288),
        ('fp','fh','faux','qkvz',2048,12288),
        ('baw','x','ba',2048,64),
        ('mid','bq','baux',4096,2048),
        ('bp','bw','bq',4096,2048),
        ('bp','bh','baux','y',4096,2048))


def grid(role):
    if role not in ROLES:
        raise ValueError('unknown projection')
    return ('sdnn',4,8) if role=='w5mac' else ('cl',4,16)


def validate(views,caps,pd=0,roles=range(7)):
    from compiler.v04.commands import View,check_view
    if type(pd) is not int or pd not in (0,1):
        raise ValueError('PD')
    spans = []
    names = dict.fromkeys(a for role in roles for a in ARGS[role] if isinstance(a,str))
    for name in names:
        v = views.get(name)
        if not isinstance(v,View) or v.owner != pd or v.size != SIZES[name]:
            raise ValueError('invalid view '+name)
        if any(type(x) is not int for x in (v.owner,v.allocation,v.offset,v.size)):
            raise ValueError('noninteger view '+name)
        check_view(v,caps,alignment=256)
        spans.append((v.allocation,v.offset,v.offset+v.size,name))
    spans.sort()
    for a,b in zip(spans,spans[1:]):
        if a[0] == b[0] and a[2] > b[1]:
            raise ValueError('overlap '+a[3]+' '+b[3])


def _launch(index,views,caps,pd):
    role=ROLES[index]
    from compiler.v04.commands import BUFFER,U32,Kernel,Launch,Signature,check_launch
    engine,clusters,cores=grid(role)
    keys=ARGS[index]
    scalar=tuple(k for k in keys if type(k) is int)
    def spans(actual):
        if actual != scalar:
            raise ValueError('shape drift '+role)
        return tuple(SIZES[k] for k in keys if isinstance(k,str))
    kernel=Kernel(Signature('dense',(),(role,)), SYMBOLS[role],
                  tuple(U32 if type(k) is int else BUFFER for k in keys),
                  clusters,cores,frozenset({'kl1.'+engine}),spans,pointer_alignment=256)
    op=Launch(pd,kernel,tuple(k if type(k) is int else views[k] for k in keys))
    check_launch(op,kernel,caps)
    return op


def front(views,caps,pd=0):
    validate(views,caps,pd,range(4))
    return tuple(_launch(r,views,caps,pd) for r in range(4))


def back(views,caps,pd=0):
    validate(views,caps,pd,range(4,7))
    return tuple(_launch(r,views,caps,pd) for r in range(4,7))


def check_assets(folder,expected_sha):
    root=Path(folder)
    def read(name,pin):
        data=(root/name).read_bytes()
        if sha256(data).hexdigest()!=pin:
            raise ValueError('identity '+name)
        return data
    d=json.loads(read('design.json',expected_sha))
    if d['schema']!='k2rt.dense46.w5.v1' or d['sizes']!=SIZES or set(d['images'])!=set(IMAGES):
        raise ValueError('scope')
    for role in IMAGES:
        m=d['images'][role]
        if (m['engine'],m['clusters'],m['cores'])!=grid(role) or m['symbol']!=SYMBOLS[role] or m['pc']!=0:
            raise ValueError('binding '+role)
        raw=read(role+'.bin',m['loader_sha256'])
        elf=read(role+'.elf',m['elf_sha256'])
        n=m['raw_bytes']
        if (not elf.startswith(b'\x7fELF') or len(raw)!=m['loader_bytes'] or
            not 0<n<=len(raw)<=16384 or len(raw)%64 or any(raw[n:]) or
            sha256(raw[:n]).hexdigest()!=m['raw_sha256']):
            raise ValueError('image '+role)
    for name in WEIGHTS:
        if len(read(name+'.bin',d['weights'][name]['sha256']))!=SIZES[name]:
            raise ValueError('weight '+name)
    return d
