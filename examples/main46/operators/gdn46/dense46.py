# SPDX-License-Identifier: Apache-2.0
"""Native17 view-only GDN projections. No allocation, transfer or wait."""
from hashlib import sha256
import json
from pathlib import Path

SIZES = dict(x=8192, qkvz=49152, ba=256, mid=16384, y=8192,
             low=12582912, meta=3538944, baw=262144, w=8388608, scale=2097152,
             q=9216, sums=8192, gain=64, aq=262144, asc=1024)
WEIGHTS = ('low','meta','baw','w','scale')
SYMBOLS = dict(d46enc='k2rt46_encode_f32_q8k_w13_ew_m1',
               d46ew='k2rt44_q4k_affine_ew_w13_m1',
               d46ba='k2rt46_bf16_beta_alpha_m1',
               d46quant='_Z8q6_quantPaPfPKvii',
               d46out='_Z9q6_onchipPfPKaS1_iiPKfS3_')
ARGS = dict(d46enc=('x','q','sums','gain'),
            d46ew=('qkvz','low','q','meta','sums','gain'),
            d46ba=('baw','x','ba',2048,64),
            d46quant=('aq','asc','mid',4096,0),
            d46out=('y','w','aq',4096,2048,'scale','asc'))
FRONT = ('d46enc','d46ew','d46ba')
BACK = ('d46quant','d46out')
ROLES = FRONT + BACK


def grid(role):
    if role not in ROLES:
        raise ValueError('unknown projection')
    return ('sdnn',4,8) if role in ('d46ew','d46out') else ('cl',4,16)


def validate(views,caps,pd=0,roles=ROLES):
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


def _launch(role,views,caps,pd):
    from compiler.v04.commands import BUFFER,U32,Kernel,Launch,Signature,check_launch
    engine,clusters,cores=grid(role)
    keys=ARGS[role]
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
    validate(views,caps,pd,FRONT)
    return tuple(_launch(r,views,caps,pd) for r in FRONT)


def back(views,caps,pd=0):
    validate(views,caps,pd,BACK)
    return tuple(_launch(r,views,caps,pd) for r in BACK)


def check_assets(folder,expected_sha):
    root=Path(folder)
    def read(name,pin):
        data=(root/name).read_bytes()
        if sha256(data).hexdigest()!=pin:
            raise ValueError('identity '+name)
        return data
    d=json.loads(read('design.json',expected_sha))
    if d['schema']!='k2rt.dense46.l0.v1' or d['sizes']!=SIZES or set(d['images'])!=set(ROLES):
        raise ValueError('scope')
    for role in ROLES:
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
