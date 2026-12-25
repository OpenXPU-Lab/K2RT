# SPDX-License-Identifier: Apache-2.0
"""No device. Real Compiler with a metadata-only GGUF and synthetic observations."""
from copy import deepcopy
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from metadata import fixture
from model_geometry import from_program,waves,geometry,canonical,sha,ROOT
from review_wide import capture,review,save_private

from compiler.kl1_header63 import header_guard
from compiler.kl1_model63 import program_from_roles


def sample(root,d,ff,edition,length,m):
    b,n,_=fixture(d,ff)
    desc,h=header_guard(lambda a,k:b[a:a+k],n,ROOT)
    prog=program_from_roles(desc,'1'*64,header_fields=h,edition=edition,capacity=max(length,512),max_append=m)
    p=from_program(prog,[1,2,n,0,0,0,0],[1,3,4*length,0,0,0,0],length)
    s=p['source']
    def put(name,b):
        (root/name).write_bytes(b)
        return sha(b)
    ih=put('ids.i32',b''.join(struct.pack('<i',i%3) for i in range(length)))
    zh=put('scores.f32',b''.join(struct.pack('<3f',*[float(j==(i+1)%3) for j in range(3)]) for i in range(length)))
    hh=put('hidden.f32',b''.join(struct.pack('<f',i)*2048 for i in range(length)))
    ev=[]
    out=[]
    seq=[m]*(length//m)
    if length%m:seq.append(length%m)
    at=c=bcount=0
    for j,rows in enumerate([0]+seq):
        if rows:
            ev.append([0,at,at,rows,0,1+4*j,1,8192*rows,1,1,rows,1,8192*rows,1,j])
            at+=rows
            c+=2 if rows==129 else 1
            bcount+=(2 if rows==129 else 1)*(1+(at>512))
        out.append([[4,5,1+4*j,at],[14,14,s['packed'],0,14*j,0,0,0],
            [2*j,2*j,2*c,2*bcount,at*2,8*c+6*bcount],[2*j,2*j,2048*at,2*j,j,at,0,0],
            [0,8388608 if j else 0,0,0],[0]*8])
    k=len(seq)
    r=dict(v='wide76',model='1'*64,input=ih,plan=p,batches=k,heads=k,emitted=length,rows=length,
        revision=1+4*k,truncations=0,uploads=14,submissions=14*k,flash=2*k,
        binding=[4,5,int('1'*16,16),*range(1,15)],events=ev,samples=out,hidden_bytes=8192*length,
        score_bytes=12*length,paths=[0]*8,workspace=out[-1][4].copy(),arena=[s['reserved'],s['reserved'],1],
        kv=[s['private'],2*k,2*k,2048*length,2*k,k,length,0],roots=[4,4,7,0,0,0],closed=True)
    pins=dict(model=r['model'],input=ih,hidden=hh,scores=zh,plan=sha(canonical(p).encode()),
              receipt=put('receipt.json',canonical(r).encode()),contract='2'*64,identity='3'*64)
    pin=put('positions.json',canonical(pins).encode())
    return r,pins,pin


def reject(f):
    try:f()
    except ValueError:return 1
    raise AssertionError('unexpected acceptance')


def main():
    bad=ok=0
    for p,m in [(512,64),(512,130),(129,128),(128,129),(True,128),(511,129),(512,129.0)]:
        bad+=reject(lambda:waves(p,m))


    # A fabricated receipt must fail even with a freshly computed plan pin.
    with TemporaryDirectory() as folder:
        r,pins,_=sample(Path(folder),64,5632,'long',1024,129)
        for key,value in [('capacity',512),('capacity',768),('edition','short')]:
            copy=deepcopy(r)
            copy['plan'][key]=value
            bad+=reject(lambda:review(copy,pins|dict(plan=sha(canonical(copy['plan']).encode()))))
        for i in range(4,9):
            copy=deepcopy(r)
            flash=copy['samples'][i][2]
            flash[3]=flash[2]
            flash[5]=7*flash[2]
            bad+=reject(lambda:review(copy,pins))

    for edition in ('long','short'):
        for d,ff in ((128,6144),(64,5632)):
            for m in (128,129):
                for p in (m,512):
                    with TemporaryDirectory() as folder:
                        root=Path(folder)
                        r,pins,pin=sample(root,d,ff,edition,p,m)
                        report,rows=capture(root,pin,take=[0,p-1])
                        save_private(root/'index',report,rows)
                        assert report['index'][-1]['target_index'] is None
                        assert report['summary']['top1_hits']==p-1
                        assert report['index'][-1]['head_rows']==(m if p==m else 512-3*m)
                        if p==512:assert report['standard']['top1_hits']==255
                        else:assert report['standard'] is None
                        if m==129:assert report['index'][128]['query_rows']==1
                        g=geometry(r['plan']['source'],p)
                        if d==64 and p==512:
                            assert g['max_request']==10616832
                            assert next(w['position'] for w in g['waves'] if w['flash_request']>8388608)==(129 if m==129 else 256)
                        ok+=1
                        for path in [('heads',),('revision',),('closed',),('uploads',),('paths',1),('binding',3),
                                     ('binding',2),('arena',0),('events',-1,3),('events',-1,13),('samples',-1,0,2),
                                     ('samples',-1,1,4),('samples',-1,2,2),('samples',-1,2,3),('samples',-1,2,5),
                                     ('samples',-1,3,2),('samples',0,5,4),('kv',2),('roots',4),
                                     ('plan','source','roles',0,2),('plan','source','private'),('plan','selection')]:
                            copy=deepcopy(r)
                            part=copy
                            for k in path[:-1]:part=part[k]
                            part[path[-1]]+=1
                            bad+=reject(lambda:review(copy,pins))
                        bad+=reject(lambda:capture(root,pin,take=[1,1]))
                        bad+=reject(lambda:capture(root,pin,take=[p]))
                        with (root/'scores.f32').open('ab') as f:f.write(b'\0')
                        bad+=reject(lambda:capture(root,pin))
    print('PASS wide Compiler and all-row host fixtures',ok,'refused',bad)


if __name__=='__main__':main()
