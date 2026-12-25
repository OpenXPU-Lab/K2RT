# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from metadata import fixture
from review75 import declaration,canonical,sha,capture,ROOT,physical_source,save_private

def reject(fn,*args,**kwargs):
    try:fn(*args,**kwargs)
    except ValueError:return
    raise AssertionError("expected rejection")


def make_samples(src,binding,events):
    count=rows=rev=discarded=cuts=0
    samples=[]
    for e in [None]+events:
        if not e:rev=1
        elif e[0]==5:
            cuts+=1
            discarded=rows-e[2]
            rev+=1
        else:
            count+=1
            rows+=e[2]
            rev+=src['layers']+2
        layers=src['layers']
        c=count*layers
        samples.append([[*binding[:2],rev,rows-discarded],
                        [7*layers,7*layers,src['packed'],0,7*c,0,0,0],
                        [c,c,c,c,layers*rows,7*c],[c,c,1024*rows*layers,c,count,rows,cuts,discarded],
                        [0,(1<<23) if count else 0,0,1<<18 if count else 0],[7*c]+[0]*7])
    return samples

from compiler.kl1_header63 import header_guard
from compiler.kl1_model63 import program_from_roles


def synthetic(root,d=128,ff=6144,fault=''):
    data,size,_=fixture(d,ff)
    desc,fields=header_guard(lambda a,n:data[a:a+n],size,ROOT)
    prog=program_from_roles(desc,'1'*64,header_fields=fields,edition='short',capacity=512,max_append=64)
    src=physical_source(prog,[1,2,size,0,0,0,0],[1,3,2048,0,0,0,0],64,capacity=512)
    plan=declaration(src)
    def put(name,b):
        (root/name).write_bytes(b)
        return sha(b)
    ids=list(i%3 for i in range(512))
    if fault=='input':ids[-1]=-1
    ih=put('ids.i32',struct.pack('<512i',*ids))
    z=bytearray()
    for i in range(512):
        row=[-1.,0.,0.]
        row[(i+1)%3]=1.
        z.extend(struct.pack('<3f',*row))
    h=bytearray(b''.join(struct.pack('<f',i)*2048 for i in range(512)))
    if fault=='nan':struct.pack_into('<f',z,len(z)-4,float('nan'))
    if fault=='short':h=h[:-4]
    if fault=='long':z+=bytes(4)
    if fault=='early':struct.pack_into('<f',h,0,float('inf'))
    binding=[4,5,int('1'*16,16),*range(1,15)]
    ev=[[0,i,i,64,0,5+i//16,1,8192*64,1,1,64,1,8192*64,1,1+i//64] for i in range(0,512,64)]
    samples=make_samples(src,binding,[[0,i,64] for i in range(0,512,64)])
    for j,s in enumerate(samples):
        s[5]=[0]*8
        s[4][-1]=(2048//d)*64*((256 if j<=4 else 512)*4+8*d+32) if j else 0
    r=dict(v='full75',model='1'*64,input=ih,plan=plan,batches=8,heads=8,emitted=512,rows=512,
        revision=33,truncations=0,uploads=14,submissions=112,flash=16,binding=binding,events=ev,
        samples=samples,hidden_bytes=4194304,score_bytes=6144,paths=[0]*8,workspace=samples[-1][4].copy(),
        arena=[src['reserved'],src['reserved'],1],kv=[src['private'],16,16,1048576,16,8,512,0],
        roots=[4,4,7,0,0,0],closed=True)
    if fault=='split':r['v']='trace512'
    if fault=='tail':ev[-1][3]=58
    if fault=='miss':ev[-1][9]=0
    if fault=='last':ev[-1][4]=1
    if fault=='extra':ev.append(ev[-1])
    if fault=='post':ev[5][13]=0
    if fault=='root':r['roots'][4]=1
    if fault=='cut':r['truncations']=1
    if fault=='state':samples[4][3][1]-=1
    if fault=='head':r['heads']=7
    if fault=='open':r['closed']=False
    if fault=='weight':src['roles'][3][2]-=1
    if fault=='scope':plan['prefix']=506
    if fault=='dirty':plan['dirty']=1
    if fault=='missing':samples.pop()
    if fault=='warm':samples[0][1][4]=1
    if fault=='rebind':samples[-1][0][1]+=1
    if fault=='pool':r['workspace'][1]+=1
    if fault=='epoch':binding[2]=1
    if fault=='gen':binding[-1]=binding[-2]
    pins=dict(model='1'*64,input=ih,plan=sha(canonical(plan).encode()),contract='c'*64,
              identity='a'*64,receipt=put('receipt.json',canonical(r).encode()),
              hidden=put('hidden.f32',h),scores=put('scores.f32',z))
    if fault=='pin':pins['scores']='e'*64
    return put('positions.json',canonical(pins).encode())


def test():
    with TemporaryDirectory() as name:
        root=Path(name)
        for d,ff in [(64,5632),(128,6144)]:
            pin=synthetic(root,d,ff)
            r,selected=capture(root,pin,take=[0,63,64,255,256,400,505,506,510,511])
            assert r['summary']['targets']==r['summary']['top1_hits']==511
            assert r['standard']['top1_hits']==r['standard']['targets']==255
            assert r['index'][400]['local']==16 and r['index'][511]['target_index'] is None
            assert r['index'][506]['m']==64 and r['index'][511]['local']==63
            assert len(selected)==10 and r['stats']['samples']['log'][-1]['commits']==1
            assert r['stats']['samples']['log'][4]['logical_flash_request']==(5308416 if d==64 else 3178496)
            assert save_private(root/str(d),r,selected)==sha((root/str(d)/'index.json').read_bytes())
        for pos in [[-1],[512],[True],[255,255]]:reject(capture,root,pin,take=pos)
        faults=('input','nan','short','long','early','split','tail','miss','last','extra','post','root','cut',
                'state','head','open','weight','scope','dirty','missing','warm','rebind','pool','epoch','gen','pin')
        for fault in faults:reject(capture,root,synthetic(root,fault=fault))
    print('Synthetic full75: both geometries, 512 rows, 511/255 score subsets,',len(faults)+4,'rejections')


if __name__=='__main__':test()
