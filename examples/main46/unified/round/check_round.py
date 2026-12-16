# SPDX-License-Identifier: Apache-2.0
"""Offline audit for the fixed B and normal10 GDN30 capture pair.
Run with the W13 oracle and w5oracle on PYTHONPATH. Never changes eval results.
"""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
from r4_oracle import project

rd=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def verify(condition,label):
    if not condition: raise ValueError(label)
def quant(x):
    a=np.frombuffer(x,'<f4').reshape(-1,256)
    peak=a[np.arange(len(a)),np.argmax(abs(a),axis=1)]
    inv=np.divide(np.float32(-127),peak,out=np.zeros_like(peak),where=peak!=0)
    scaled=a*inv[:,None]
    q=np.rint(scaled).astype(np.int8)
    return q,np.divide(np.float32(1),inv,out=np.zeros_like(inv),where=inv!=0),scaled
def simd(x,folder,d,k,n):
    # Independently evaluate the SIMD8 source's split coefficient order.
    blocks=k//256
    q,gain,_=quant(x)
    w=np.fromfile(folder/(d+'w.bin'),'u1').reshape(n//32,blocks,8,32,32)
    h=np.fromfile(folder/(d+'h.bin'),'u1').reshape(n,blocks,16)
    dot=np.einsum('tbgkc,bgk->tcbg',w,q.reshape(blocks,8,32),dtype='i4',optimize=False).reshape(n,blocks,8)
    a,b,c=np.split(h[:,:,4:],3,axis=-1)
    sc=np.concatenate((a&63,(c&15)|((a>>6)<<4)),axis=2)
    mn=np.concatenate((b&63,(c>>4)|((b>>6)<<4)),axis=2)
    s=q.reshape(blocks,8,32).sum(axis=2,dtype='i4')
    hi=np.zeros((n,blocks),'f4')
    lo=hi.copy()
    minimum=hi.copy()
    for i in range(8):
        hi+=(dot[:,:,i]*(sc[:,:,i]&60)).astype('f4')
        lo+=(dot[:,:,i]*(sc[:,:,i]&3)).astype('f4')
        minimum+=(s[:,i]*mn[:,:,i]).astype('f4')
    exact=(dot*sc).sum(axis=2,dtype='i4')
    assert np.array_equal(hi+lo,exact.astype('f4'))
    fac=h[:,:,:4].copy().view('<f2').astype('f4')*gain[None,:,None]
    terms=fac[:,:,0]*(hi+lo)-fac[:,:,1]*minimum
    y=np.zeros(n,'f4')
    for t in terms.T: y+=t
    y[y==0]=0
    return y.tobytes(),int((abs(exact)>2**24).sum()),int((exact.astype('f4').astype('i4')!=exact).sum())
def diff(x,y):
    a,b=[np.frombuffer(v,'<f4').astype('f8') for v in (x,y)]
    return dict(neq=int(np.count_nonzero(a!=b)),rel=float(np.sqrt(np.sum((a-b)**2)/np.sum(b*b))),maximum=float(abs(a-b).max()))
def compare(tag,d,x):
    k,n=(2048,12288) if d=='f' else (4096,2048)
    orig=weights/tag
    y,large,rounded=simd(x,orig,d,k,n)
    pref='r4'+d
    result=project(x,(P/tag/(pref+'w.bin')).read_bytes(),(P/tag/(pref+'m_normal10.bin')).read_bytes(),k,n,layout='normal10')
    q,gain,_=quant(x)
    assert result['q'][:k*2]==np.pad(q.reshape(-1,32),((0,0),(0,32))).tobytes()
    assert result['gain']==gain.tobytes().ljust(64,b'\0')
    assert result['sums']==np.repeat(q.reshape(-1,32).sum(axis=1).astype('f4'),32).tobytes()
    assert y==result['y']
    return y,dict(tag=tag,side=d,k=k,n=n,above_24=large,rounded=rounded,
                  ggml=diff(y,(cpu/tag/('cpu-qkvz.bin' if d=='f' else 'cpu-y.bin')).read_bytes()))

def calc(x,folder,d,k,n):
    blocks=k//256
    q,gain,_=quant(x)
    w=np.fromfile(folder/(d+'w.bin'),'u1').reshape(n//32,blocks,8,8,4,32)
    h=np.fromfile(folder/(d+'h.bin'),'u1').reshape(n,blocks,16)
    a,b,c=np.split(h[:,:,4:],3,axis=-1)
    sc=np.concatenate((a&63,(c&15)|((a>>6)<<4)),axis=2)
    mn=np.concatenate((b&63,(c>>4)|((b>>6)<<4)),axis=2)
    dots=np.einsum('tbglkc,bglk->tcbgl',w,q.reshape(blocks,8,8,4),dtype='i4',optimize=False).reshape(n,blocks,8,8)
    dot=(dots*sc[:,:,:,None]).sum(axis=2,dtype='i4').astype('f4')
    s=q.reshape(blocks,8,32).sum(axis=2,dtype='i4')
    corr=(s*mn).sum(axis=2,dtype='i4').astype('f4')
    fac=h[:,:,:4].copy().view('<f2').astype('f4')*gain[None,:,None]
    acc=np.zeros((n,8),'f4')
    m=np.zeros(n,'f4')
    nonfused=m.copy()
    for t in range(blocks):
        acc[:]=acc+dot[:,t].astype('f8')*fac[:,t,0,None]
        m[:]=m-corr[:,t].astype('f8')*fac[:,t,1]
        nonfused-=corr[:,t]*fac[:,t,1]
    for stride in (4,2,1):
        acc=acc[:,:stride]+acc[:,stride:]
    return [(acc[:,0]+off).tobytes() for off in (m,nonfused)]

f=np.float32
def sig(x):
    d=np.abs(x)
    m=d>=87
    d=np.where(m,f(0),d)
    n=(f(12582912)+d*f(1.4426950408889634))-f(12582912)
    t=(n*f(0.693145751953125)-d)+n*f(1.428606765330187e-6)
    p=f(1/40320)
    for k in (5040,720,120,24,6,2,1,1):
        p=p*t+f(1/k)
    e=np.where(m,f(0),np.ldexp(p,-n.astype('i4')))
    v=1+e
    a=(np.uint32(0x7ef311c3)-v.view('u4')).view('f4')
    for _ in range(4): a*=2-v*a
    return np.where(x<0,e*a,a)
def norm(x,eps):
    lane=np.zeros((len(x),8),'f4')
    for r in range(0,128,8): lane+=x[:,r:r+8]*x[:,r:r+8]
    for h in (4,2,1): lane=lane[:,:h]+lane[:,h:]
    a=lane*f(1/128)+f(eps)
    g=(np.uint32(0x5f375a86)-(a.view('u4')>>1)).view('f4')
    for _ in range(4): g*=f(1.5)-((f(.5)*a)*g)*g
    return x*g
def row(tag,front):
    def buf(role):return np.fromfile(F/tag/(role+'.bin'),'<f4')
    raw=np.zeros(2048,'f4')
    r=buf('r').reshape(-1,3)[:2048]
    t=buf('taps').reshape(-1,4)[:2048]
    for i,v in enumerate([*r.T,front[:2048]]): raw+=v*t[:,i]
    q=norm((raw*sig(raw)).reshape(16,128),1e-6/128)*f(128**-.5)
    s=buf('next-s').reshape(32,128,128)
    p=np.zeros((32,128,32),'f4')
    for i in range(0,128,32):
        p+=s[:,:,i:i+32]*np.tile(q[:,None,i:i+32],(2,1,1))
    for h in (16,8,4):p=p[:,:,:h]+p[:,:,h:]
    core=((p[:,:,0]+p[:,:,1])+(p[:,:,2]+p[:,:,3]))*f(128**-.5)
    mid=(norm(core,1e-6)*buf('norm'))*sig(front[8192:].reshape(32,128))
    return mid.tobytes()
def describe(v,i):
    q,g,s=quant(v)
    a=np.frombuffer(v,'<f4').reshape(-1,256)
    b=i//256
    peak=float(a[b,abs(a[b]).argmax()])
    return dict(mid=float(a.flat[i]),peak=peak,scaled=float(s.flat[i]),q=int(q.flat[i]),gain=float(g[b]),
                single_round=int(round(float(a.flat[i])*float(f(-127/peak)))))

def back(tag,kind,mid):
    folder=weights/tag
    load=lambda name,t:np.fromfile(folder/(name+'.bin'),t)
    if kind=='Q5_K':
        return compare(tag,'b',mid)[0]
    if kind=='IQ4_XS':
        q,gain,_=quant(mid)
        w=load('w1','i1').reshape(64,16,8,32,32)
        sc=load('s1','i1').reshape(64,16,8,32)
        d=load('d1','<f4').reshape(64,16,32)
        p=np.einsum('tbgkc,bgk->tbgc',w,q.reshape(16,8,32),dtype='i4',optimize=False)
        terms=(d*gain[None,:,None])*(p*sc).sum(axis=2,dtype='i4').astype('f4')
        y=np.zeros((64,32),'f4')
        for t in range(16):y+=terms[:,t]
    elif kind=='Q6_K':
        x=np.frombuffer(mid,'<f4').reshape(16,256)
        peak=np.max(abs(x),axis=1)
        gain=np.repeat(peak/f(127),16)
        v=x*np.divide(f(127),peak,out=np.zeros_like(peak),where=peak!=0)[:,None]
        q=np.trunc(v+np.copysign(f(.5),v)).clip(-127,127).astype('i1')
        w=load('w','i1').reshape(64,256,16,32)
        p=np.einsum('tgkc,gk->tgc',w,q.reshape(256,16),dtype='i4',optimize=False)
        t=(p.astype('f4')*gain[None,:,None])*load('scale','<f4').reshape(64,256,32)
        while t.shape[1]>1:
            l,r=np.split(t,2,axis=1)
            t=l+r
        y=t[:,0]
    else:raise ValueError(kind)
    y[y==0]=0
    return y.tobytes()
def audit(a):
    global F,P,weights,cpu
    if not __debug__: raise ValueError("requires runtime checks")
    F,P,weights,cpu=a.first,a.sparse,a.packed,a.cpu or a.first
    pins=rd(a.pins)
    verify(pins==rd(a.other_pins) and len(pins)==31,"different capture pair")
    out=dict(scope="same captured states, conditional readout only",layers=[],failed=[],projection_words=0,
             readout_words=0,simd8_normal10_unequal=0,ggml_lane_model_unequal=0,split_min_unequal=0)
    for file,digest in ((a.expected,"2bfbf290d249017f969e4d01dd38c9f01a25e8f9c53400683fd0d47cf4777b94"),
                        (P/"manifest.json","fbd9024c560e2c6715d0dc9646cc404797c521857d6a8e28431ac1dd13281c58")):
        verify(sha(file)==digest,"manifest mismatch")
    for path,manifest in ((weights,a.expected),(P,P/"manifest.json")):
        for c in rd(manifest)["layers"]:
            for role,desc in c["planes"].items():
                file=path/f"l{c['layer']:02d}"/(role+".bin")
                verify(file.stat().st_size==desc["bytes"] and sha(file)==desc["sha256"],str(file))
    report=rd(F/"report.json")
    verify(report["layers"]==rd(a.second/"report.json")["layers"],"layer metrics mismatch")
    verify([c["layer"] for c in report["layers"]]==[i for i in range(40) if i%4!=3],"GDN inventory")
    for c in report["layers"]:
        tag=f"l{c['layer']:02d}"
        for folder in (F,a.second):
            raw=struct.pack("<8s5I",b"GDN46E1",c["layer"],1,2048,24576,524288)
            for role in ("x","r","s","y","next-r","next-s"):
                raw+=(folder/tag/(role+".bin")).read_bytes()
            verify(hashlib.sha256(raw).hexdigest()==pins[tag+".gdn"]==c["capture_sha256"],tag+" capture")
        for role,metrics in c["metrics"].items():
            verify(sha(cpu/tag/("cpu-"+role+".bin"))==metrics["reference_sha256"],tag+" GGML")
            want=metrics["max_abs"]<=3e-4 and metrics["rel_l2"]<=1e-4
            verify(metrics["passed"]==want,"gate mismatch")
            if not want:out["failed"].append([tag,role])
        item=dict(layer=c["layer"],projections=[])
        for side,kind in (("f",c["front"]),("b",c["out"])):
            if kind!="Q5_K":continue
            x=(F/tag/"x.bin" if side=="f" else cpu/tag/"cpu-mid.bin").read_bytes()
            y,record=compare(tag,side,x)
            item["projections"].append(record)
            orig=(cpu/tag/("cpu-qkvz.bin" if side=="f" else "cpu-y.bin")).read_bytes()
            fused,split=calc(x,weights/tag,side,record["k"],record["n"])
            verify(fused==orig,tag+" AVX2 order")
            out["split_min_unequal"]+=int(np.count_nonzero(np.frombuffer(split,"<u4")!=np.frombuffer(orig,"<u4")))
            out["projection_words"]+=record["n"]
            if side=="f":
                verify(y[:32768]==np.fromfile(F/tag/"next-r.bin","<f4").reshape(-1,3)[:,2].tobytes(),tag+" history")
                mid=row(tag,np.frombuffer(y,"<f4"))
                dev=(F/tag/"y.bin").read_bytes()
                verify(back(tag,c["out"],mid)==dev,tag+" conditional readout")
                out["readout_words"]+=2048
                if tag in ("l08","l17"):
                    i=1628 if tag=="l08" else 2211
                    v=(cpu/tag/"cpu-mid.bin").read_bytes()
                    q,gain,_=quant(mid)
                    base=quant(v)[0]
                    verify(np.flatnonzero(q!=base).tolist()==[i],"expected single boundary")
                    changed=np.frombuffer(mid,"<f4").copy()
                    changed[i]=f(base.flat[i])*gain[i//256]
                    q1,g1,_=quant(changed.tobytes())
                    verify(q1.tobytes()==base.tobytes() and gain.tobytes()==g1.tobytes(),"intervention")
                    corrected=back(tag,c["out"],changed.tobytes())
                    item["boundary"]=dict(index=i,cpu=describe(v,i),reconstructed=describe(mid,i),
                        original_rel=c["metrics"]["y"]["rel_l2"],original_max=c["metrics"]["y"]["max_abs"],
                        counterfactual_to_cpu=diff(corrected,(cpu/tag/"cpu-y.bin").read_bytes()))
        out["layers"].append(item)
    verify(out["projection_words"]==204800 and out["readout_words"]==28672,"coverage")
    verify(out["failed"]==[["l08","y"],["l17","y"]],"unexpected failure set")
    return out
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","pins","other_pins","expected","packed","sparse"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--cpu",type=Path)
    print(json.dumps(audit(cli.parse_args()),indent=2,allow_nan=False))
