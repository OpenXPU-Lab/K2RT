# SPDX-License-Identifier: Apache-2.0
"""Independent supplementary comparison. Controller must validate run identity,
source pins, queue deltas and exits before passing results here."""
from pathlib import Path
import hashlib,json,re,sys
def need(ok,why):
    if not ok:raise ValueError(why)
def coverage(lines,on,m):
    n=(m+127)//128
    whole=[]
    scale=[]
    for line in lines:
        if 'K2RT_WHOLE57' in line:
            v=re.fullmatch(r'K2RT_WHOLE57 pd=0 groups=1 slices=([0-9]+)',line.strip())
            need(v,'whole report')
            whole.append(int(v[1]))
        if 'K2RT_KV57' in line:
            v=re.fullmatch(r'K2RT_KV57 pd=0 calls=1 rows=([0-9]+) half=([01]) m1=([01]) scan=1 reduce=1',line.strip())
            need(v,'scale report')
            scale.append(tuple(map(int,v.groups())))
    need(whole==([n] if on and n>1 else []),'cross-call leak or partial')
    return scale
def verify(plan,arms):
    """Each (enabled,dirty) maps to a tuple of (result, stderr_lines, Y_bytes)."""
    i=plan['index'];m=plan['m'];s=plan['s']
    need(0<=i<12 and m==[1,64,128,129,512,1024][i//2] and s==(1024 if m>512 else 512),'shape')
    need(plan['y']==m*8192 and len(arms)==4,'extent')
    ys={}
    n=(m+127)//128
    for key in ((0,0),(0,1),(1,1),(1,0)):
        on,dirty=key
        r,lines,y=arms[key]
        k,v=(0x42000000,0x42800000) if dirty and not on else (plan['active_k'],plan['active_v'])
        need(r==dict(index=i,on=on,dirty=dirty,calls=n,k=k,v=v) and
             all(type(t) is int for t in r.values()),'effective peaks or shape')
        need(coverage(lines,on,m)==([(m,int(i%2==0),int(m==1))] if on else []),'wrong scope')
        need(len(y)==plan['y'] and all((x&0x7f800000)!=0x7f800000 for x in memoryview(y).cast('I')),'output')
        ys[key]=y
    need(ys[0,0]==ys[1,0]==ys[1,1],'stale data or clean regression')
    return {'index':i,'clean_sha256':hashlib.sha256(ys[0,0]).hexdigest(),
        'off_dirty_changed':ys[0,0]!=ys[0,1],
        'explicit_on':2+n*(2+3*(s//512)),'xdnn_findmax_off':2*n}
def test(path):
    data=Path(path).read_bytes()
    need(hashlib.sha256(data).hexdigest()=='415a34a412a85ef2cff274c570512a0988c77ae325adcda5af53a2c767a5680e','plan drift')
    for p in map(json.loads,data.splitlines()):
        arms={}
        i,m=p['index'],p['m'];n=(m+127)//128
        for on,dirty in ((0,0),(0,1),(1,1),(1,0)):
            k,v=(0x42000000,0x42800000) if dirty and not on else (p['active_k'],p['active_v'])
            status=[]
            if on:
                status.append(f'K2RT_KV57 pd=0 calls=1 rows={m} half={1-i%2} m1={int(m==1)} scan=1 reduce=1')
                if n>1:status.append(f'K2RT_WHOLE57 pd=0 groups=1 slices={n}')
            arms[on,dirty]=(dict(index=i,on=on,dirty=dirty,calls=n,k=k,v=v),status,bytes(p['y']))
        verify(p,arms)
        r,lines,y=arms[1,1]
        for fault in ((r,[],y),(dict(r,k=0),lines,y),(r,lines,b'\1'+y[1:])):
            arms[1,1]=fault
            try:verify(p,arms)
            except ValueError:continue
            raise ValueError('accepted fault')
    print('PASS 12 synthetic peak reports and 36 rejection cases. No device data.')
if __name__=='__main__':test(sys.argv[1])
