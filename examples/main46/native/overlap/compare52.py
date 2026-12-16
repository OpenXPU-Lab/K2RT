# SPDX-License-Identifier: Apache-2.0
"""Compare the visible callback geometry and end-to-end host times of Wide logs."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from evidence import analyse, require


def fields(line):
    return {k:int(v) for k,v in re.findall(r'\b(\w+)=(-?\d+)\b',line)}


def read(path, diagnostics=False):
    data=path.read_bytes()
    lines=data.decode(errors="replace").splitlines()
    require(sum(l.startswith('K41 closed=1 rc=0 ') for l in lines)==1,'retirement')
    tiles=[]
    trace=[]
    calls=[]
    visible=[]
    groups=[0,0,0]
    expected=[]
    multi_us,over_16_us,m1_us=0,0,0
    for line in lines:
        if line.startswith('K46 batch '):
            f=fields(line)
            require(f['status']==f['retire']==f['invalid_h_rows']==f['dispatch']==0,'status')
            n=f['rows']
            g=[f[k] for k in ('g4','g8','g16')]
            require(f['waits']==4 and f['groups']==sum(g) and
                    f['launches']==36*n-sum(a*b for a,b in zip(g,[8,20,44])),'counters')
            require(f['d2h']==60736*n and f['h2d']==8256*n+f['h_repair_h2d'],'traffic')
            groups=[a+b for a,b in zip(groups,g)]
            tiles.append(f)
        if line.startswith('K52 prep '):
            trace.append(line)
        if not line.startswith('K2RT41 event=top8 '):continue
        f=fields(line)
        layer=f['layer']
        r=f['rows']
        require(0<r<=4096 and f['valid']==1 and f['status']==0,'callback')
        shape=[]
        if r>1:
            multi_us+=f['abi_us']
            if r>16:over_16_us+=f['abi_us']
            for i in range(0,r,16):
                require(bool(tiles),'missing tile')
                x=tiles.pop(0)
                require((x['layer'],x['pd'],x['first'],x['rows'])==(layer,int(layer>=22),i,min(16,r-i)),'mapping')
                shape.append(tuple(x[k] for k in ('rows','launches','g4','g8','g16','h2d','d2h','x_zero_words','h_zero_words')))
                if i+16<r:
                    expected.append((layer,x['pd'],i,min(16,r-i-16),x['launches']//2-x['rows']))
        else:m1_us+=f['abi_us']
        require(not tiles,'surplus')
        calls.append((r,len(shape)))
        visible.append((layer,r,shape))
    require(calls and not tiles,'incomplete')
    if diagnostics:
        require(len(expected)==len(trace),'missing timeline')
        for line,key in zip(trace,expected):
            v=fields(line)
            require(tuple(v[k] for k in ('layer','pd','first','rows','launches'))==key,'trace geometry')
        diag=analyse(trace)
    else:
        require(not trace,'timing with diagnostic log')
        diag=None
    return dict(sha256=hashlib.sha256(data).hexdigest(),
                geometry_sha256=hashlib.sha256(json.dumps(visible).encode()).hexdigest(),
                groups=groups,tiles=sum(n for _,n in calls),next_plans=len(expected),
                multiple_calls=sum(r>1 for r,_ in calls),long_calls=sum(r>16 for r,_ in calls),
                multi_abi_us=multi_us,long_abi_us=over_16_us,single_abi_us=m1_us,
                diagnostic=diag)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('logs',type=Path,nargs='+')
    args=p.parse_args()
    results=[read(path,args.diagnostic) for path in args.logs]
    require(len({r['geometry_sha256'] for r in results})==1,'unmatched routes or transfers')
    print(json.dumps(results,indent=2))
