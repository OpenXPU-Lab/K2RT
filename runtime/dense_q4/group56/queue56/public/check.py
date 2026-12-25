# SPDX-License-Identifier: Apache-2.0
"""Test the receipt reader only. No benchmark measurements."""
import runpy
from pathlib import Path
from copy import deepcopy
r=runpy.run_path(str(Path(__file__).with_name('replay.py')))
count=negative=0
for n in (256,5632,6144):
    for pair in (0,1):
        for warm in (True,False):
            seq='ABC' if warm else 'ABC'+'ABBA'+'BAAB'+'BCCB'+'CBBC'+'ACCA'+'CAAC'
            ff=n!=256
            x=dict(m=1,check=warm,pair=pair,arms=['original','segmented','tail'],runs=len(seq),
                   same_words_per_comparison=3*n+2048 if ff else 2560,
                   events=[[t,i] for i,t in enumerate(seq,1)],reports=[])
            x.update(dict(ff=n,xdnn_glu=True) if ff else dict(kv=n))
            for i,t in enumerate(seq,1):
                a=[0]*8 if t=='A' else ([i,6-pair,6-pair,4-pair,2,2-pair,1,1] if ff else
                                       [i,4-pair,4-pair,3-pair,1,3-pair,0,0])
                if t=='C':a[3]=1
                x['reports'].append(a)
            z=r['verify'](x)
            assert len(z['timing'])==(0 if warm else 2)
            count+=1
            for j in range(8):
                y=deepcopy(x)
                y['reports'][2][j]+=1
                try:r['verify'](y)
                except ValueError:negative+=1
                else:raise AssertionError(j)
            if warm:
                w=('gate','up','h','y') if ff else ('q','k','v')
                doc=dict(output=x,contract=dict(m=1,kind=z['kind'],width=n,model=1,inputs=1,w=[],x=2),
                         words={key:'f'*64 for key in w})
                r['compare'](doc,doc)
                y=deepcopy(doc);y['words'][w[0]]='0'*64
                try:r['compare'](doc,y)
                except ValueError:negative+=1
                else:raise AssertionError('parent words')
print('queue56 synthetic receipt cases',count,'rejections',negative)
