# SPDX-License-Identifier: Apache-2.0
"""Small typed schedule IR for audited KL1 lowerings. No device API."""
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256

def require(cond, name):
    if not cond: raise ValueError(name)

@dataclass(frozen=True)
class Target:
    # Admission limits for this generation of runners, not silicon maxima.
    clusters:int=4
    workers:int=16
    lanes:int=8
    image_bytes:int=16384
    align:int=64
    l1e_end:int=262144

@dataclass(frozen=True)
class Stage:
    role:str
    delay:int
    consumes:tuple=()

@dataclass(frozen=True)
class Edge:
    producer:int
    slots:int
    memory:str

@dataclass(frozen=True)
class Access:
    memory:str
    offset:int
    length:int
    extent:int
    def validate(self,target):
        require(self.memory in ('GM','L1E','LM','L2','W'), 'bank')
        require(self.offset>=0 and 0<self.length<=self.extent-self.offset,'aperture')
        require(self.memory!='L1E' or self.extent<=target.l1e_end,'tile footprint')
        if self.memory=='GM':
            require((self.length|self.offset)%target.align==0,'DMA alignment')

def pipeline(stages, count):
    """Yield time, role and tile index. Reads must precede reuse of the slot."""
    require(0<count<=1024 and len(stages)>0,'empty wave')
    busy={}
    for i,s in enumerate(stages):
        require(0<=s.delay<64,'delay')
        for e in s.consumes:
            require(0<=e.producer<i and stages[e.producer].delay<s.delay,'topology')
            require(e.slots>s.delay-stages[e.producer].delay,'alias at barrier')
    for tick in range(count+max(s.delay for s in stages)):
        for i,s in enumerate(stages):
            j=tick-s.delay
            if not 0<=j<count: continue
            for e in s.consumes:
                require(busy.pop((i,e.memory,j%e.slots),None)==j,'wrong tile')
            for dst,v in enumerate(stages):
                for e in v.consumes:
                    if e.producer!=i:continue
                    slot=(dst,e.memory,j%e.slots)
                    require(slot not in busy,'live overwrite')
                    busy[slot]=j
            yield tick,i,j
    require(not busy,'drain')

def matrix_wave(wave,terminal=True):
    stages=[Stage('DMAIN-W',0),Stage('DMAIN-S',0),
            Stage('DS-W',1,(Edge(0,2,'weight'),)),
            Stage('DS-S',1,(Edge(1,2,'scale'),)),
            Stage('MAC',2,(Edge(2,2,'W'),)),
            Stage('EW',3,(Edge(4,2,'partial'),Edge(3,3,'scales'))),
            Stage('RS',4,(Edge(5,2,'out'),)),
            Stage('DMAOUT',5,(Edge(6,2,'packed'),))]
    require(wave in (4,8,16),'wave')
    roles=(0,1,3,4,2,5,6,7)
    return [(t,roles[i],j) for t,i,j in pipeline(stages[:8 if terminal else 6],wave)]

def grouped(features):
    """Compile quantize, independent decode/dot/fold and ordered combine."""
    require(len(features)==4 and all(type(x)==int and 0<=x<16 for x in features),'group bits')
    code=[]
    for base,(hi,lo) in enumerate(zip(features[::2],features[1::2])):
        stream=hi*16+lo
        order=sorted(range(8),key=lambda i:(i%2,i)) if stream>=128 else list(range(8))
        boundaries=[0]+[i+1 for i in range(7) if (stream>>i)&1]+[8]
        start=26*base
        code.append(start)
        for a,b in zip(boundaries,boundaries[1:]):
            for step in range(3):
                code.extend(start+1+slot*3+step for slot in order[a:b])
        code.append(start+25)
    require(sorted(code)==list(range(52)),'DAG bijection')
    return code

def vector_tiles(features,target=Target()):
    blocks,walk,cols,slots,merge=features
    require(blocks in (1,2,4) and walk in range(4) and cols in range(3)
            and slots in range(3) and merge in (0,1),'vector schedule')
    require(target.lanes==8 and target.clusters*target.workers==64,'unsupported workers')
    seen=0
    for tile in range(384):
        for first in range(0,8,blocks):
            # Identical contiguous intervals in two disjoint signed planes.
            view=Access('GM',(tile*8+first)*1024,blocks*1024,3145728)
            view.validate(target)
            require(view.offset==seen,'hole')
            seen+=view.length
    require(seen==3145728,'incomplete input')
    return dict(plane_reads=2*384*8//blocks,plane_bytes=2*seen,local_pair=2048*blocks)

def prove(family,key,features,report):
    if family=='dag':
        commands=grouped(features)
        require(commands==report['order'] and sha256(bytes(commands)).hexdigest()==report['image'],'order')
        return dict(commands=len(commands),edges=2*8*4)
    if family=='simd':
        spec=vector_tiles(features)
        require(report['build']['features']==features,'feature drift')
        return spec
    if family=='pv49':
        layout,depth,chunk,ilp,renorm,early,reverse,scan=features
        require(0<=layout<16 and depth in (1,2,4) and chunk in (1,2,4,8) and
                ilp in (1,2,4) and ilp<=chunk and scan in (1,2,4,8) and
                {renorm,early,reverse}<={0,1} and (not early or depth==4),'PV axes')
        require(report['plan']==dict(id=key,features=features),'PV identity')
        return dict(tile=32,private_value_bytes=depth*256)
    raise ValueError('unsupported lowering')
