# SPDX-License-Identifier: Apache-2.0
"""Closed-world KL1 program IR. Passes rewrite pure integer regions only."""
from dataclasses import dataclass
from hashlib import sha256
import json
from .schedule import Access, Target, require

DEVICE=Target()
# The role names identify dependence boundaries. No implicit transfer of authorization.
REGIONS={
    'matrix': ('load','pack','dot','scale','store'),
    'recur': ('load','guard','predict','update','query','store'),
    'epi': ('load','map','gating','store'),
    'moe': ('load','unpack','dot','combine','store'),
    'attention': ('load','visible','weight','value','store'),
}
FAMILY={'recur49':'recur','hc49':'epi','shared49':'epi','iqdecode49':'moe','iq3xxs52':'moe',
        'pv49':'attention','iq4front52':'matrix','q4front52':'matrix','q6out52':'matrix'}

def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Schedule:
    family:str
    chain:tuple
    semantic:str
    source:str

    @classmethod
    def import_plan(cls,family,spec,backend):
        # Revalidate the original shape/format. Never coerce a legacy key to another backend.
        clean=backend.identity(spec)
        require(clean==spec and clean.get('family',family)==family,'legacy contract')
        roles=REGIONS[FAMILY[family]]
        return cls(family,tuple(zip(roles,roles[1:])), 'ordered',digest([family,clean]))

    def bind(self, spec, task, target_table):
        require(digest([self.family,spec])==self.source,'program drift')
        _,_,_,kind,pages,launch,arms,words=target_table[self.family]
        require(task['family']==kind and task['pages']==pages and task['fine']==[launch*arms,arms],
                'resource contract')
        require(words>0 and self.semantic=='ordered','numerical contract')
        roles=REGIONS[FAMILY[self.family]]
        require(self.chain==tuple(zip(roles,roles[1:])),'stage order')
        return words*arms


@dataclass(frozen=True)
class Fold:
    # unsigned OR with identity 0 over predicate values in {0,1}.
    # Per-point loads are independent within the pure region.
    predicate:str
    factor:int=1
    partials:int=1
    tree:bool=False

    def proof(self,extent,inputs):
        require(type(self.factor) is type(self.partials) is int and type(self.tree) is bool,'factor types')
        require(self.factor in (1,2,4,8) and self.factor<=DEVICE.lanes and
                self.partials in (1,2,4) and self.factor%self.partials==0,'register pressure')
        require(not self.tree or self.factor//self.partials*inputs>=4,'trivial reassociation')
        require(extent%self.factor==0 and inputs in (1,2),'partial vector')
        words=[]
        for base in range(0,extent,self.factor):
            for stripe in range(self.partials):
                for lane in range(stripe,self.factor,self.partials):
                    Access('LM',4*(base+lane),4,extent*4).validate(DEVICE)
                    words.extend((base+lane,k) for k in range(inputs))
        require(sorted(words)==[(j,k) for j in range(extent) for k in range(inputs)],'coverage')
        return len(words)
