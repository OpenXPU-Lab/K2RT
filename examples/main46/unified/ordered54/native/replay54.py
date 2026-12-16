# SPDX-License-Identifier: Apache-2.0
"""Generate command-level test cases from sanitized live route records."""
import json
from pathlib import Path
import re
import sys

def fixture(records):
    trace=json.loads(records.read_bytes())['data']['hybrid']['trace'].split('listening on ')[1]
    calls=[]
    for line in trace.splitlines():
        if line.startswith('K53 layer='):
            l,n,ids,order=re.fullmatch(r'K53 layer=(\d+) rows=(\d+) verified=1 ids_order=([a-f0-9]+) ([a-f0-9]+)',line).groups()
            l,n=int(l),int(n)
            raw=list(bytes.fromhex(ids))
            index=list(bytes.fromhex(order))
            if len(raw)!=8*n or sorted(index)!=list(range(n)):raise ValueError('routes')
            calls.append((l,n,raw,index,[]))
        if line.startswith('K46 batch layer='):
            f={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
            if (f['layer'],f['pd'])!=(l,int(l>=22)):raise ValueError('layer')
            calls[-1][-1].append([f[k] for k in ('rows','g4','g8','g16','g32')])
    if len(calls)!=32 or sum(c[1] for c in calls)!=960: raise ValueError('expected 32 multirow callbacks')
    for layer,n,ids,index,batches in calls:
        def vec(v):return '{'+','.join(map(str,v))+'}'
        if sum(v[0] for v in batches)!=n: raise ValueError('ticket')
        yield 'live54='+vec(ids)+';'
        yield 'assert(k54::permutation(live54)==std::vector<size_t>('+vec(index)+'));'
        yield 'k54::pack(live54,8,k54::permutation(live54));'
        yield 'exercise(%d,%d,Routing::live,{%s},Fault::none,BadInput::none,%d);'%(n,int(layer>=22),','.join(map(vec,batches)),layer)

def apply(t,records):
    t=t.replace('enum class Routing { repeat,','std::vector<int32_t> live54;\nenum class Routing { live, repeat,')
    t=t.replace('    if(bad==BadInput::none) {','    if(routing==Routing::live) ids=live54;\n    if(bad==BadInput::none) {')
    t=t.replace('    std::puts("PASS resident','\n'.join(fixture(records))+'\n    std::puts("PASS resident')
    t=t.replace('    const auto &cmd=s->commands.at', '''    for(size_t j=0;j<count;++j){
        const auto& a=args[j];
        if(a.kind==K2RT_V04_PTR && a.value==plan::workspace[pd]+1u)
            assert(a.bytes && a.offset<109051904 && a.bytes<=109051904-a.offset);
    }
    const auto &cmd=s->commands.at''')
    if t.count('Routing::live,')!=32 or t.count('a.bytes<=109051904')!=1:raise ValueError('mock version')
    return '#include "routes54.h"\n'+t

if __name__=='__main__':
    src,records,out=map(Path,sys.argv[1:])
    out.write_bytes(apply(src.read_text(),records).encode())
