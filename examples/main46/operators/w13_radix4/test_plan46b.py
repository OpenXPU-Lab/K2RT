# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
import gdn_middle
import plan
import radix46b
from compiler.v04.commands import View
from test_plan import check


def main(layout):
    if not __debug__:
        raise RuntimeError("assertions required")
    inventory = json.loads(Path(plan.__file__).with_name('geometry.json').read_bytes())['layers']
    stats = []
    for entry in inventory:
        base = plan.layer(entry,gdn_middle)
        p = radix46b.layer(entry,gdn_middle,layout=layout)
        count = p.projection.formats.count('Q5_K')
        extra = traffic = 0
        for i,side in enumerate((True,False)):
            if p.projection.formats[i] != 'Q5_K':
                continue
            k,n = radix46b.SHAPES[side]
            extra += 20*n*(k//256)
            traffic += k*n//4
            assert not set(('fp','fh','fw','faux','fq') if side else ('bp','bh','bw','baux','bq')).intersection(p.sizes)
        assert p.bytes['weights'] - base.bytes['weights'] == extra
        assert base.bytes['state'] == p.bytes['state'] and p.status_roles()==base.status_roles()
        assert (base.bytes['scratch']>p.bytes['scratch']) == bool(count)
        graphs={check(p,pd,parity) for pd in (0,1) for parity in (0,1)}
        assert len(graphs)==1 and next(iter(graphs))==check(base,0,0)-count
        stats.append(dict(layer=entry['layer'],shapes=count,extra=extra,
                          p_read_write_removed=traffic,arenas=p.bytes,launches=graphs.pop()))
    assert sum(t['shapes'] for t in stats)==30
    assert sum(s['extra'] for s in stats)==38010880
    assert sum(s['p_read_write_removed'] for s in stats)==121634816
    for side in (True,False):
        sizes,args=radix46b.contract(side,layout)
        v={name:View(0,i,256,n) for i,(name,n) in enumerate(sizes.items(),1)}
        caps={(0,x.allocation):x.size+512 for x in v.values()}
        ops=radix46b.projection(v,caps,0,front=side,layout=layout)
        assert len(ops)==2 and tuple(op.arguments for op in ops)==tuple(tuple(v[k] for k in group) for group in args)
        for key in v:
            x=v[key]
            for broken in (View(1,x.allocation,x.offset,x.size), View(0,x.allocation,320,x.size),
                           View(0,x.allocation,x.offset,x.size-1)):
                try:
                    radix46b.projection({**v,key:broken},caps,0,front=side,layout=layout)
                except ValueError:
                    pass
                else:
                    raise AssertionError(key)
    return dict(layers=stats,launches=sum(t['launches'] for t in stats),
                          max_scratch=max(t['arenas']['scratch'] for t in stats))


if __name__=='__main__':
    both = [main(layout) for layout in ("original", "normal10")]
    assert both[0] == both[1] and both[0]["launches"] == 301
    print(json.dumps(both[0],indent=2))
