# SPDX-License-Identifier: Apache-2.0
"""Balance ordered local storage and state over a contiguous two-domain cut."""
from dataclasses import dataclass
from fractions import Fraction


def positive(value):
    if type(value) is not int or value<=0:
        raise ValueError("expected a positive integer")
    return value


def align(value,granule):
    return ((value+granule-1)//granule)*granule


@dataclass(frozen=True)
class Storage:
    label: str
    header_sha256: str
    tokens: int
    padded: int
    start: tuple
    layers: tuple
    end: tuple
    kv_layers: tuple
    offsets: tuple


def cut_sizes(costs, start, end):
    """Yield both ordered spans for every nonempty contiguous layer cut."""
    left, right = start, sum(costs)+end
    for cut,n in enumerate(costs[:-1],1):
        left += n
        right -= n
        yield cut,(left,right)


def capacity_plan(storage, capacities, reserves):
    global_start,buckets,global_end = storage.start,storage.layers,storage.end
    layers = len(buckets)
    if layers<2:
        raise ValueError("two-domain placement requires at least two layers")
    if len(capacities)!=2 or len(reserves)!=2 or any(type(r) is not int or r<0 for r in reserves):
        raise ValueError("two PD capacities and nonnegative reserved bytes required")
    available=[positive(c)-r for c,r in zip(capacities,reserves,strict=True)]
    if min(available)<=0:
        raise ValueError("no available HBM")
    cost=lambda batch:sum(align(n,64) for _,_,n in batch)
    total=[cost(bucket) for bucket in buckets]
    cuts=[]
    for cut,sizes in cut_sizes(total,cost(global_start),cost(global_end)):
        balance=max(Fraction(size,capacity) for size,capacity in zip(sizes,available))
        cuts.append((balance,cut,sizes))
    _,cut,sizes=min(cuts)
    assignments=[]
    totals={"weight":0,"kv_q8_0":0,"gdn_f32":0}
    groups_by_pd=([global_start,*buckets[:cut]],[*buckets[cut:],global_end])
    for pd,items in enumerate(groups_by_pd):
        offset=0
        for group in items:
            for name,kind,size in group:
                assignments.append(dict(name=name,pd=pd,offset=offset,bytes=size,kind=kind))
                offset+=align(size,64)
                totals[kind]+=size
        if offset!=sizes[pd]: raise ValueError("placement arithmetic")
    return dict(status="capacity_plan",hardware_executed=False,model=storage.label,
        catalog_sha256=storage.header_sha256,tokens=storage.tokens,allocated_token_slots=storage.padded,
        kv_layers=list(storage.kv_layers),first_layer_on_pd1=cut,sequence_count=1,storage_bytes=totals,arena_bytes=sizes,
        capacity_bytes=capacities,reserved_bytes=reserves,
        free_after_reserve=[a-s for a,s in zip(available,sizes)],fits=all(s<=a for s,a in zip(sizes,available)),
        excluded=["code","operator workspace","SDK private allocations","transfers","retained activation tensors"],
        assignments=assignments)
