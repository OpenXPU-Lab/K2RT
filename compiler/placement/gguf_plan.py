"""Place a catalogued qwen35 GGUF and single-sequence Q8_0 cache into two PD arenas."""
from argparse import ArgumentParser
from fractions import Fraction
import json
from math import prod
from pathlib import Path
import re


def positive(value):
    if type(value) is not int or value<=0:
        raise ValueError("expected a positive integer")
    return value


def align(value,granule):
    return ((value+granule-1)//granule)*granule


def plan(catalog,tokens,capacities,reserves,page_tokens=256):
    positive(tokens)
    positive(page_tokens)
    if len(capacities)!=2 or len(reserves)!=2 or any(type(r) is not int or r<0 for r in reserves):
        raise ValueError("two PD capacities and nonnegative reserved bytes required")
    available=[positive(c)-r for c,r in zip(capacities,reserves,strict=True)]
    if min(available)<=0:
        raise ValueError("no available HBM")
    fields=catalog["fields"]
    if catalog["version"]!=3 or fields["general.architecture"]!="qwen35":
        raise ValueError("unsupported model architecture or directory")
    def meta(name): return positive(fields["qwen35."+name])
    layers=meta("block_count")
    if tokens>meta("context_length") or layers<2: raise ValueError("context/layers")
    interval=meta("full_attention_interval")
    if "qwen35.attention.recurrent_layers" in fields:
        raise ValueError("explicit layer mask requires a separate layout")
    buckets=[[] for _ in range(layers)]
    global_start=[]
    global_end=[]
    directory=catalog["directory"]
    if len(directory)!=catalog["tensors"]: raise ValueError("incomplete tensor table")
    seen={}
    previous=0
    alignment=positive(catalog["alignment"])
    for t in sorted(directory,key=lambda t:t["offset"]):
        name=t["name"]
        shape=[positive(n) for n in t["shape"]]
        if not shape or name in seen or t["offset"]!=align(previous,alignment):
            raise ValueError("tensor extent, gap or duplicate: "+name)
        if t["type_id"]==143 and shape[0]%128==0:
            size=prod(shape)//128*28
        elif t["type_id"]==0:
            size=prod(shape)*4
        else:
            raise ValueError("unsupported tensor storage: "+name)
        previous=t["offset"]+size
        seen[name]=shape
        layer=re.fullmatch(r"blk\.(\d+)\..+",name)
        if layer and int(layer[1])<layers:
            dest=buckets[int(layer[1])]
        elif name=="token_embd.weight":
            dest=global_start
        elif name in ("output.weight","output_norm.weight"):
            dest=global_end
        else:
            raise ValueError("unplaced tensor: "+name)
        dest.append((name,"weight",size))
    if previous+catalog["data_offset"]>catalog["size"] or catalog["size"]>align(previous,alignment)+catalog["data_offset"]:
        raise ValueError("catalog end differs from physical file")
    if len(global_start)!=1 or len(global_end)!=2: raise ValueError("input and output weights required")
    padded=align(tokens,page_tokens)
    d=meta("ssm.state_size")
    inner=meta("ssm.inner_size")
    groups=meta("ssm.group_count")
    conv=meta("ssm.conv_kernel")
    full=[]
    def add_state(layer,suffix,kind,size):
        buckets[layer].append((f"state.{layer}.{suffix}",kind,size))
    for layer in range(layers):
        key=f"blk.{layer}."
        if (layer+1)%interval==0:
            if key+"attn_k.weight" not in seen or key+"attn_v.weight" not in seen or key+"ssm_a" in seen:
                raise ValueError("KV layer disagrees with tensors")
            full.append(layer)
            for suffix in ("key","value"):
                head_width=meta("attention."+suffix+"_length")
                channels=meta("attention.head_count_kv")*head_width
                if head_width%32 or seen[key+"attn_"+suffix[0]+".weight"]!=[meta("embedding_length"),channels]:
                    raise ValueError("Q8_0 axis or projection mismatch")
                add_state(layer,suffix,"kv_q8_0",padded*channels//32*34)
        else:
            if seen.get(key+"ssm_conv1d.weight")!=[conv,inner+2*d*groups] or seen.get(key+"ssm_norm.weight")!=[d]:
                raise ValueError("GDN state shape mismatch")
            add_state(layer,"conv","gdn_f32",4*(conv-1)*(inner+2*d*groups))
            add_state(layer,"matrix","gdn_f32",4*inner*d)
    cost=lambda batch:sum(align(n,64) for _,_,n in batch)
    total=[cost(bucket) for bucket in buckets]
    cuts=[]
    for cut in range(1,layers):
        sizes=(cost(global_start)+sum(total[:cut]),sum(total[cut:])+cost(global_end))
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
    return dict(status="capacity_plan",hardware_executed=False,model=fields["general.name"],
        catalog_sha256=catalog["header_sha256"],tokens=tokens,allocated_token_slots=padded,
        kv_layers=full,first_layer_on_pd1=cut,sequence_count=1,storage_bytes=totals,arena_bytes=sizes,
        capacity_bytes=capacities,reserved_bytes=reserves,
        free_after_reserve=[a-s for a,s in zip(available,sizes)],fits=all(s<=a for s,a in zip(sizes,available)),
        excluded=["code","operator workspace","SDK private allocations","transfers","retained activation tensors"],
        assignments=assignments)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("tokens",type=int)
    p.add_argument("--capacities",nargs=2,type=int,required=True)
    p.add_argument("--reserve",nargs=2,type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=plan(json.loads(a.catalog.read_bytes()),a.tokens,a.capacities,a.reserve)
    a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
