# SPDX-License-Identifier: Apache-2.0
"""Translate the reviewed GGUF v3 hybrid layout to physical storage requests."""
from dataclasses import dataclass
from math import prod
import re

from compiler.placement.capacity import Storage, align, positive


def _fields(catalog):
    fields=catalog["fields"]
    if catalog["version"]!=3 or fields["general.architecture"]!="qwen35":
        raise ValueError("unsupported model architecture or directory")
    return fields


def storage(catalog,tokens,page_tokens=256):
    positive(tokens)
    positive(page_tokens)
    fields = _fields(catalog)
    def meta(name): return positive(fields["qwen35."+name])
    layers=meta("block_count")
    if tokens>meta("context_length") or layers<2: raise ValueError("context/layers")
    interval=meta("full_attention_interval")
    if "qwen35.attention.recurrent_layers" in fields:
        raise ValueError("explicit layer mask requires a separate layout")
    directory=catalog["directory"]
    if len(directory)!=catalog["tensors"] or layers>len(directory):
        raise ValueError("incomplete tensor table")
    buckets=[[] for _ in range(layers)]
    global_start=[]
    global_end=[]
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
    offsets = tuple((t["name"],catalog["data_offset"]+t["offset"]) for t in directory)
    return Storage(fields["general.name"],catalog["header_sha256"],tokens,padded,
                   tuple(global_start),tuple(map(tuple,buckets)),tuple(global_end),tuple(full),offsets)


@dataclass(frozen=True)
class WorkspaceShape:
    hidden: int
    ffn: int
    inner: int
    groups: int
    state: int
    rank: int
    vocab: int
    heads: int
    kv_heads: int
    key: int
    value: int


def workspace_shape(catalog):
    f = _fields(catalog)
    def field(name):
        return positive(f["qwen35."+name])
    vocab = next(t["shape"][1] for t in catalog["directory"] if t["name"]=="output.weight")
    return WorkspaceShape(field("embedding_length"),field("feed_forward_length"),
                          field("ssm.inner_size"),field("ssm.group_count"),field("ssm.state_size"),
                          field("ssm.time_step_rank"),positive(vocab),field("attention.head_count"),
                          field("attention.head_count_kv"),field("attention.key_length"),
                          field("attention.value_length"))
