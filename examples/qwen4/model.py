"""Audit captured GGUF V3 tensor catalogs and generate a bounded sparse PLE read plan."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from cpu import GOLD, EXPECTED, TOKENS, require

# Block elements and storage bytes. Q8_K is an activation format here.
TYPES = {0:("F32",1,4),1:("F16",1,2),8:("Q8_0",32,34),12:("Q4_K",256,144),
         13:("Q5_K",256,176),16:("IQ2_XXS",256,66),17:("IQ2_XS",256,74),
         19:("IQ1_S",256,50),20:("IQ4_NL",32,18),29:("IQ1_M",256,56),30:("BF16",1,2)}
SHARDS = [
    ("83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96",
     "51bc67a2e297ec894b5d26ebacdf1fde3a1ead666b13efc034bd6395a810a28e", 911, 11006560),
    ("419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
     "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad", 1, 192),
]
PLE = "per_layer_token_embd.weight"


def sparse_rows(tokens, metadata):
    """Contiguous text history from position zero. EOS clears older predecessors."""
    fields = {k.removeprefix("qwen4exp.ple."):v for k,v in metadata.items() if k.startswith("qwen4exp.ple.")}
    eos, mult = fields["eos_token_id"], fields["layer_multipliers"]
    starts, sizes = fields["head_offsets"], fields["head_vocab_sizes"]
    require(fields["ngram_size"]==len(mult)==3 and fields["heads_per_ngram"]==8
            and len(starts)==len(sizes)==16 and starts[0]==0 and all(n>0 for n in sizes)
            and all(a+n==b for a,n,b in zip(starts,sizes,starts[1:]))
            and sum(sizes)<=160003584, "invalid PLE partitions")
    rows = []
    prev = [eos,eos]
    for token in tokens:
        require(type(token) is int and 0 <= token < 248320, "vocabulary range")
        mixed = token*mult[0]
        ids = []
        for j in range(2):
            mixed = (mixed ^ (prev[j]*mult[j+1])) & (2**64-1)
            ids.extend(starts[h]+mixed%sizes[h] for h in range(j*8,j*8+8))
        rows.append(ids)
        prev = [token,prev[0]] if token!=eos else [eos,eos]
    return rows


def read_ple(shard, rows):
    """Read the original 72-byte IQ4_NL rows from the verified second shard."""
    ids = sorted(set(i for group in rows for i in group))
    require(all(type(i) is int and 0<=i<160003584 for i in ids), "PLE index")
    with shard.open("rb") as stream:
        require(sha256(stream.read(192)).hexdigest()==SHARDS[1][1] and
                stream.seek(0,2)==192+160003584*72,"wrong PLE shard")
        material = {}
        for i in ids:
            stream.seek(192+72*i)
            material[i] = stream.read(72)
            require(len(material[i])==72,"short PLE row")
    return [b"".join(material[i] for i in group) for group in rows]


def audit(root, tokens):
    identities = json.loads((root/"otherids.json").read_bytes())
    tensors = {}
    formats = Counter()
    sizes = Counter()
    for index,(digest,header,count,start) in enumerate(SHARDS):
        entry, = (x for x in identities.values() if x["sha256"]==digest)
        catalog = json.loads((root/f"catalog{index}.json").read_bytes())
        meta = catalog["fields"]
        if not index:
            config = meta
        require(catalog["version"]==3 and catalog["size"]==entry["size"] and
                catalog["data_offset"]==start and catalog["header_sha256"]==header and
                catalog["alignment"]==32 and catalog["tensors"]==len(catalog["directory"])==count and
                meta["split.no"]==index and meta["split.count"]==2 and meta["split.tensors.count"]==912,
                "wrong GGUF shard")
        end = 0
        for item in sorted(catalog["directory"],key=lambda x:x["offset"]):
            name,shape = item["name"],item["shape"]
            kind,block,width = TYPES[item["type_id"]]
            require(name and name not in tensors and shape and all(type(n) is int and n>0 for n in shape)
                    and shape[0]%block==0 and item["offset"]==end, "invalid tensor "+name)
            length = math.prod(shape)//block*width
            tensors[name] = dict(shard=index,offset=start+end,length=length,shape=shape,kind=kind)
            formats[kind] += 1
            sizes[kind] += length
            end += (length+31)//32*32
        require(start+end==entry["size"], "trailing or missing tensor data")
    require(config["general.architecture"]=="qwen4exp" and config["general.name"]=="Qwen4-35B-A3B" and
            config["qwen4exp.block_count"]==41 and config["qwen4exp.nextn_predict_layers"]==1 and
            config["qwen4exp.expert_count"]==256 and config["qwen4exp.expert_used_count"]==8 and
            config["qwen4exp.embedding_length"]==2048 and config["qwen4exp.expert_feed_forward_length"]==512 and
            config["qwen4exp.attention.recurrent_layers"]==[True,True,True,False]*10+[False],
            "wrong architecture")
    def check(name,shape,kind):
        x = tensors[name]
        require(x["shape"]==shape and x["kind"]==kind, "wrong tensor "+name)
        return x["length"]
    check(PLE,[128,160003584],"IQ4_NL")
    check("output.weight",[2048,248320],"Q4_K")
    require(tensors[PLE]["shard"]==1,"wrong PLE location")
    by_layer = [0]*41
    for name,x in tensors.items():
        match = re.match(r"blk\.(\d+)\.",name)
        if match:
            by_layer[int(match[1])] += x["length"]
        elif name!=PLE:
            by_layer[0 if name=="token_embd.weight" else 39] += x["length"]
    layers = []
    for i in range(40):
        f = ("IQ1_S","IQ1_S","IQ2_XXS") if i<24 else (
            ("IQ1_M","IQ1_M","IQ2_XXS") if i<32 else ("IQ2_XXS","IQ2_XXS","IQ2_XS"))
        check(f"blk.{i}.ffn_gate_inp.weight",[2048,256],"F32")
        if i%4!=3:
            check(f"blk.{i}.attn_qkv_gate.weight",[2048,12288],"Q4_K")
        total = sum(check(f"blk.{i}.ffn_{op}_exps.weight",
                          [512,2048,256] if op=="down" else [2048,512,256],kind)
                    for op,kind in zip(("gate","up","down"),f))
        layers.append(dict(layer=i,formats=f,bytes=by_layer[i],routed_bytes=total,top8_bytes=total//32))
    rows = sparse_rows(tokens,config)
    unique = sorted(set(i for group in rows for i in group))
    # This lower bound is just one contiguous split of the original compressed
    # tensors. It does not include KV, runtime workspace, or accelerator packing.
    left,right,cut = min(((sum(by_layer[:i]),sum(by_layer[i:40]),i) for i in range(1,40)),
                         key=lambda x:max(x[:2]))
    return dict(name=config["general.name"],architecture=config["general.architecture"],
                gguf_sha256=[x[0] for x in SHARDS],tensor_count=len(tensors),format_counts=formats,
                bytes_by_format=sizes,compressed_weight_bytes=sum(sizes.values()),nextn_excluded_bytes=by_layer[40],
                main_non_ple_bytes=sum(by_layer[:40]),routed_weights=sum(l["routed_bytes"] for l in layers),
                one_token_routed_logical_bytes=sum(l["top8_bytes"] for l in layers),
                static_split=dict(first_layer_on_second_domain=cut,compressed_bytes=[left,right],
                                  excludes=["PLE","NextN","runtime","KV","repacking","alignment beyond GGUF"]),
                ple=dict(storage="explicit CPU-mapped second shard, sparse IQ4_NL rows",table=tensors[PLE],
                         input_ids=tokens,logical_bytes=72*len(rows)*16,distinct_bytes=72*len(unique),
                         rows_per_token=rows),
                layers=layers)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--summary",type=Path,help="use actual hot request token IDs")
    args=ap.parse_args()
    if args.summary:
        data=json.loads(args.summary.read_bytes())
        require(data["prompt_ids"]==TOKENS and data["runs"][-1]["arm"]=="hot","unexpected run")
        tokens=TOKENS+data["runs"][-1]["ids"][:-1]
    else:
        tokens=TOKENS+EXPECTED[:3]
    print(json.dumps(audit(args.root,tokens),indent=2))
