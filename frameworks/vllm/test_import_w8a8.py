"""Replay the pinned real checkpoint headers and captured first projection rows."""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct

from import_w8a8 import compile_plan, convert, part, projections, rank_range, source_directory

CAPACITY = 8455716864
EXPECTED = {
    "q3": (1409286144,2293760,0,705789952,(1024,512,512)),
    "q25": (6525288448,5562368,258048,3265554432,(1792,256,256)),
}


def rejects(action, phrase):
    try:
        action()
    except ValueError as exc:
        assert phrase in str(exc), exc
    else:
        raise AssertionError(f"expected rejection: {phrase}")


def captured_row(root, model, plan):
    qkv = next(p for p in plan["placements"] if p["name"] == "model.layers.0.self_attn.qkv_proj" and p["rank"] == 0)
    role = qkv["segments"][0]
    ranges = json.loads((root/model/"ranges.json").read_bytes())
    payload = {}
    for planned, measured in (("weight","weight"),("scales","weight_scale"),("bias","bias")):
        if measured not in ranges:
            assert planned not in role["sources"]
            continue
        reference = ranges[measured]
        source = role["sources"][planned]
        data = (root/model/(measured+".row")).read_bytes()
        assert source["tensor"] == reference["key"] and source["file"] == reference["file"]
        assert source["file_offset"] == reference["offset"] and source["source_row_bytes"] == len(data)
        assert sha256(data).hexdigest() == reference["sha256"]
        payload[planned] = convert(data, planned, source["source_dtype"])
    scale, = struct.unpack("<f",payload["scales"])
    bias = 0
    if "bias" in payload:
        word, = struct.unpack("<H",payload["bias"])
        bias, = struct.unpack("<f",struct.pack("<I",word<<16))
    k = qkv["input_columns"]
    weight = struct.unpack(f"<{k}b",payload["weight"])
    dot = sum(w*(1 if i%2 == 0 else -1) for i,w in enumerate(weight))
    return {"first_q_row_signed_alternating_input_dot":dot,"input_scale":0.125,
            "weight_scale_f32":scale,"bias":bias,"exact_binary_value":dot*scale*0.125+bias,
            "weight_and_scale_hashes_verified":True,"bias_sample_verified":"bias" in payload}


def verify_plan(root, model):
    config, tensors, source = source_directory(root,model)
    capacity = [CAPACITY]*2
    zero = [0,0]
    receipt = compile_plan(config,tensors,source,capacity,zero)
    w,s,b,each,qkv_rows = EXPECTED[model]
    assert source["missing_shards"] == []
    assert receipt["quantized_projection_coverage"] == "complete"
    assert receipt["unresolved_projections"] == []
    assert receipt["projection_count"] == 112 and len(receipt["placements"]) == 224
    assert receipt["domain_allocated_bytes"] == (each,each)
    counts = receipt["logical_bytes_including_tp_replication"]
    assert (counts["weight"],counts["scales"],counts.get("bias",0)) == (w,s,b)
    assert receipt["excluded_lm_head_tensors"] == (["lm_head.weight"] if model == "q25" else [])
    qkv = [a for a in receipt["placements"] if a["name"] == "model.layers.0.self_attn.qkv_proj"]
    assert all(tuple(s["rows"] for s in a["segments"]) == qkv_rows for a in qkv)
    assert tuple(x["logical_output_start"] for x in qkv[0]["segments"]) == (
        0,2*qkv_rows[0],2*(qkv_rows[0]+qkv_rows[1]))
    assert tuple(x["rank_output_start"] for x in qkv[1]["segments"]) == (0,qkv_rows[0],qkv_rows[0]+qkv_rows[1])

    ranges, uses_by_file, logical = defaultdict(list), defaultdict(set), defaultdict(list)
    for placement in receipt["placements"]:
        assert placement["rank"] == placement["pd"]
        assert placement["arena_offset"]%64 == 0
        for seg in placement["segments"]:
            start = seg["logical_output_start"]
            logical[placement["name"]].append((start,seg["rows"],placement["full_output_rows"]))
            for r in seg["sources"].values():
                t = tensors[r["tensor"]]
                ranges[t.name].append((r["file_offset"],r["source_bytes"]))
                uses_by_file[t.file].add(t.name)
    expected_sources = {name for name,t in tensors.items()
                        if t.dtype == "I8" or name.endswith((".weight_scale",".bias"))}
    assert ranges.keys() == expected_sources
    for key,spans in ranges.items():
        t = tensors[key]
        a,b = sorted(spans)
        assert a[0] == t.offset and b[0] == a[0]+a[1]
        width = 1 if t.dtype == "I8" else 2
        assert a[1] + b[1] == width*prod(t.shape)
    for segments in logical.values():
        end = 0
        for offset, n, width in sorted(segments):
            assert offset == end
            end += n
        assert end == width
    if model == "q25":
        reserve = [4<<30]*2
        assert compile_plan(config,tensors,source,capacity,reserve)["domain_allocated_bytes"] == (each,each)
        rejects(lambda:compile_plan(config,tensors,source,capacity,reserve,tp=1), "exceeds local capacity")
        rejects(lambda:compile_plan(config,tensors,source,[each,each-64],zero), "exceeds local capacity")
        assert sum(t["size"] for t in source["published_files"].values()) > CAPACITY
        first = next(iter(source["headers"]))
        incomplete = {k:t for k,t in tensors.items() if t.file == first}
        partial = dict(source,missing_shards=list(source["headers"])[1:])
        rejects(lambda:compile_plan(config,incomplete,partial,capacity,zero), "missing checkpoint shards")
        partial_plan = compile_plan(config,incomplete,partial,capacity,zero,allow_partial=True)
        assert partial_plan["quantized_projection_coverage"] == "partial" and partial_plan["unresolved_projections"]
    return {"layers":28,"tensor_count":len(tensors),"projection_count":112,
            "weighted_source_tensors_by_file":{k:len(v) for k,v in uses_by_file.items()},
            "domain_allocated_bytes":receipt["domain_allocated_bytes"],"rank_qkv_output_rows":qkv_rows,
            "source_file_bytes":sum(t["size"] for t in source["headers"].values()),
            "l0_q_sample":captured_row(root,model,receipt)}


def controls(root):
    config, table, source = source_directory(root,"q25")
    domain = [CAPACITY]*2
    zero = [0,0]
    for field,value in (("num_bits",4),("strategy","group"),("symmetric",False),("dynamic",True)):
        altered = deepcopy(config)
        altered["quantization_config"]["config_groups"]["group_0"]["weights"][field] = value
        rejects(lambda:compile_plan(altered,table,source,domain,zero), "unsupported W8A8 weights")
    for raw in (b"\x00\x00",b"\x80\x7f"):
        rejects(lambda:convert(raw,"scales","BF16"), "invalid projection")
    prefix = "model.layers.0.self_attn."
    derived = dict(table)
    for kind, shape in (("weight",(4608,3584)),("weight_scale",(4608,1)),("bias",(4608,))):
        q = derived.pop(prefix+"q_proj."+kind)
        del derived[prefix+"k_proj."+kind]
        del derived[prefix+"v_proj."+kind]
        name = prefix+"qkv_proj."+kind
        derived[name] = replace(q,name=name,shape=shape)
    groups, _, _ = projections(config,derived,False)
    q,k,v = groups[prefix+"qkv_proj"]
    assert (q.start,k.start,v.start) == (0,3584,4096)
    assert k.weight.rows(k.start,1)["file_offset"] == q.weight.offset+3584*3584
    single_kv = part(prefix+"k_proj","k_proj",table,rows=128,head_dim=128)
    assert rank_range(single_kv,0,2) == rank_range(single_kv,1,2) == (0,128,True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("standard",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    summary = {model:verify_plan(args.standard,model) for model in EXPECTED}
    controls(args.standard)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    print("PASS real Qwen3/Qwen2.5 headers, complete TP coverage, captured bytes, and negative controls")
