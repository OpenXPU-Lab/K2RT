"""Import dense compressed-tensors W8A8 projections as K2RT range plans."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1, sha256
import json
from math import isfinite, prod
from pathlib import Path
import re
import struct
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "runtime/kv_cache"))
from placement import Arena, Domain, Layout

LOCK = json.loads((HERE / "models.lock.json").read_bytes())
MAX_HEADER = 100_000_000
TYPE_BYTES = {"I8": 1, "U8": 1, "BOOL": 1, "BF16": 2, "F16": 2,
              "I16": 2, "U16": 2, "F32": 4, "I32": 4, "U32": 4,
              "F64": 8, "I64": 8, "U64": 8}
SCALE_TYPES = {"F32", "BF16", "F16"}
SOURCES = {
    "vllm/model_executor/layers/linear.py":
        ("class QKVParallelLinear(", "self.tp_rank // self.num_kv_head_replicas"),
    "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py":
        ("ChannelQuantScaleParameter", "dtype=torch.float32", "output_dim=0"),
    "vllm/model_executor/models/qwen2.py":
        ('".q_proj": (".qkv_proj", "q")', "bias=True", "RowParallelLinear"),
    "vllm/model_executor/models/qwen3.py":
        ('"qkv_proj": ["q_proj", "k_proj", "v_proj"]', "bias=qkv_bias", "RowParallelLinear"),
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def data_json(data):
    value = json.loads(data, object_pairs_hook=object_pairs)
    need(isinstance(value, dict), "expected a JSON object")
    return value


def align64(n):
    return (n+63)//64*64


def positive(n):
    return type(n) is int and n > 0


def upstream(sdist):
    h = sha256()
    with sdist.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    version = LOCK["vllm"]["version"]
    need(h.hexdigest() == LOCK["vllm"]["sdist_sha256"], "unrecognized vLLM source archive")
    observed = {}
    with tarfile.open(sdist, "r|gz") as archive:
        for member in archive:
            key = member.name.removeprefix(f"vllm-{version}/")
            if key in SOURCES and member.name != key:
                need(member.isfile() and key not in observed, "invalid upstream source member")
                data = archive.extractfile(member).read()
                need(all(s.encode() in data for s in SOURCES[key]), f"upstream source contract: {key}")
                observed[key] = sha256(data).hexdigest()
    need(observed.keys() == SOURCES.keys(), "missing upstream importer references")
    return {"version": version, "archive_sha256": h.hexdigest(), "files": observed}


@dataclass(frozen=True)
class Tensor:
    name: str
    file: str
    dtype: str
    shape: tuple
    offset: int

    def rows(self, start, count):
        need(0 <= start < start+count <= self.shape[0], f"range outside {self.name}")
        stride = prod(self.shape[1:])*TYPE_BYTES[self.dtype]
        return {"tensor":self.name, "file":self.file, "source_dtype":self.dtype,
                "file_offset":self.offset+start*stride, "source_bytes":count*stride,
                "source_row_start":start, "source_row_bytes":stride}


def read_header(file, raw, size):
    need(2 <= len(raw) <= MAX_HEADER and raw[:1] == b"{", f"invalid header {file}")
    tensors, extents = {}, []
    for name, info in data_json(raw).items():
        if name == "__metadata__":
            need(isinstance(info, dict) and all(isinstance(v, str) for v in info.values()),
                 f"invalid metadata {file}")
            continue
        need(isinstance(info, dict) and set(info) == {"dtype", "shape", "data_offsets"},
             f"bad tensor metadata {name}")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        need(dtype in TYPE_BYTES and isinstance(shape, list) and all(positive(n) for n in shape)
             and isinstance(offsets, list) and len(offsets) == 2
             and all(type(x) is int and x >= 0 for x in offsets), f"bad tensor metadata {name}")
        lo, hi = offsets
        need(hi-lo == prod(shape)*TYPE_BYTES[dtype], f"bad tensor byte length {name}")
        extents.append((lo,hi))
        tensors[name] = Tensor(name, file, dtype, tuple(shape), 8+len(raw)+lo)
    end = 0
    for lo, hi in sorted(extents):
        need(lo == end, f"gap or overlap in {file}")
        end = hi
    need(tensors and 8+len(raw)+end == size, f"declared source file size differs for {file}")
    return tensors, {"size":size, "header_bytes":len(raw), "header_sha256":sha256(raw).hexdigest()}


def snapshot_header(path):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        need(len(prefix) == 8, f"short shard {path.name}")
        n, = struct.unpack("<Q", prefix)
        need(2 <= n <= MAX_HEADER, f"invalid file header length {path.name}")
        raw = stream.read(n)
        need(len(raw) == n, f"truncated header {path.name}")
    return read_header(path.name, raw, path.stat().st_size)


def source_directory(root, standard_model=None):
    sources, tensors, model, missing, published = {}, {}, None, [], {}
    if standard_model:
        model = LOCK["models"][standard_model]
        pins = data_json((root/"pins.json").read_bytes())
        pin, = [x for x in pins["models"] if x["repo"] == model["repo"] and x["revision"] == model["revision"]]
        raw_config = (root/f"{standard_model}-config.json").read_bytes()
        git_blob = sha1(b"blob "+str(len(raw_config)).encode()+b"\0"+raw_config).hexdigest()
        need(git_blob == model["files"]["config.json"], "configuration differs from pinned checkpoint")
        for file, expected in model["files"].items():
            if file.endswith(".safetensors"):
                lfs = pin["files"][file]["lfs"]
                need(lfs["sha256"] == expected, f"published identity differs: {file}")
                published[file] = {"size":lfs["size"], "published_sha256":expected}
        available = {p.name.removesuffix(".header.json"):p
                     for p in (root/standard_model).glob("*.safetensors.header.json")}
        need(available and available.keys() <= published.keys(), "unexpected or absent archived headers")
        for file,path in sorted(available.items()):
            shard, sources[file] = read_header(file,path.read_bytes(),published[file]["size"])
            need(not (tensors.keys() & shard.keys()), "duplicate tensor across shards")
            tensors.update(shard)
        missing = sorted(published.keys()-sources.keys())
    else:
        raw_config = (root/"config.json").read_bytes()
        for path in sorted(root.glob("*.safetensors")):
            shard, sources[path.name] = snapshot_header(path)
            need(not (tensors.keys() & shard.keys()), "duplicate tensor across shards")
            tensors.update(shard)
        index = root/"model.safetensors.index.json"
        named_shards = [re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", n) for n in sources]
        need(bool(sources) and (len(sources) == 1 and not any(named_shards) or index.is_file()),
             "missing shards or checkpoint index")
        if any(named_shards):
            need(all(named_shards) and len({m[1] for m in named_shards}) == 1
                 and {int(m[3]) for m in named_shards} == {len(sources)}
                 and {int(m[2]) for m in named_shards} == set(range(1,len(sources)+1)),
                 "numbered shard sequence is incomplete")
        if index.is_file():
            recorded = data_json(index.read_bytes()).get("weight_map")
            need(recorded == {name:t.file for name,t in tensors.items()}, "index and shard headers disagree")
    return data_json(raw_config), tensors, {
        "mode":"archived_headers" if standard_model else "local_snapshot_headers",
        "repo":model["repo"] if model else None, "revision":model["revision"] if model else None,
        "config_sha256":sha256(raw_config).hexdigest(), "headers":sources, "published_files":published,
        "missing_shards":missing, "tensor_payload_hashes_verified":False}


def validate_quant(config):
    quant = config.get("quantization_config", {})
    need(quant.get("quant_method") == "compressed-tensors" and quant.get("format") == "int-quantized"
         and quant.get("quantization_status") == "compressed" and quant.get("ignore") == ["lm_head"]
         and not any(quant.get(k) for k in ("sparsity_config", "transform_config", "kv_cache_scheme")),
         "unsupported compressed-tensors config or lm_head exclusion")
    groups = quant.get("config_groups", {})
    need(isinstance(groups, dict) and len(groups) == 1, "expected one dense Linear quantization group")
    group, = groups.values()
    need(group.get("targets") == ["Linear"] and group.get("output_activations") is None
         and group.get("format", "int-quantized") == "int-quantized", "unsupported Linear quantization group")
    for name, strategy, dynamic in (("weights","channel",False), ("input_activations","token",True)):
        q = group.get(name, {})
        need(q.get("num_bits") == 8 and q.get("type") == "int" and q.get("symmetric") is True
             and q.get("strategy") == strategy and q.get("dynamic") is dynamic
             and q.get("group_size") is None and q.get("block_structure") is None
             and q.get("actorder") in ((None,"static") if name == "weights" else (None,)),
             f"unsupported W8A8 {name}")


@dataclass(frozen=True)
class Part:
    role: str
    weight: Tensor
    scale: Tensor
    bias: Tensor | None
    start: int
    rows: int
    head_dim: int = 1


def part(prefix, role, table, start=0, rows=None, head_dim=1):
    w, s, b = (table.get(f"{prefix}.{key}") for key in ("weight", "weight_scale", "bias"))
    need(w and s and w.dtype == "I8" and len(w.shape) == 2 and w.shape[1] <= 131071,
         f"missing or incompatible INT8 weight/scale: {prefix}")
    n = w.shape[0]
    need(s.dtype in SCALE_TYPES and s.shape in ((n,), (n,1)), f"bad channel scale layout: {prefix}")
    need(b is None or (b.dtype in {"BF16","F32"} and b.shape == (n,)), f"bad bias layout: {prefix}")
    return Part(role,w,s,b,start,n if rows is None else rows,head_dim)


def qkv_sizes(config):
    q = config.get("num_attention_heads")
    kv = config.get("num_key_value_heads", q)
    h = config.get("hidden_size")
    need(all(positive(x) for x in (q,kv,h)) and q%kv == 0, "unsupported QKV head geometry")
    width = config.get("head_dim", None)
    if width is None:
        need(h%q == 0, "missing integral attention width")
        width = h//q
    need(positive(width), "invalid attention head width")
    return (q*width,kv*width,kv*width),width,h


def projections(config, table, partial):
    candidates, excluded = set(), set()
    for name,t in table.items():
        prefix, key = name.rsplit(".",1) if "." in name else ("",name)
        if "lm_head" in name.split("."):
            need(t.dtype != "I8" and key not in {"weight_scale","weight_zero_point"}, "quantized lm_head conflicts with ignore")
            excluded.add(name)
        elif key in {"weight_scale","weight_zero_point","input_scale","input_zero_point","weight_g_idx"}:
            need(key == "weight_scale", f"unsupported quantization parameter {name}")
            candidates.add(prefix)
        elif t.dtype == "I8":
            need(key == "weight", f"unexpected INT8 tensor: {name}")
            candidates.add(prefix)
        else:
            excluded.add(name)

    result, consumed, unresolved = {}, set(), []
    qkv = ("q_proj","k_proj","v_proj")
    groups = ((qkv,"qkv_proj"), (("gate_proj","up_proj"),"gate_up_proj"))
    for roles,fused in groups:
        suffixes = set(roles+(fused,))
        parents = sorted({p.rsplit(".",1)[0] if "." in p else "" for p in candidates
                          if p.split(".")[-1] in suffixes})
        for parent in parents:
            prefix = parent+"." if parent else ""
            fused_name = prefix+fused
            separate = [prefix+r for r in roles]
            present = set(separate)&candidates
            need(not (present and fused_name in candidates), f"mixed fused and separate tensors: {fused_name}")
            selected = {fused_name} if fused_name in candidates else present
            consumed.update(selected)
            if any(n+".weight" not in table or n+".weight_scale" not in table for n in selected) or (
                fused_name not in selected and len(selected) != len(roles)
            ):
                need(partial, f"incomplete projection: {fused_name}")
                unresolved.append(fused_name)
                continue
            if roles == qkv:
                sizes, dimension, hidden = qkv_sizes(config)
            else:
                dimension = 1
                hidden = config.get("hidden_size")
                size = config.get("intermediate_size")
                if not positive(size):
                    weight = table[(fused_name if fused_name in selected else separate[0])+".weight"]
                    need(weight.shape[0]%len(roles) == 0 or fused_name not in selected,
                         f"ambiguous fused output widths: {fused_name}")
                    size = weight.shape[0]//len(roles) if fused_name in selected else weight.shape[0]
                sizes = (size,)*len(roles)
            if fused_name in selected:
                parts = tuple(part(fused_name,r,table,sum(sizes[:i]),sizes[i],dimension)
                              for i,r in enumerate(roles))
                need(parts[0].weight.shape[0] == sum(sizes), f"wrong fused width: {fused_name}")
            else:
                parts = tuple(part(n,r,table,head_dim=dimension) for n,r in zip(separate,roles,strict=True))
                need(tuple(p.rows for p in parts) == sizes, f"wrong projection width: {fused_name}")
            need(len({p.weight.shape[1] for p in parts}) == 1
                 and (hidden is None or parts[0].weight.shape[1] == hidden)
                 and len({p.bias.dtype if p.bias else None for p in parts}) == 1,
                 f"nonuniform fused input or bias: {fused_name}")
            if roles == qkv:
                expected_bias = True if config.get("model_type") == "qwen2" else config.get("attention_bias")
                need(expected_bias is None or expected_bias is bool(parts[0].bias),
                     f"QKV bias differs from model config: {fused_name}")
            result[fused_name] = parts
    for prefix in sorted(candidates-consumed):
        if prefix+".weight" not in table or prefix+".weight_scale" not in table:
            need(partial, f"incomplete projection: {prefix}")
            unresolved.append(prefix)
        else:
            result[prefix] = (part(prefix,"linear",table),)
    if config.get("model_type") in {"qwen2","qwen3"}:
        layers = config.get("num_hidden_layers")
        need(positive(layers), "invalid model layer count")
        expected = {f"model.layers.{i}.{suffix}" for i in range(layers)
                    for suffix in ("self_attn.qkv_proj","self_attn.o_proj","mlp.gate_up_proj","mlp.down_proj")}
        absent = expected-result.keys()
        need(not absent or partial, f"missing expected model projections: {sorted(absent)}")
        widths, _, hidden = qkv_sizes(config)
        for name, parts in result.items():
            if name.endswith((".o_proj",".down_proj")):
                inner = widths[0] if name.endswith(".o_proj") else config.get("intermediate_size")
                need(parts[0].weight.shape == (hidden,inner) and parts[0].bias is None,
                     f"projection differs from model geometry: {name}")
            if name.endswith(".gate_up_proj"):
                need(not any(p.bias for p in parts), f"unexpected merged MLP bias: {name}")
        unresolved = sorted(set(unresolved)|absent)
    need(bool(result), "no W8A8 projections found")
    return result, unresolved, excluded


def rank_range(component, rank, tp):
    heads = component.rows//component.head_dim
    need(heads*component.head_dim == component.rows, "misaligned projection head")
    if component.role in {"k_proj","v_proj"} and heads < tp:
        need(tp%heads == 0, "cannot evenly replicate KV heads")
        return rank//(tp//heads)*component.head_dim, component.head_dim, True
    need(heads%tp == 0, f"cannot partition entire heads or output channels: {component.weight.name}")
    n = component.rows//tp
    return rank*n,n,False


def plan_projection(name, parts, rank, tp):
    inner = parts[0].weight.shape[1]
    logical, local = 0, 0
    segments = []
    for p in parts:
        start,count,replicated = rank_range(p,rank,tp)
        tensors = {"weight":p.weight.rows(p.start+start,count),
                   "scales":p.scale.rows(p.start+start,count)}
        if p.bias:
            tensors["bias"] = p.bias.rows(p.start+start,count)
        segments.append({"role":p.role,"rows":count,"logical_output_start":logical+start,
                         "rank_output_start":local,"replicated_kv":replicated,"sources":tensors})
        logical += p.rows
        local += count
    region_sizes = {"weight":("I8",local*inner), "scales":("F32",local*4)}
    if parts[0].bias:
        dtype = parts[0].bias.dtype
        region_sizes["bias"] = dtype, local*TYPE_BYTES[dtype]
    sizes, offset = {}, 0
    for key, (dtype,n) in region_sizes.items():
        sizes[key] = {"dtype":dtype,"relative_offset":offset,"logical_bytes":n,"allocated_bytes":align64(n)}
        offset += align64(n)
    return {"name":name, "rank":rank, "input_columns":inner, "full_output_rows":logical,
            "rank_output_rows":local,"regions":sizes,"segments":segments,"allocated_bytes":offset}


def compile_plan(config, table, source, capacities, reserves, tp=2, pd=0, allow_partial=False):
    need(type(tp) is int and tp in (1,2) and type(pd) is int and pd in (0,1),
         "expected TP=1 or TP=2 and a physical domain")
    need(tp == 1 or pd == 0, "--pd selects a target only with TP=1")
    need(len(capacities) == len(reserves) == 2, "expected two capacities and reserves")
    partial = bool(source["missing_shards"])
    need(not partial or allow_partial, f"missing checkpoint shards: {source['missing_shards']}")
    validate_quant(config)
    groups, unresolved, excluded = projections(config,table,partial)
    seen = [0,0]
    arenas = []
    placements = []
    for name, parts in sorted(groups.items()):
        for rank in range(tp):
            owner = rank if tp == 2 else pd
            shard = plan_projection(name,parts,rank,tp)
            shard.update(pd=owner,arena_offset=seen[owner])
            seen[owner] += shard["allocated_bytes"]
            placements.append(shard)
            arenas.append(Arena(f"{name}/rank{rank}", owner, shard["allocated_bytes"]))
    domains = tuple(Domain(capacity,0,reserve) for capacity,reserve in zip(capacities,reserves,strict=True))
    need(all(n <= d.capacity-d.reserve for n,d in zip(seen,domains,strict=True)),
         f"W8A8 plan exceeds local capacity: required {seen}, available {[d.capacity-d.reserve for d in domains]}")
    layout = Layout(domains,tuple(arenas))
    raw_counts = Counter()
    for shard in placements:
        for key, region in shard["regions"].items():
            raw_counts[key] += region["logical_bytes"]
    coverage = "complete" if config.get("model_type") in {"qwen2","qwen3"} else "header-discovered"
    return {"schema":1, "kind":"k2rt_w8a8_projection_plan", "checkpoint_source":source,
            "quantized_projection_coverage":"partial" if partial else coverage,
            "unresolved_projections":unresolved, "excluded_tensor_count":len(excluded),
            "excluded_lm_head_tensors":sorted(n for n in excluded if "lm_head" in n.split(".")),
            "lm_head_policy":"excluded, including tied embeddings",
            "full_checkpoint_hbm_admitted":False, "device_executed":False,
            "weight_type":"signed I8", "activation":"dynamic symmetric tokenwise I8",
            "scales":"one F32 per output channel", "weight_layout":"row-major [N,K]",
            "tp_size":tp, "tp_activation_policy":"full input on each participating output shard",
            "tp_outputs":"ordered gather by logical_output_start; replicated KV slices counted once",
            "arena_offsets":"per-domain byte accounting, device addresses assigned by the storage owner",
            "layout_fit":True,"domain_capacity_bytes":capacities,"domain_reserve_bytes":reserves,
            "domain_allocated_bytes":layout.resident, "domain_free_bytes":layout.free,
            "logical_bytes_including_tp_replication":dict(raw_counts),
            "projection_count":len(groups),"placements":placements}


def floats_from_storage(data,dtype):
    if dtype == "BF16":
        return [struct.unpack("<f",struct.pack("<I",x<<16))[0] for (x,) in struct.iter_unpack("<H",data)]
    return [x for (x,) in struct.iter_unpack("<e" if dtype == "F16" else "<f",data)]


def convert(data,key,dtype):
    if key == "weight":
        return data
    values = floats_from_storage(data,dtype)
    need(all(isfinite(x) and (key != "scales" or x > 0) for x in values),
         f"nonfinite or invalid projection {key}")
    if key == "scales" and dtype != "F32":
        return struct.pack(f"<{len(values)}f",*values)
    return data


def stage_projection(plan,root, name, rank, out):
    need(plan["checkpoint_source"]["mode"] == "local_snapshot_headers",
         "staging requires local safetensors files, not detached headers")
    matches = [p for p in plan["placements"] if p["name"] == name and p["rank"] == rank]
    need(len(matches) == 1, "unknown staged projection or rank")
    shard, = matches
    headers = plan["checkpoint_source"]["headers"]
    need(not out.exists(), "staging output already exists")
    files = {r["file"] for s in shard["segments"] for r in s["sources"].values()}
    observed = {}
    for file in files:
        observed[file] = (root/file).stat()
        need(snapshot_header(root/file)[1] == headers[file], f"source header changed: {file}")
    with TemporaryDirectory(dir=out.parent,prefix=".w8a8-") as temp:
        temp = Path(temp)
        artifacts = {}
        for key,region in shard["regions"].items():
            dest = temp/(key+"."+region["dtype"].lower())
            digest = sha256()
            with dest.open("xb") as output:
                for segment in shard["segments"]:
                    r = segment["sources"][key]
                    with (root/r["file"]).open("rb") as source:
                        source.seek(r["file_offset"])
                        left = r["source_bytes"]
                        while left:
                            n = min(left,1<<20)
                            block = source.read(n)
                            need(len(block) == n, f"short source range: {r['tensor']}")
                            block = convert(block,key,r["source_dtype"])
                            output.write(block)
                            digest.update(block)
                            left -= n
                need(output.tell() == region["logical_bytes"], "incorrect staged buffer length")
            artifacts[key] = {"file":dest.name,"sha256":digest.hexdigest(),"bytes":region["logical_bytes"]}
        for file, before in observed.items():
            after = (root/file).stat()
            need((after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns) ==
                 (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns),
                 f"source file changed during staging: {file}")
        staged = dict(shard,files=artifacts)
        (temp/"placement.json").write_text(json.dumps(staged,indent=2)+"\n",encoding="utf-8")
        temp.rename(out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="local checkpoint or archived standard evidence directory")
    parser.add_argument("out",type=Path)
    parser.add_argument("--sdist",type=Path,required=True)
    parser.add_argument("--standard-model",choices=tuple(LOCK["models"]))
    parser.add_argument("--capacities",nargs=2,type=int,required=True)
    parser.add_argument("--reserves",nargs=2,type=int,default=[0,0])
    parser.add_argument("--tp",type=int,choices=(1,2),default=2)
    parser.add_argument("--pd",type=int,choices=(0,1),default=0,help="target PD for TP=1")
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--stage",nargs=3,metavar=("PROJECTION","RANK","DIRECTORY"))
    args = parser.parse_args()
    need(not args.out.exists(),"plan output already exists")
    trusted = upstream(args.sdist)
    config, table, source = source_directory(args.source,args.standard_model)
    plan = compile_plan(config,table,source,args.capacities,args.reserves,args.tp,args.pd,args.allow_partial)
    plan["upstream_reference"] = trusted
    if args.stage:
        name,rank,directory = args.stage
        need(args.out.resolve() != Path(directory).resolve(), "plan and staging paths must differ")
        stage_projection(plan,args.source,name,int(rank),Path(directory))
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(plan,f,indent=2,ensure_ascii=False)
        f.write("\n")
