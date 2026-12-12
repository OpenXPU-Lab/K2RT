"""Whole-plan KL1 lowering. Inputs are live typed plans from the v0.2 compiler."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose

from compiler.v02.compiler import assign_slots


def check(ok, message):
    if not ok:
        raise ValueError(message)


def aligned(n, unit=64):
    return (n + unit - 1) // unit * unit


@dataclass(frozen=True)
class View:
    bank: int
    offset: int
    size: int

    def encode(self):
        return f"P:{self.bank}:{self.offset}:{self.size}"


def check_target(cfg):
    actual = (cfg.hidden, cfg.intermediate, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim)
    check(actual == (2048, 6144, 16, 2, 128, 128), "unsupported head or hidden layout")
    check(cfg.theta == 5000000 and isclose(cfg.epsilon, 1e-6, rel_tol=1e-7)
          and isclose(cfg.attention_scale, 128**-0.5), "numerical specialization differs")
    check(cfg.layers == 42 and cfg.vocab == 130560, "native session needs the 42-layer vocabulary layout")


def linear(plan, activation, weight, output, tokens):
    n, blocks, packet = plan.tensors[weight].shape
    k = blocks * 32
    check(packet == 34 and plan.tensors[weight].dtype == "u8" and
          plan.tensors[activation].dtype == plan.tensors[output].dtype == "f32" and
          plan.tensors[activation].shape == (tokens, k) and
          plan.tensors[output].shape == (tokens, n) and
          k in (2048, 6144) and n % 16 == 0 and 0 < n <= 130560,
          "unsupported packed projection")
    return "gemv_q8" if tokens == 1 else "gemm_q8", (weight, activation, output), (n, k, tokens)


def operations(plan, interface, cfg):
    """Yield (ordinal, entry, operands, scalar args). Cache outputs alias persistent state."""
    t, p = plan.symbols["T"], plan.symbols["P"]
    check(type(t) is int and type(p) is int and 1 <= t <= 28 and p >= 0 and
          p+t <= min(cfg.context, 131072), "KL1 specialization limit")
    check(plan.graph.identity == interface.graph.identity, "wrong model graph")
    q, kv, prefix = (t,16,128), (t+p,2,128), (p,2,128)
    scores, h = (16,t,t+p), (t,2048)
    shapes = {
        "embedding_q8": ((t,), (130560,64,34), h),
        "rms_norm": (h, (2048,), h), "add": (h,h,h),
        "silu_mul": ((t,6144),)*3, "rope": (q,(t,),q),
        "rope_cache_append": (prefix,(t,2,128),(t,),kv),
        "cache_append": (prefix,(t,2,128),kv),
        "attention_scores": (q,kv,scores), "causal_softmax": (scores,scores),
        "attention_values": (scores,kv,q),
    }
    for i, cmd in enumerate(plan.commands):
        op, inputs, outputs = cmd.kernel, cmd.inputs, cmd.outputs
        if op in shapes:
            tensors = [plan.tensors[n] for n in (*inputs,*outputs)]
            types = {"embedding_q8": ("i32","u8","f32"), "rope": ("f32","i32","f32"),
                     "rope_cache_append": ("f32","f32","i32","f32")}
            check(tuple(x.shape for x in tensors) == shapes[op] and
                  tuple(x.dtype for x in tensors) == types.get(op, ("f32",)*len(tensors)),
                  "unsupported KL1 shape or precision for "+op)
        if op in ("rope_cache_append", "cache_append"):
            axis = cmd.nodes[-1].attrs.get("axis", 0)
            check(type(axis) is int and axis == 0, "KL1 cache requires append on time axis")
        if op == "attention_scores":
            scale = cmd.nodes[0].attrs.get("scale")
            check(type(scale) in (int,float) and isclose(scale,128**-0.5,rel_tol=1e-9),
                  "unsupported KL1 score scale")
        if op == "causal_softmax":
            mask, softmax = cmd.nodes
            offset, axis = mask.attrs.get("offset", p), softmax.attrs.get("axis", -1)
            check(mask.op == "causal_mask" and softmax.op == "softmax" and
                  set(mask.attrs) <= {"offset"} and type(offset) is int and offset == p and
                  set(softmax.attrs) <= {"axis"} and type(axis) is int and axis == -1,
                  "unsupported causal mask or softmax axis")
        if op == "qkv_group":
            check(len(inputs) == 6 and len(outputs) == 3, "biased QKV needs another lowering")
            for j, out in enumerate(outputs):
                yield i, *linear(plan, *inputs[j*2:j*2+2], out, t)
            continue
        out, = outputs
        if op == "linear_q8":
            check(len(inputs) == 2, "bias is unsupported")
            yield i, *linear(plan, *inputs, out, t)
        elif op == "embedding_q8":
            ids, weight = inputs
            check(plan.tensors[weight].shape == (cfg.vocab, cfg.hidden // 32, 34), "embedding geometry")
            yield i, "embed_q8", (weight, ids, out), (cfg.vocab, cfg.hidden, t)
        elif op == "rms_norm":
            check(isclose(cmd.nodes[0].attrs["eps"], 1e-6, rel_tol=1e-7), "RMS epsilon")
            yield i, "rms", (*inputs, out), (t,)
        elif op in ("add", "silu_mul"):
            yield i, op, (*inputs, out), (t,)
        elif op in ("rope", "rope_cache_append"):
            attrs = cmd.nodes[0].attrs
            check(attrs["interleaved"] is True and attrs["rotary_dim"] == 128 and attrs["theta"] == cfg.theta,
                  "unsupported RoPE")
            check(inputs[-1] == "position_ids", "nonsequential position source")
            if op == "rope":
                yield i, "rope_q", (inputs[0], "@rope", out), (t,)
            else:
                yield i, "rope_k_append", (out, inputs[1], "@rope", out), (t,p)
        elif op == "cache_append":
            yield i, "cache_append", (out, inputs[1], out), (t,p)
        elif op in ("attention_scores", "attention_values", "causal_softmax"):
            yield i, op, (*inputs, out), (t,p)
        else:
            raise ValueError(f"no KL1 lowering for {op}")


def split_candidates(interface, plan, cfg, capacity, budgets, reserve):
    """Rank one-cut partitions, including both single-owner and reversed cases."""
    owners = {n:i for i,c in enumerate(plan.commands) for n in c.outputs}
    boundaries = [owners[n]+1 for n in interface.layer_outputs[:-1]]
    candidates = []
    for start in range(len(budgets)):
        for cut in [len(plan.commands), *boundaries]:
            domains = tuple(start if i < cut else 1-start for i in range(len(plan.commands)))
            weights = [set(), set()]
            cache = [0,0]
            for i,c in enumerate(plan.commands):
                pd = domains[i]
                weights[pd].update(n for n in c.inputs if n in plan.graph.constants)
                if c.kernel in ("rope_cache_append","cache_append"):
                    cache[pd] += capacity * cfg.kv_heads * cfg.head_dim * 4
            lower = [sum(aligned(plan.tensors[n].span_bytes) for n in weights[pd])+cache[pd] for pd in range(2)]
            if any(m and m+reserve > b for m,b in zip(lower,budgets)):
                continue
            # Without measured overlap, avoid a boundary when one rank has enough space.
            score = (len(set(domains)), max(m/b for m,b in zip(lower,budgets)), start, cut)
            candidates.append((score,domains))
    return sorted(candidates)


def layout(interface, plan, cfg, capacity, domains, last_row):
    t, p = plan.symbols["T"], plan.symbols["P"]
    cache = {name for pair in interface.cache_outputs for name in pair}
    selected = list(operations(plan,interface,cfg))
    width = [defaultdict(int),defaultdict(int)]
    views = [{},{}]
    outputs = {}
    intervals = [{},{}]
    sizes = {}
    copies = {}
    records = {}
    padded = {c.outputs[0] for c in plan.commands if c.kernel in ("attention_scores","causal_softmax")}
    for pd in sorted(set(domains)):
        views[pd]["@rope"] = View(3,0,512*t)
        width[pd][3] = 512*t
    for i, entry, operands, scalars in selected:
        pd = domains[i]
        for name in operands:
            if name == "@rope":
                continue
            desc = plan.tensors[name]
            check(desc.layout == "dense" and desc.offset == 0, "unsupported strided source")
            root = plan.root(name)
            nbytes = desc.span_bytes
            if root in padded:
                nbytes = 16*t*aligned(t+p,16)*4
            if root == "token_ids":
                nbytes = aligned(nbytes)
            if last_row and root == interface.output:
                nbytes = cfg.vocab * 4
            check(nbytes > 0, "zero byte kernel argument")
            if root in plan.graph.constants or root in cache or root in ("token_ids", interface.output):
                bank = 0 if root in plan.graph.constants else (1 if root in cache else 3)
                if root not in views[pd]:
                    views[pd][root] = View(bank,width[pd][bank],nbytes)
                    width[pd][bank] += aligned(capacity*cfg.kv_heads*cfg.head_dim*4 if bank==1 else nbytes)
                continue
            sizes[root] = nbytes
            if root in plan.commands[i].outputs:
                outputs[root] = pd
            check(root in outputs, "read before definition: "+root)
            if pd != outputs[root] and root not in intervals[pd]:
                copies.setdefault(i,[]).append((outputs[root],pd,root))
            first,_ = intervals[pd].get(root,(i,i))
            intervals[pd][root] = first,i
    for pd in sorted(set(domains)):
        slots, extents = assign_slots(intervals[pd], sizes.__getitem__)
        offsets = []
        for size in extents:
            offsets.append(width[pd][2])
            width[pd][2] += aligned(size)
        for name, idx in slots.items():
            views[pd][name] = View(2,offsets[idx],sizes[name])
    lines = []
    handoffs = []
    for i,entry,args,scalars in selected:
        pd = domains[i]
        for src,dst,name in copies.pop(i,[]):
            old,new = views[src][name],views[dst][name]
            check(old.bank == new.bank == 2 and old.size == new.size, "invalid stage copy")
            lines.append(("C",src,old.bank,old.offset,dst,new.bank,new.offset,old.size))
            handoffs.append(dict(source=src,destination=dst,root=name,logical_bytes=old.size))
        ptrs = [views[pd][plan.root(name)].encode() for name in args]
        if last_row and args[-1] == interface.output and t > 1:
            check(entry == "gemm_q8" and i == len(plan.commands)-1, "terminal projection required")
            hidden = views[pd][plan.root(args[1])]
            row = cfg.hidden * 4
            check(hidden.size == row*t, "wrong final hidden state")
            ptrs[1] = View(hidden.bank,hidden.offset+(t-1)*row,row).encode()
            entry = "gemv_q8"
            scalars = (cfg.vocab,cfg.hidden,1)
        lines.append(("K", pd, "k2rt_v03_"+entry, *ptrs, *(f"U:{n}" for n in scalars)))
        if plan.commands[i].outputs[-1] in interface.layer_outputs:
            records[len(lines)-1] = interface.layer_outputs.index(plan.commands[i].outputs[-1])
    check(len(handoffs) == len(set(domains))-1, "partition requires additional unplanned transfers")
    check(len(records)==cfg.layers, "missing diagnostic layer boundary")
    keep = set(plan.graph.constants) | cache | {"@rope","token_ids",interface.output}
    public = [{k:[v.bank,v.offset,v.size] for k,v in group.items() if k in keep} for group in views]
    return dict(commands=lines, layers=records, public=public, handoffs=handoffs, arenas=width,
                graph_plan=plan.identity, symbols=dict(plan.symbols), covered=len(set(i for i,*_ in selected)),
                graph_counts=dict(Counter(cmd.kernel for cmd in plan.commands)),
                launch_counts=dict(Counter(line[2].removeprefix("k2rt_v03_") for line in lines if line[0]=="K")))


def compile_sequence(checkpoint, interface, plans, capacity, budgets, reserve=32 << 20, *, last_row=False):
    cfg = checkpoint.config
    check_target(cfg)
    check(len(budgets)==2 and all(type(v) is int and v>0 for v in budgets) and
          type(reserve) is int and reserve >= 0 and type(capacity) is int and
          0 < capacity <= cfg.context, "invalid physical domain limits")
    check(plans and all(len(p.commands)==len(plans[0].commands) for p in plans), "plan sequence mismatch")
    past = 0
    for plan in plans:
        check(plan.symbols["P"] == past, "discontinuous past length")
        past += plan.symbols["T"]
    check(past <= capacity, "KV reservation insufficient")
    options = split_candidates(interface, plans[0], cfg, capacity, budgets, reserve)
    for score, domains in options:
        steps = [layout(interface,p,cfg,capacity,domains,last_row) for p in plans]
        arenas = [[max(step["arenas"][pd].get(bank,0) for step in steps) for bank in range(4)] for pd in (0,1)]
        if any(sum(sizes) and sum(sizes)+reserve > budget for sizes,budget in zip(arenas,budgets)):
            continue
        for step in steps:
            for pd,group in enumerate(step["public"]):
                for k,(bank,offset,_) in group.items():
                    if bank in (0,1):
                        check(steps[0]["public"][pd][k][:2]==[bank,offset], "unstable residency")
            check(step["covered"]==len(domains), "uncovered graph command")
        deployment = dict(ranked_feasible_lower_bounds=len(options),partition=score,
                          budgets=budgets,reserve_per_active_pd=reserve,kv_tokens=capacity)
        if last_row:
            deployment["last_logits_only"] = True
        return steps,arenas,deployment
    raise MemoryError("no feasible whole-model placement")


def export(directory, checkpoint, steps, arenas, deployment, checkpoint_sha):
    directory.mkdir(parents=True,exist_ok=False)
    allocations = [("A",pd,k,n) for pd,sizes in enumerate(arenas) for k,n in enumerate(sizes) if n]
    weights = {}
    for name,tensor in checkpoint.gguf.tensors.items():
        where = [(pd,group[name]) for pd,group in enumerate(steps[0]["public"]) if name in group]
        check(where and all(row[1][2] == tensor.nbytes for row in where), "unbound GGUF tensor "+name)
        weights[name] = dict(file_offset=tensor.offset,nbytes=tensor.nbytes,destinations=where)
    manifest = dict(schema="k2rt.kl1.offline.v03",device_enabled=False,weights_sha256=checkpoint_sha,
                    placement=deployment,arenas=arenas,weights=weights,steps=[])
    for i,step in enumerate(steps):
        name = f"step-{i:02d}.tsv"
        rows = [("K2RT-V03-PLAN",1),*allocations,*step["commands"]]
        data = "".join("\t".join(map(str,row))+"\n" for row in rows).encode("ascii")
        (directory/name).write_bytes(data)
        item = {k:v for k,v in step.items() if k not in ("commands","arenas","public")}
        item.update(file=name,sha256=sha256(data).hexdigest(),
                    io=[{k:v for k,v in group.items() if v[0]!=0} for group in step["public"]])
        manifest["steps"].append(item)
    (directory/"plan.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    return manifest
