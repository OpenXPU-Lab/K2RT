"""Bind packed layer storage, joint Q8 pages and phase workspaces to separate local address ranges."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
import struct

from .gguf_plan import align, plan
from runtime.kv_cache.placement import Layout, Arena, Domain

PAGE = 256
PITCH = 576
ROW_BYTES = 4 * PITCH
APERTURE = 1 << 32


@dataclass(frozen=True)
class Region:
    name: str
    kind: str
    pd: int
    segment: int
    offset: int
    size: int
    source: int | None = None


def workspace(catalog, chunk):
    """One chunk per PD. Reuse storage between attention, recurrence, MLP, and the final projection."""
    f = catalog["fields"]
    hidden = f["qwen35.embedding_length"]
    ffn = f["qwen35.feed_forward_length"]
    inner = f["qwen35.ssm.inner_size"]
    groups = f["qwen35.ssm.group_count"]
    state = f["qwen35.ssm.state_size"]
    channels = inner + 2*groups*state
    vocab = next(t["shape"][1] for t in catalog["directory"] if t["name"]=="output.weight")
    # Resident input/output plus a spare residual, a single chunk crossing the cut.
    common = {"residual_ping_pong":2*chunk*hidden*4,"normalization":chunk*hidden*4,
              "boundary_staging":chunk*hidden*4}
    phases = {
        "gdn":{"qkv_and_convolution":2*channels*chunk*4, "gate_and_out":2*chunk*inner*4,
               "alpha_beta":2*chunk*f["qwen35.ssm.time_step_rank"]*4},
        "attention":{"gated_q":chunk*2*24*256*4, "kv_f32":chunk*2*4*256*4,
                     "joint_q8":chunk*ROW_BYTES, "query_pairs":64+chunk*12*PITCH+128,
                     "query_result":chunk*24*256*4+128},
        "ffn":{"gate_up_product":3*chunk*ffn*4},
        "head":{"last_row_logits":vocab*4},
    }
    # Explicit streaming decode window for two 128-output FP32 weight panels.
    common["decoded_panels"] = 2*128*max(hidden,ffn,channels)*4
    high = max(sum(align(n,64) for n in row.values()) for row in phases.values())
    common["phase_scratch"] = high
    return common,phases


def describe(catalog, lengths, budgets, reserve, chunk, *, checkpoint_recurrence=True):
    if not lengths or any(type(t) is not int or not 1<=t<=200192 for t in lengths):
        raise ValueError("invalid per-sequence position budgets")
    if type(chunk) is not int or not 1<=chunk<=128:
        raise ValueError("chunk must fit the 128-query implementation")
    if len(budgets)!=2 or len(reserve)!=2 or any(b<=r for b,r in zip(budgets,reserve)):
        raise ValueError("two physical domains required")
    domains = tuple(Domain(b,0,r) for b,r in zip(budgets,reserve,strict=True))
    initial = plan(catalog,max(lengths),list(budgets),list(reserve))
    f = catalog["fields"]
    if (f["qwen35.attention.head_count"],f["qwen35.attention.head_count_kv"],
        f["qwen35.attention.key_length"],f["qwen35.attention.value_length"]) != (24,4,256,256):
        raise ValueError("unsupported joint-row shape")
    common,phases = workspace(catalog,chunk)
    entries = []
    offsets = {t["name"]:catalog["data_offset"]+t["offset"] for t in catalog["directory"]}
    layers = f["qwen35.block_count"]
    for a in initial["assignments"]:
        name,kind,n = a["name"],a["kind"],a["bytes"]
        layer = int(name.split(".")[1]) if name.startswith(("blk.","state.")) else (
            -1 if name=="token_embd.weight" else layers)
        if kind=="weight":
            entries.append((layer,name,kind,n,offsets[name]))
        elif kind=="gdn_f32":
            for seq in range(len(lengths)):
                entries.append((layer,f"seq{seq}.{name}",kind,n,None))
                if checkpoint_recurrence:
                    entries.append((layer,f"seq{seq}.rollback.{name}","gdn_rollback",n,None))
    for layer in initial["kv_layers"]:
        for seq,tokens in enumerate(lengths):
            pages = align(tokens,PAGE)//PAGE
            extent = pages*PAGE*ROW_BYTES+align(pages*4,64)+128
            entries.append((layer,f"seq{seq}.kv.{layer}","paged_kv",extent,None))
    # Rank the cuts with padded pages, rollback and working storage already charged.
    sizes = Counter()
    for layer,_,_,n,_ in entries:
        sizes[layer] += align(n,64)
    work_bytes = sum(align(n,64) for n in common.values())
    options = []
    for cut in range(1,layers):
        usage = [sum(n for i,n in sizes.items() if (i>=cut)==bool(pd))+work_bytes for pd in (0,1)]
        for first in (0,1):
            used = usage[::-1] if first else usage
            fill = max(v/(d.capacity-d.reserve) for v,d in zip(used,domains,strict=True))
            options.append((fill,cut,first))
    fill,cut,first = min(options)
    if fill>1:
        raise MemoryError("per-domain steady state and rollback reservations do not fit")
    def pd_for(layer):
        return first ^ int(layer>=cut)
    regions = []
    capacity = [[],[]]
    def put(pd,name,kind,n,src=None):
        if type(n) is not int or not 0<n<=APERTURE//2:
            raise ValueError("range exceeds a local aperture")
        spans = capacity[pd]
        # Keep headroom for a nonzero base within each DMA aperture.
        if not spans or spans[-1]+align(n,64)>APERTURE//2:
            spans.append(0)
        regions.append(Region(name,kind,pd,len(spans)-1,spans[-1],n,src))
        spans[-1] += align(n,64)
    for layer,name,kind,n,source in sorted(entries):
        put(pd_for(layer),name,kind,n,source)
    for pd in (0,1):
        for key,n in common.items():
            put(pd,f"workspace.{pd}.{key}","workspace",n)
    allocations = tuple(Arena(r.name,r.pd,align(r.size,64)) for r in regions)
    layout = Layout(domains,allocations)
    totals = [Counter(),Counter()]
    for r in regions:
        totals[r.pd][r.kind] += align(r.size,64)
    pages = []
    for r in regions:
        if r.kind != "paged_kv":
            continue
        seq = int(r.name.split(".")[0][3:])
        count = align(lengths[seq],PAGE)//PAGE
        table_size = align(count*4,64)
        pages.append(dict(name=r.name,pd=r.pd,segment=r.segment,table_offset=r.offset+64,
                          data_offset=r.offset+64+table_size,page_bytes=PAGE*ROW_BYTES,logical_pages=count,
                          last_page_live=(lengths[seq]-1)%PAGE+1,table_bytes=table_size))
    return dict(schema="k2rt.paged.placement.v03",phase="offline planning",physical_allocations=0,
                model_header_sha256=catalog["header_sha256"],local_capacities=budgets,reserve=reserve,
                positions=lengths,chunk=chunk,cut=cut,first_pd=first,regions=[asdict(r) for r in regions],
                segment_bytes=capacity,total_by_kind=totals,unassigned_after_reserve=layout.free,
                pages=pages,workspace_bytes_by_role=common,overlaid_phase_members=phases,
                assumptions=["External reserve covers code, SDK and allocator costs, actual peaks pending.",
                             "Local segments require independently checked aperture-aligned placement.",
                             "Each PD processes one chunk at a time. Only the last row produces logits.",
                             "Streamed two-panel weight expansion and tiled attention. No full expansion."])


def emit_tables(result, folder):
    """Materialize packed page IDs. The bridge adds the table extent to its local arena base."""
    folder.mkdir(parents=True,exist_ok=False)
    for entry in result["pages"]:
        count = entry["logical_pages"]
        raw = struct.pack(f"<{count}I",*range(count)).ljust(entry["table_bytes"],b"\0")
        entry.update(table_sha256=sha256(raw).hexdigest())
        (folder/(entry["name"]+".u32le")).write_bytes(raw)
    (folder/"placement.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


def bind_segments(result, bases):
    """Resolve allocator-provided bases; addresses are never interchangeable across PDs."""
    if len(bases)!=2:
        raise ValueError("expected two domain base lists")
    resolved = {}
    for pd,(values,sizes) in enumerate(zip(bases,result["segment_bytes"],strict=True)):
        intervals = []
        for base,size in zip(values,sizes,strict=True):
            if (type(size) is not int or not 0<size<=APERTURE//2 or size%64 or
                    type(base) is not int or base <= 0 or base%64 or base+size>1<<64 or
                    base//APERTURE != (base+size-1)//APERTURE):
                raise ValueError("invalid allocator base or DMA aperture crossing")
            intervals.append((base,base+size))
        intervals.sort()
        if any(left[1]>right[0] for left,right in zip(intervals,intervals[1:])):
            raise ValueError("overlapping local arenas")
    cursor = [[0]*len(v) for v in bases]
    for r in result["regions"]:
        pd,seg = r["pd"],r["segment"]
        if (any(type(r[k]) is not int for k in ("pd","segment","offset","size")) or
                pd not in (0,1) or not 0<=seg<len(bases[pd]) or r["size"]<=0 or
                r["offset"]!=cursor[pd][seg] or r["name"] in resolved):
            raise ValueError("invalid local region or duplicate")
        cursor[pd][seg] += align(r["size"],64)
        resolved[r["name"]] = (pd,bases[pd][seg]+r["offset"],r["size"])
    if cursor!=result["segment_bytes"]:
        raise ValueError("incomplete address coverage")
    return resolved


def append_ranges(page, start, count, mapping):
    """Return coalesced device offsets by KV group; row order follows query_tile.inc."""
    slots = page["logical_pages"]
    if (type(slots) is not int or not 1<=slots<=782 or
            type(page["last_page_live"]) is not int or not 1<=page["last_page_live"]<=PAGE or
            type(page["data_offset"]) is not int or page["data_offset"]<0 or page["data_offset"]%64 or
            page["data_offset"]+slots*PAGE*ROW_BYTES > APERTURE//2):
        raise ValueError("invalid page geometry")
    if len(mapping)!=slots or any(type(x) is not int for x in mapping) or sorted(mapping)!=list(range(slots)):
        raise ValueError("page table is not a private physical permutation")
    if (type(start) is not int or type(count) is not int or start<0 or not 1<=count<=128 or
            start+count>(slots-1)*PAGE+page["last_page_live"]):
        raise ValueError("append exceeds request or chunk")
    spans = []
    while count:
        logical,index = divmod(start,PAGE)
        n = min(PAGE-index,count)
        for group in range(4):
            offset = page["data_offset"]+((mapping[logical]*4+group)*PAGE+index)*PITCH
            spans.append((start,group,offset,n*PITCH))
        count -= n
        start += n
    return spans


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--positions",type=int,nargs="+",default=[200004])
    parser.add_argument("--budgets",type=int,nargs=2,default=[8455716864]*2)
    parser.add_argument("--reserve",type=int,nargs=2,default=[512<<20]*2)
    parser.add_argument("--chunk",type=int,default=128)
    args = parser.parse_args()
    desc = describe(json.loads(args.catalog.read_bytes()),args.positions,args.budgets,args.reserve,args.chunk)
    emit_tables(desc,args.output)
    print("per-domain spare bytes",desc["unassigned_after_reserve"])
