"""Compare memory and required host-staged traffic for explicit model deployment strategies."""
from pathlib import Path
import json
from runtime.kv_cache.capacity_v02 import estimate


def deployment(p,tokens,codec,*,requests,capacities,link_Bps):
    if (type(requests) is not int or requests<=0 or len(capacities)!=2 or
        any(type(n) is not int or n<=0 for n in (*capacities,link_Bps))):
        raise ValueError("invalid deployment scenario")
    row=estimate(p,tokens,codec)
    if not row["supported_by_position_config"]:
        return dict(rejected="model position limit",tokens=tokens)
    full=set(p["full_layers"]);L=p["layers"]
    if len(full)!=p["full_attention_layers"] or not full.issubset(range(L)):
        raise ValueError("metadata disagrees with observed attention layer indices")
    kv=row["kv_storage_with_padding_bytes"]//len(full)
    gdn=p["recurrent_state_f32"]//(L-len(full)) if L>len(full) else 0
    states=[kv if i in full else gdn for i in range(L)]
    layer_w=p["layer_weight_bytes"]
    total_w=p["weight_payload_bytes"]
    first=p["embedding_bytes"]
    last=total_w-sum(layer_w)-first+(first if p["tied_head"] else 0)
    logical_row=2*p["hidden"]  # explicit FP16 activation assumption in cost model
    results=[]
    def add(name,memory,message,**details):
        results.append(dict(strategy=name,lower_bound_local_bytes=memory,within_raw_budgets=all(
            m<=c for m,c in zip(memory,capacities)),cross_pd_logical_bytes_per_decode_step=message,
            host_dma_bytes_both_legs=2*message,link_only_ms=1000*message/link_Bps,**details))
    for pd in (0,1):
        m=[0,0];m[pd]=total_w+requests*sum(states);add("single-pd"+str(pd),m,0)
    left=(requests+1)//2;right=requests//2
    add("independent-requests",[total_w+left*sum(states),(total_w+right*sum(states)) if right else 0],0,
        requests_by_domain=[left,right])
    for start in (0,1):
        ranked=[]
        for cut in range(1,L):
            mem=[first+sum(layer_w[:cut])+requests*sum(states[:cut]),last+sum(layer_w[cut:])+requests*sum(states[cut:])]
            if start:mem.reverse()
            ranked.append((max(m/c for m,c in zip(mem,capacities)),cut,mem))
        _,cut,mem=min(ranked)
        add("layer-pipeline-start"+str(start),mem,logical_row*requests,first_layer_on_next_pd=cut,
            pipeline_fill_and_bubble_ms=None,tied_embedding_replicated=p["tied_head"])
    if len(full)==L and p["query_heads"]%2==0 and p["kv_heads"]%2==0:
        half=(total_w+1)//2 + requests*(sum(states)+1)//2
        # Two row-parallel linears per layer; two participants exchange one full hidden vector each.
        add("tensor-parallel-ideal",[half,half],2*2*L*logical_row*requests,
            lower_bound_excludes_replicated_norms_and_workspace=True,
            collective="two uncompressed two-rank reductions per layer, sum of both directions")
    return dict(tokens=tokens,active_requests=requests,assumed_effective_end_to_end_Bps=link_Bps,strategies=results,
                compute_times_ms=None,p2p=None,extra_reservations="SDK, actual temporaries, code and allocator overhead excluded",
                hybrid="layer and tensor partitioning within one stage needs at least one additional rank for disjoint two-rank stages; time-sharing these two ranks has no measured compute schedule")


def expert_transfer(experts,owners,hidden,rows=1,element_bytes=4,source=0,merge=0):
    """One routed token group, with local per-domain expert reduction before returning its partial sum."""
    if (any(type(n) is not int or n<=0 for n in (rows,hidden,element_bytes)) or not experts or
        any(type(n) is not int or n<0 or n>=len(owners) for n in experts) or
        any(type(pd) is not int or pd not in (0,1) for pd in (*owners,source,merge))):
        raise ValueError("invalid expert placement")
    consumers={owners[i] for i in experts};span=rows*hidden*element_bytes
    fanout=span*len(consumers-{source});fan_in=span*len(consumers-{merge})
    return dict(input_route_bytes=fanout,output_partial_bytes=fan_in,combined_host_dma_bytes=2*(fanout+fan_in),
                execution="placement arithmetic only",partial_sum_order_requires_numerical_validation=True)


def report(expert_receipt=None):
    profiles=json.loads(Path(__file__).with_name("model_profiles.json").read_bytes())
    scenarios={name:[deployment(p,ctx,"q8_0",requests=n,capacities=(8455716864,8455716864),link_Bps=rate)
                    for ctx in (4096,200000) for n in (1,2) for rate in (523000000,785000000,4000000000)]
               for name,p in profiles.items()}
    result = {"models": scenarios}
    if expert_receipt is not None:
        case = expert_receipt["cases"][0]
        ids = expert_receipt["expert_ids"]
        rows = case["rows"]
        hidden, remainder = divmod(case["comparison"]["final"]["values"],rows)
        if not expert_receipt["passed"] or remainder or hidden < 1:
            raise ValueError("invalid routed expert replay")
        owners = [i % 2 for i in range(max(ids) + 1)]
        result["routed_qwen"] = dict(ids=ids, rows=rows, hidden=hidden, assumed_placements={
            "local": expert_transfer(ids,[0]*len(owners),hidden,rows),
            "alternating": expert_transfer(ids,owners,hidden,rows),
        })
    return result


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--expert-receipt",type=Path)
    receipt = parser.parse_args().expert_receipt
    print(json.dumps(report(json.loads(receipt.read_bytes()) if receipt else None),indent=2))
