"""Plan a single logical card before registering images or allocating HBM.

Cost coefficients are estimates in ns for the measured KL1 host-staged link.
Compare identical plane and reduction contracts only. Other topologies can
provide different caps and cost coefficients. The native owner must still
validate device grants, address apertures, and allocations at execution.
"""
from dataclasses import dataclass, asdict
from .commands import Launch, Copy, Wait
from .matrix import FC, TRIPLE, SCAN, require, compile_matrix
from . import fanout, split, stacked, wide, chunk_stack

@dataclass(frozen=True)
class Card:
    # Admission budgets, not a hardware capacity claim.
    budgets: tuple = (7680 << 20, 7680 << 20)
    weight_bytes_per_ns: int = 100
    staged_bytes_per_us: int = 1900
    copy_setup_ns: int = 18000
    submit_ns: int = 4000
    page_bytes: int = 131072

    def __post_init__(self):
        require(type(self.budgets) is tuple and len(self.budgets)==2 and
                all(type(x) is int and x>=0 for x in self.budgets) and
                all(type(x) is int and x>0 for x in (self.weight_bytes_per_ns,
                    self.staged_bytes_per_us,self.copy_setup_ns,self.submit_ns,self.page_bytes)),
                "invalid physical capacities or costs")

    @property
    def cutoff(self):
        # Two small sibling outputs plus a common input. Translate the cost
        # of setting up the transfers into the original Q8_0 weight bytes.
        return (3*self.copy_setup_ns*self.weight_bytes_per_ns*34+95)//96

def estimate(steps,caps,card):
    page=card.page_bytes
    need=[sum(((size+64+page-1)//page)*page for (owner,_),size in caps.items() if owner==pd)
          for pd in (0,1)]
    require(all(0<=key[0]<2 and 0<size<=(1<<32)-64 for key,size in caps.items()),"invalid physical extent")
    require(all(a<=b for a,b in zip(need,card.budgets)),"HBM budget")
    # Only a ranking score. Stream overlap is bounded by the slower branch.
    # A bridge in this backend is synchronous and requires both queues idle.
    score=moved=copies=launches=0
    for step in steps:
        lanes=[0,0]
        pending=set()
        for op in step.commands:
            if isinstance(op,Launch):
                pd=op.owner
                pending.add(pd)
                kind=op.kernel
                calls=op.arguments[-1] if kind in (FC,stacked.PRODUCT,wide.PRODUCT) else 1
                launches+=calls
                cost=calls*card.submit_ns
                if kind in (FC,stacked.PRODUCT,wide.PRODUCT):
                    weight=op.arguments[2].size
                    passes=calls if kind==wide.PRODUCT else 2 if kind==FC else 1
                    cost+=passes*weight//card.weight_bytes_per_ns
                elif kind==TRIPLE:
                    cost+=45000
                elif kind==SCAN:
                    cost+=10000
                elif kind in (stacked.REDUCE,wide.REDUCE) or kind.symbol=="k2rt_rect_sum":
                    cost+=18000
                lanes[pd]+=cost
            elif isinstance(op,Wait):
                require(op.owner in pending,"invalid fence")
                pending.remove(op.owner)
                # No submission after this host fence can start before it.
                lanes[1-op.owner]=max(lanes[1-op.owner],lanes[op.owner])
                if not pending:
                    score+=max(lanes)
                    lanes=[0,0]
            else:
                require(isinstance(op,Copy) and not pending and op.source.size==op.destination.size
                        and op.source.owner!=op.destination.owner,"unsafe bridge")
                size=op.source.size
                score+=max(lanes)+card.copy_setup_ns+1000*size//card.staged_bytes_per_us
                lanes=[0,0]
                moved+=size
                copies+=1
        require(not pending,"missing final fence")
        score+=max(lanes)
    return dict(rank_cost=score,page_rounded_buffers=need,bridge_bytes=moved,copies=copies,submissions=launches)

def plan(steps,caps,weights,packing,kernels,max_products,stack_terms,wide_terms,*,card=Card(),reuse=True,full_depth=False,rect_mode=None,merge=False,schedule=None,join_rows=False):
    """Try legal placements on one card without committing to either lane count."""
    require(stack_terms in (6,9) and wide_terms in (6,9),"unapproved matrix contract")
    table=[]
    feasible=[]
    variants=[("one",None,False),("parallel",0,False),("striped",0,True),
              ("cost-aware",card.cutoff,True),("siblings",card.cutoff,False)]
    if join_rows:
        # Also test wide-output sharding without imposing a depth cutoff.
        # Constants are split once, with scales shared across both slices.
        variants.append(("expansion",card.cutoff,True))
    for name,cutoff,shard in variants:
        try:
            graph,cap,wt,pk=steps,caps,weights,packing
            if cutoff is not None:
                graph,cap,wt,pk=fanout.partition(graph,cap,wt,pk,kernels,max_products,
                                                  min_peer_bytes=cutoff,shared_scales=True)
            lower=split.compile if shard else compile_matrix
            limits = dict(min_k=64, min_n=8192) if name=="expansion" else {}
            graph,cap,wt,pk=lower(graph,cap,wt,pk,kernels,6,reuse=reuse,**limits)
            graph,cap=stacked.transform(graph,cap,stack_terms,require_change=False,full_depth=full_depth)
            graph,cap,layout=chunk_stack.transform(graph,cap,stack_terms)
            graph,cap=wide.transform(graph,cap,wide_terms,require_change=False)
            # Every projection must use the requested term order.
            require(not any(isinstance(cmd,Launch) and cmd.kernel==FC for st in graph
                            for cmd in st.commands),"unstacked projection would change precision")
            if rect_mode:
                from .rect import compact
                graph,cap,wt,pk,layout=compact(graph,cap,wt,pk,layout,rect_mode)
            if merge:
                from . import merge7
                graph,cap,wt,pk,layout=merge7.transform(graph,cap,wt,pk,layout)
            if join_rows:
                graph=wide.join_rows(graph,cap)
            row=dict(name=name,**estimate(graph,cap,card))
        except ValueError as exc:
            table.append(dict(name=name,rejected=str(exc)))
            continue
        table.append(row)
        key=(row["rank_cost"],row["bridge_bytes"],sum(row["page_rounded_buffers"]))
        feasible.append((key,name,(graph,cap,wt,pk,layout)))
    if schedule is not None:
        feasible=[item for item in feasible if item[1]==schedule]
    require(feasible,"no eligible card schedule: "+str(table))
    # The estimates do not resolve close timings. Inside a 2% tie band
    # favor fewer bridge bytes, then smaller allocations.
    minimum=min(item[0][0] for item in feasible)
    near=[item for item in feasible if item[0][0]*100<=minimum*102]
    best=min(near,key=lambda item:(item[0][1:],item[0][0]))
    return (*best[2],dict(selected=best[1],requested=schedule,card=asdict(card),alternatives=table,tie_percent=2))
