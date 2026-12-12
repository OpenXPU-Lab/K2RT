"""Independent-request decoding on one fixed KL1 topology. Offline candidates only."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
from .lower import aligned,check

LOCAL = ("rope_k_append","cache_append","attention_scores","causal_softmax","attention_values")

@dataclass(frozen=True)
class Lane:
    slot: int
    past: int

def view(bank,off,size):
    return f"P:{bank}:{off}:{size}"

def parse(ptr):
    kind,bank,start,size=ptr.split(":")
    check(kind=="P","pointer expected")
    return int(bank),int(start),int(size)

class Cohort:
    """Share model and temporary arenas. One exclusive, stable history slot per live request."""
    def __init__(self, folder, pin, slots):
        self.folder=Path(folder)
        data=(self.folder/"plan.json").read_bytes()
        check(sha256(data).hexdigest()==pin,"unpinned plan")
        self.plan=spec=json.loads(data)
        check(spec["device_enabled"] is False and spec["schema"]=="k2rt.kl1.offline.v03" and
              type(slots) is int and 1<=slots<=28, "unsupported batch width")
        self.slots=slots
        layout=spec["placement"]
        check(not layout.get("last_logits_only"), "cohort needs a full-row template")
        self.capacity=layout["kv_tokens"]
        first,one=spec["steps"][:2]
        check(first["symbols"]["P"]==0 and one["symbols"]["T"]==1 and
              one["symbols"]["P"]==first["symbols"]["T"],"expected prefill and decode templates")
        self.templates=[]
        for step in first,one:
            raw=(self.folder/step["file"]).read_bytes()
            check(sha256(raw).hexdigest()==step["sha256"],"invalid source stream")
            self.templates.append([line.split("\t") for line in raw.decode("ascii").splitlines()[1:]
                                   if not line.startswith("A\t")])
        self.scores=aligned(self.capacity,16)*16*4
        self.arenas=[]
        for pd,(w,kv,temp,io) in enumerate(spec["arenas"]):
            self.arenas.append([w,kv*slots,temp*slots+2*self.scores if w else 0,io*slots])
            if w:
                check(max(self.arenas[-1])<1<<32 and sum(self.arenas[-1])+layout["reserve_per_active_pd"]
                      <=layout["budgets"][pd],"cohort exceeds local budget")
        self.header=["K2RT-V03-PLAN\t1"]+[f"A\t{pd}\t{k}\t{n}" for pd,row in enumerate(self.arenas)
                                         for k,n in enumerate(row) if n]
    def _history(self,pd,offset,lane,t):
        extent=self.plan["arenas"][pd][1]
        stride=self.capacity*1024
        check(offset%stride==0 and offset+stride<=extent,"history partition")
        return [1,lane.slot*extent+offset,(lane.past+t)*1024]
    def emit(self, lanes, *, prefill=False):
        check(0<len(lanes)<=self.slots and len({x.slot for x in lanes})==len(lanes),"duplicate owner")
        check(all(type(x.slot) is int and 0<=x.slot<self.slots and type(x.past) is int and
                  0<=x.past<self.capacity for x in lanes),"invalid history")
        if prefill:
            check(len(lanes)==1 and lanes[0].past==0,"prefill requires a fresh exclusive slot")
        idx=0 if prefill else 1
        step=self.plan["steps"][idx]
        width=len(lanes)
        t=step["symbols"]["T"]
        def general(arg):
            bank,off,n=parse(arg)
            if not bank:return arg
            check(bank in (2,3),"private KV requires local operation")
            return view(bank,off*width,n*width)
        def local(pd,op,pos,arg,i):
            lane=lanes[i]
            bank,off,size=parse(arg)
            if bank==1:return view(*self._history(pd,off,lane,t))
            # Allocate two independent padded buffers. The five local commands execute in order per lane.
            if (op=="attention_scores" and pos==2) or op=="causal_softmax" or (
                    op=="attention_values" and pos==0):
                prob=(op=="attention_values" or (op=="causal_softmax" and pos==1))
                return view(2,self.plan["arenas"][pd][2]*self.slots+int(prob)*self.scores,
                            aligned(lane.past+1,16)*64)
            check(bank in (2,3),"invalid row view")
            return view(bank,off*width+i*size,size)
        rows=[]
        layers={}
        def emit(*fields):rows.append("\t".join(map(str,fields)))
        lines=self.templates[idx]
        n=0
        while n<len(lines):
            kind,pd,*args=lines[n]
            pd=int(pd)
            if kind=="C":
                bank,off,target,b2,o2,size=map(int,args)
                emit(kind,pd,bank,off*width,target,b2,o2*width,size*width)
            else:
                check(kind=="K","unsupported scheduler command")
                symbol,*args=args
                op=symbol.removeprefix("k2rt_v03_")
                if prefill:
                    for j,arg in enumerate(args):
                        if arg.startswith("P:1:"):
                            args[j]=view(*self._history(pd,parse(arg)[1],lanes[0],t))
                    emit(kind,pd,symbol,*args)
                elif op=="rope_k_append":
                    for i,lane in enumerate(lanes):
                        for j,which in enumerate(LOCAL):
                            tag,owner,name,*values=lines[n+j]
                            check(tag=="K" and int(owner)==pd and name=="k2rt_v03_"+which,
                                  "attention region is not indivisible")
                            emit(tag,pd,name,*(local(pd,which,k,arg,i) for k,arg in enumerate(values[:-2])),
                                 "U:1",f"U:{lane.past}")
                    n+=len(LOCAL)-1
                else:
                    check(op in ("embed_q8","rms","add","silu_mul","gemv_q8","rope_q") and
                          args[-1]=="U:1","unsupported shared operation")
                    args=[general(a) if a.startswith("P:") else a for a in args]
                    if op=="embed_q8":
                        args[1]=view(3,parse(args[1])[1],aligned(width*4))
                    if op=="gemv_q8" and width>1:
                        symbol="k2rt_v03_gemm_q8"
                    emit(kind,pd,symbol,*args[:-1],f"U:{width}")
            if str(n) in step["layers"]:
                layers[str(len(rows)-1)]=step["layers"][str(n)]
            n+=1
        ports=[]
        for pd,io in enumerate(step["io"]):
            views={}
            for name,(bank,off,size) in io.items():
                if bank==1:
                    for i,lane in enumerate(lanes):
                        views[f"{i}/{name}"]=self._history(pd,off,lane,t)
                else:
                    views[name]=[bank,off*width,aligned(t*width*4) if name=="token_ids" else size*width]
            ports.append(views)
        raw=("\n".join(self.header+rows)+"\n").encode("ascii")
        return raw,dict(layers=layers,io=ports,slots=[x.slot for x in lanes],past=[x.past for x in lanes],
                        t=t*width,device_enabled=False,sha256=sha256(raw).hexdigest())


class ResidentBatch:
    """Single scheduler owner. Shared scratch allows exactly one uncommitted batch."""
    def __init__(self, compiler):
        self.compiler=compiler
        self.live={}
        self.serial=0
        self.pending=None
        self.failed=False

    def _ready(self):
        check(not self.failed and self.pending is None, "unfinished or quarantined execution")

    def _owns(self,key):
        return (type(key) is tuple and len(key)==2 and type(key[0]) is str and
                type(key[1]) is int and key in self.live)

    def open(self, name):
        self._ready()
        check(type(name) is str and name and all(x[0]!=name for x in self.live), "duplicate request")
        free=set(range(self.compiler.slots))-{x.slot for x in self.live.values()}
        check(free, "no private KV slot")
        self.serial+=1
        key=(name,self.serial)
        self.live[key]=Lane(min(free),0)
        return key

    def release(self, key):
        self._ready()
        check(self._owns(key),"stale request")
        del self.live[key]

    def begin(self, keys):
        self._ready()
        keys=tuple(keys)
        check(keys and all(self._owns(k) for k in keys),"unowned request")
        lanes=[self.live[k] for k in keys]
        fresh=any(l.past==0 for l in lanes)
        raw,meta=self.compiler.emit(lanes,prefill=fresh)
        ticket=object()
        width=meta["t"] if fresh else 1
        self.pending=(ticket,{k:Lane(l.slot,l.past+width) for k,l in zip(keys,lanes,strict=True)})
        return ticket,raw,meta

    def complete(self, ticket, *, confirmed):
        check(not self.failed and self.pending and self.pending[0] is ticket, "stale completion")
        if confirmed is not True:
            self.failed=True
            return
        self.live.update(self.pending[1])
        self.pending=None
