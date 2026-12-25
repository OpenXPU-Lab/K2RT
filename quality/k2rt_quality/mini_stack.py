# SPDX-License-Identifier: Apache-2.0
"""Short Stack corpus groups. Only the controller authorizes and closes a run."""
import hashlib
import math
from pathlib import Path
import struct
import sys

from . import mini, positions, precision as p
from .adapter import Rows
from .integrity import blob, canon, digest, document, require, sha, subset
from .kernel import Kernel
from .metrics import row


def owner(receipt,pins):
    folder = Path(__file__).resolve().parents[2]/"frameworks"/"ggml"/"model"
    require((folder/"review_corpus.py").is_file(),"missing corpus reader")
    before = sys.path[:]
    try:
        sys.path.insert(0,str(folder))
        import review_corpus
        require(Path(review_corpus.__file__).resolve()==folder/"review_corpus.py","wrong reader")
        return review_corpus.review(receipt,pins)
    finally:
        sys.path[:] = before


def inputs(pins,receipt,ids,first,raw):
    p.exact_fields(pins,("plan","model","input","contract","identity","receipt","hidden","scores"),
                   "corpus pins")
    for value in pins.values():
        digest(value)
    require(pins["model"]==p.MINI["q4"],"Mini Q4")
    report = document(receipt,pins["receipt"])
    plan = report["plan"]
    subset(report,dict(v="corpus",model=pins["model"],input=pins["input"],closed=True))
    subset(plan,dict(kind="corpus",edition="short",capacity=512,prefix=512,selection=0,dirty=0))
    subset(plan["source"],dict(m=128,layers=42,vocab=p.VOCAB))
    n = p.integer(plan["blocks"],1,12)
    p.integer(first,0,p.CHUNKS-n)
    require(sha(canon(plan).encode())==pins["plan"],"corpus plan")
    block_ids = blob(ids,pins["input"],2048*n)
    require(block_ids==raw[2048*first:2048*(first+n)],"Wiki group bytes or BOS")
    stats = owner(report,pins)
    subset(stats,dict(blocks=n,commits=4*n))
    require([e[0] for e in report["events"]]==([0]*4+[5])*(n-1)+[0]*4,"cut boundaries")
    return [block_ids[i:i+2048] for i in range(0,len(block_ids),2048)]


def python_row(data,label):
    values = row(data)
    peak = max(values)
    loss = None
    if label>=0:
        loss = (peak-values[label])+math.log(math.fsum(math.exp(x-peak) for x in values))
    return values.index(peak),loss


def score(data,label,kernel,check):
    if kernel is None:
        return python_row(data,label)
    top,loss = kernel.target(data,p.VOCAB,label)
    if check:
        t,z = python_row(data,label)
        require(t==top and (label<0 or math.isclose(loss,z,rel_tol=5e-12,abs_tol=5e-14)),
                "independent CPU score check")
    return top,loss


def scan(chunk,block,z,h,kernel):
    ids = struct.unpack("<512i",block)
    require(all(0<=i<p.VOCAB for i in ids),"token range")
    samples = {0,256,383,510,511}
    if chunk==510:
        samples.update((353,400,413,459))
    if chunk==99:
        samples.add(341)
    scores,hidden = hashlib.sha256(),hashlib.sha256()
    values = []
    for i in range(512):
        data = z.read()
        state = h.read()
        if kernel is not None and kernel.single is not None:
            kernel.target(state,2048,-1)
        else:
            row(state)
        scores.update(data)
        hidden.update(state)
        label = ids[i+1] if 256<=i<511 else -1
        top,loss = score(data,label,kernel,i in samples)
        if label>=0:
            values.append([top,loss])
    return dict(chunk=chunk,input=sha(block),scores=scores.hexdigest(),hidden=hidden.hexdigest(),
                hits=sum(t==ids[i+1] for i,(t,_) in enumerate(values,256)),values=values)


def packet(pins,first,blocks,records,helper):
    if helper is not None:
        digest(helper)
    hits = 0
    losses = []
    for c,(block,item) in enumerate(zip(blocks,records,strict=True),first):
        p.exact_fields(item,("chunk","input","hidden","scores","hits","values"),"block evidence")
        subset(item,dict(chunk=c,input=sha(block)))
        for key in ("hidden","scores"):
            digest(item[key])
        ids = struct.unpack("<512i",block)
        values = item["values"]
        require(type(values) is list and len(values)==p.ROWS,"block coverage")
        count = 0
        for i,pair in enumerate(values,256):
            require(type(pair) is list and len(pair)==2,"position")
            top,loss = pair
            count += p.integer(top,0,p.VOCAB-1)==ids[i+1]
            losses.append(p.number(loss))
        p.integer(item["hits"],count,count)
        hits += count
    summary = dict(first=first,blocks=len(blocks),targets=len(losses),top1_hits=hits,
                   nll_sum=math.fsum(losses),deploy=False)
    return dict(schema="mini.stack.v1",summary=summary,pins=pins,helper=helper,
                scored_logits=[256,510],label_offset=1,columns=["top1","target_nll"],blocks=records)


def capture(pins,receipt,ids,scores,hidden,first,sequence,helper=None):
    raw = blob(sequence,mini.SHAPE.sequence,4*p.TOKENS)
    blocks = inputs(pins,receipt,ids,first,raw)
    kernel = None if helper is None else Kernel(*helper)
    with positions.ordinary(scores).open("rb") as x, positions.ordinary(hidden).open("rb") as y:
        z,h = Rows(x,p.VOCAB,pins["scores"]),Rows(y,2048,pins["hidden"])
        records = [scan(c,b,z,h,kernel) for c,b in enumerate(blocks,first)]
        z.finish()
        h.finish()
    return packet(pins,first,blocks,records,None if helper is None else helper[1])


def _replay(path,pin,receipt,ids,raw):
    data = document(path,pin)
    first = data["summary"]["first"]
    blocks = inputs(data["pins"],receipt,ids,first,raw)
    rebuilt = packet(data["pins"],first,blocks,data["blocks"],data["helper"])
    require(canon(data)==canon(rebuilt),"group summary changed")
    return data


def replay(path,pin,receipt,ids,sequence):
    return _replay(path,pin,receipt,ids,blob(sequence,mini.SHAPE.sequence,4*p.TOKENS))


def overview(contract,helper,groups,blocks):
    ordered = sorted(blocks)
    missing = sorted(set(range(p.CHUNKS))-set(ordered))
    n = len(ordered)*p.ROWS
    require(n>0,"no completed blocks")
    sums = [math.fsum(blocks[c]["nll"][i] for c in ordered) for i in (0,1)]
    peak = max(ordered,key=lambda c:abs(blocks[c]["peak_signed_delta"]))
    totals = dict(targets=n,nll=sums,ppl=[math.exp(s/n) if s/n<math.log(sys.float_info.max)
                                        else None for s in sums],
                  stack_hits=sum(blocks[c]["hits"] for c in ordered),
                  peak_chunk=peak,peak_position=blocks[peak]["peak_position"],
                  peak_signed_delta=blocks[peak]["peak_signed_delta"],kl=None,top1_agreements=None)
    return dict(schema="mini.stack.coverage.v1",expected_blocks=p.CHUNKS,expected_targets=p.CHUNKS*p.ROWS,
                scored_logits=[256,510],tail_tokens=p.TOKENS%512,corpus=p.MINI["corpus"],sequence=mini.SHAPE.sequence,witness=mini.FULL,
                model=p.MINI["q4"],order=["legacy_cpu_q4_b512","stack_q4_4x128_all"],
                contract=contract,helper=helper,groups=sorted(groups),blocks=[blocks[c] for c in ordered],
                missing=missing,covered_blocks=len(ordered),complete=not missing,
                covered_metrics=totals,full_metrics=None if missing else totals,
                raw_scores_rechecked=False,implementation_isolated=False,deploy=False)


def collect(sequence,witness,groups,tables,previous=None):
    """Re-open every compact group. Historical shard boundaries need not match the new groups."""
    raw = blob(sequence,mini.SHAPE.sequence,4*p.TOKENS)
    sealed = document(witness,mini.FULL)
    seen = {}
    ledger = []
    history = {}
    for path,pin,receipt,ids in groups:
        data = _replay(path,pin,receipt,ids,raw)
        if not ledger:
            contract,helper = data["pins"]["contract"],data["helper"]
        require((data["pins"]["contract"],data["helper"])==(contract,helper),"mixed stack controls")
        meta = data["summary"]
        ledger.append([meta["first"],meta["blocks"],pin])
        for item in data["blocks"]:
            c = item["chunk"]
            require(c not in seen,"overlapping Stack blocks")
            first = max(i for i in p.STARTS if i<=c)
            if first not in history:
                history[first] = mini.reference_group(first,sealed,tables[first])
            base = history[first][c]
            ids_c = struct.unpack_from("<512i",raw,2048*c)
            losses = item["values"]
            delta = [z-base[i][1] for i,(_,z) in enumerate(losses,256)]
            peak = max(range(p.ROWS),key=lambda j:abs(delta[j]))
            q = math.fsum(pair[1] for pair in base.values())
            require(q==sealed["blocks"][c]["nll_q4"],"legacy block NLL")
            seen[c] = dict(chunk=c,nll=[q,math.fsum(z for _,z in losses)],
                           hits=sum(t==ids_c[i+1] for i,(t,_) in enumerate(losses,256)),
                           peak_position=256+peak,peak_signed_delta=delta[peak],
                           first_difference=next((256+i for i,d in enumerate(delta) if d!=0),None))
    require(ledger,"empty stack collection")
    if previous is not None:
        old = document(*previous)
        previous_groups = old["groups"]
        require(0<len(previous_groups)<len(ledger) and all(g in ledger for g in previous_groups),
                "unverified prior group or no progress")
        old_rows = {c:seen[c] for first,n,_ in previous_groups for c in range(first,first+n)}
        require(len(old_rows)==sum(g[1] for g in previous_groups) and
                canon(old)==canon(overview(contract,helper,previous_groups,old_rows)),"prior coverage changed")
    return overview(contract,helper,ledger,seen)


def public_scope():
    return dict(schema="mini.stack.summary.v1", cpu_summary=mini.PUBLIC_SHA,
                corpus=p.MINI["corpus"], sequence=mini.SHAPE.sequence, model=p.MINI["q4"],
                witness=mini.FULL, context=512, width=128, output="all",
                scored_logits=[256,510], targets_per_block=p.ROWS, tail_tokens=p.TOKENS%512,
                columns=["first","blocks","group_sha256","stack_nll","stack_hits"])


def check_projection(data):
    """Recompute target statistics only. Row agreement requires paired logits."""
    scope = public_scope()
    p.exact_fields(data,(*scope,"contract","helper","rows"),"public Stack summary")
    require(canon({k:data[k] for k in scope})==canon(scope),"Stack protocol")
    digest(data["contract"])
    if data["helper"] is not None:
        digest(data["helper"])
    cpu = document(mini.PUBLIC,mini.PUBLIC_SHA)
    mini.check_projection(cpu)
    rows = data["rows"]
    require(type(rows) is list and len(rows)==len(cpu["rows"]),"Stack coverage")
    seen = set()
    for row,old in zip(rows,cpu["rows"],strict=True):
        require(type(row) is list and len(row)==len(scope["columns"]) and
                canon(row[:2])==canon(old[:2]),"Stack group order")
        digest(row[2])
        require(row[2] not in seen,"reused group")
        seen.add(row[2])
        p.number(row[3])
        p.integer(row[4],0,old[1]*p.ROWS)
    n = p.CHUNKS*p.ROWS
    nll = [math.fsum(old[4] for old in cpu["rows"]),math.fsum(row[3] for row in rows)]
    require(nll[1]/n < math.log(sys.float_info.max),"invalid Stack perplexity")
    return dict(order=["legacy_cpu_q4_b512","stack_q4_4x128_all"],targets=n,
                nll=nll,ppl=[math.exp(x/n) for x in nll],stack_hits=sum(r[4] for r in rows),
                top1_agreements=None,kl=None,raw_scores_rechecked=False,deploy=False)


def project(seal):
    """Export only aggregate fields of a complete collect() result."""
    require(seal["complete"] is True and len(seal["blocks"])==p.CHUNKS,"incomplete Stack result")
    blocks = {r["chunk"]:r for r in seal["blocks"]}
    require(set(blocks)==set(range(p.CHUNKS)) and
            canon(seal)==canon(overview(seal["contract"],seal["helper"],seal["groups"],blocks)),
            "invalid Stack result")
    cpu = document(mini.PUBLIC,mini.PUBLIC_SHA)
    require(len(seal["groups"])==len(cpu["rows"]),"unexpected Stack grouping")
    rows = []
    for group,base in zip(seal["groups"],cpu["rows"],strict=True):
        require(canon(group[:2])==canon(base[:2]),"Stack group boundary")
        start,count,pin = group
        chunk = seal["blocks"][start:start+count]
        p.close(math.fsum(r["nll"][0] for r in chunk),base[4],"CPU shard loss")
        rows.append([start,count,pin,math.fsum(r["nll"][1] for r in chunk),
                     sum(r["hits"] for r in chunk)])
    result = dict(public_scope(),contract=seal["contract"],helper=seal["helper"],rows=rows)
    check_projection(result)
    return result
