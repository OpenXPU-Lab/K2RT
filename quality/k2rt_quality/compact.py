# SPDX-License-Identifier: Apache-2.0
"""Private row evidence. External commitments and upstream closure are mandatory."""
import math
import os
import struct
from contextlib import ExitStack

from . import adapter, kv
from .contracts import MODELS
from .integrity import blob, canon, digest, document, require, sha
from .metrics import distribution, row
from .partition import standard_rows, standard_schedule


class Inventory:
    """Provide row commitments to the same event verifier used on the live streams."""
    def __init__(self, rows, key):
        self.it = iter(rows)
        self.key = key

    def take(self):
        item = next(self.it, None)
        require(type(item) is dict, "missing row")
        digest(item[self.key])
        return item[self.key]

    def finish(self):
        require(next(self.it, None) is None, "extra row")


def schedule(pins, receipt, path):
    kind = pins["kind"]
    graph = kind == "graph"
    extra = {"plan","hidden"} if graph or kind=="wide" else set()
    if graph and receipt["plan"]["selection"]==kv.FULL_LAST:
        extra.add("program")
    require(kind in ("graph", "cpu", "standard", "wide") and set(pins) == {
        "kind","identity","contract","input","receipt","model","scores",*extra}, "capture fields")
    for name in pins.keys()-{"kind"}:
        digest(pins[name])
    if kind!="standard":
        for name in ("model","input"):
            require(pins[name] == receipt[name], name)
    if kind=="wide":
        from .wide import schedule as wide_schedule
        vocab,size,route = wide_schedule(pins,receipt)
        labels = [("prefill",i) for i in range(size)]
        dirty = 0
    elif graph:
        plan = receipt["plan"]
        capacity = plan.get("capacity",256)
        fields = {"prefix","selection","dirty","source"}
        if capacity==512:
            fields.add("capacity")
        require(set(plan)==fields and sha(canon(plan).encode()) == pins["plan"], "Stack plan")
        p, mode, dirty = (plan[k] for k in ("prefix","selection","dirty"))
        layers, vocab = (plan["source"][k] for k in ("layers","vocab"))
        require(any((pins["model"],layers,vocab) == (m[1],m[6],m[4])
                    for m in (MODELS["m"],MODELS["t"])), "model geometry")
        events = list(kv.walk(p,mode,dirty,layers,capacity=capacity))
        size = p+6+dirty*6
        labels = [(e["stage"],i) for e in events if e["stage"]!="cut"
                  for i in range(e["pos"]+e["width"]-kv.saved_rows(e),e["pos"]+e["width"])]
        route = [kind,capacity,64,p,mode,dirty]
    else:
        if kind=="standard":
            _,p,mode,vocab,positions = standard_schedule(pins["model"],receipt)
            route = receipt["request"][:6]
        else:
            _,p,mode,vocab,positions = standard_rows(receipt)
            require(receipt["sha256"] == pins["scores"], "CPU scores")
            route = receipt["receipt"]["request"][:6]
        size = max(positions)+1
        labels = [("prefill" if i<p else "teacher",i) for i in positions]
        dirty = 0
    raw = blob(path,pins["input"],4*size)
    ids = struct.unpack("<%di"%size,raw)
    require(all(0<=i<vocab for i in ids), "token range")
    if dirty:
        require(ids[p:p+6] != ids[p+6:], "identical dirty tail")
        raw, ids = raw[:-24], ids[:-6]
    return vocab, route, sha(raw), [(stage,i,ids[i+1] if stage!="dirty" and i+1<len(ids)
                                    else None) for stage,i in labels]


def graph_inventory(pins, receipt, ids, hidden, scores):
    """Replay an externally sealed inventory without assigning any numerical values."""
    require(pins["kind"]=="graph" and type(hidden) is type(scores) is list, "graph hashes")
    _, route, sequence, labels = schedule(pins,receipt,ids)
    rows = [dict(hidden=h,scores=z) for h,z in zip(hidden,scores,strict=True)]
    plan = receipt["plan"]
    cfg = dict(pins,**plan,layers=plan["source"]["layers"],vocab=plan["source"]["vocab"])
    records = adapter.convert(cfg,receipt,Inventory(rows,"hidden"),Inventory(rows,"scores"))
    hashes = kv.inspect(cfg,records)
    require(list(hashes)==[(s,i) for s,i,_ in labels], "position ledger")
    return route,sequence,hashes


def inspect(pins, receipt, ids, rows):
    vocab, route, sequence, labels = schedule(pins,receipt,ids)
    graph = pins["kind"]=="graph"
    require(type(rows) is list and len(rows)==len(labels), "inventory extent")
    if graph:
        graph_inventory(pins,receipt,ids,[r["hidden"] for r in rows],[r["scores"] for r in rows])
    selected = {}
    for j,((stage,pos,target),item) in enumerate(zip(labels,rows,strict=True)):
        require(set(item)=={"stage","pos","hidden","scores","top","nll","target"} and
                canon([item[k] for k in ("stage","pos","target")])==canon([stage,pos,target]),
                f"label at {j}")
        if not graph:
            digest(item["scores"])
            if pins["kind"]=="wide":
                digest(item["hidden"])
            else:
                require(item["hidden"] is None, "unexpected hidden")
            if pins["kind"]=="cpu":
                require(receipt["hashes"][j]==item["scores"], f"CPU row at {pos}")
        top, loss = item["top"], item["nll"]
        require(type(top) is int and 0<=top<vocab, "Top1")
        if target is None:
            require(loss is None, "unlabelled")
        else:
            require(type(loss) is float and math.isfinite(loss) and loss>=0, "NLL")
        if stage in ("prefill","teacher"):
            selected[pos] = item
        elif stage in ("replay","restore"):
            require(canon(dict(item,stage="teacher"))==canon(selected[pos]), "replay metrics")
    scored = [r for r in selected.values() if r["target"] is not None]
    summary = dict(route=route,sequence=sequence,returned=len(rows),unique_rows=len(selected),
                   targets=len(scored),hits=sum(r["top"]==r["target"] for r in scored),
                   nll_sum=math.fsum(r["nll"] for r in scored),replay_checked=graph,
                   physical_kv_verified=False,deploy=False,price=None)
    if pins["kind"]=="wide":
        from .wide import window
        summary["standard"] = window(scored[256:]) if len(selected)==512 else None
    return summary, selected


def capture(pins, receipt_path, ids, scores, hidden=None):
    receipt = document(receipt_path,pins["receipt"])
    vocab, _, _, labels = schedule(pins,receipt,ids)
    require((hidden is not None)==(pins["kind"] in ("graph","wide")), "hidden stream")
    rows = []
    with ExitStack() as stack:
        if hidden is not None:
            h = adapter.Rows(stack.enter_context(hidden.open("rb")),2048,pins["hidden"])
        z = adapter.Rows(stack.enter_context(scores.open("rb")),vocab,pins["scores"])
        for stage,pos,target in labels:
            data = z.read()
            values = row(data)
            if target is None:
                loss,top = None,values.index(max(values))
            else:
                _,loss,top = distribution(values,target)
            rows.append(dict(stage=stage,pos=pos,scores=sha(data),top=top,target=target,
                             nll=loss,hidden=h.take() if hidden is not None else None))
        z.finish()
        if hidden is not None:
            h.finish()
    result,_ = inspect(pins,receipt,ids,rows)
    return dict(schema="private.rows.v1",pins=pins,rows=rows,summary=result)


def replay(path, pin, receipt_path, ids):
    data = document(path,pin)
    pins = data["pins"]
    receipt = document(receipt_path,pins["receipt"])
    result, selected = inspect(pins,receipt,ids,data["rows"])
    require(canon(data)==canon(dict(schema="private.rows.v1",pins=pins,
                                    rows=data["rows"],summary=result)), "compact summary")
    return pins,result,selected


def publish(path, data):
    payload = canon(data).encode()
    require(len(payload)<1<<20, "evidence size")
    with open(path,"xb",opener=lambda name,flags: os.open(name,flags,0o600)) as out:
        require(out.write(payload)==len(payload), "short evidence")
    return sha(payload)


def selected_row(record,pos,path,field):
    """Reopen only the chosen row of a table, or its byte-identical retained slice."""
    pins,summary,index = record
    require(field in ("hidden","scores") and pos in index, "shared position")
    value = index[pos][field]
    digest(value)
    vocab = next(m[4] for m in MODELS.values() if pins["model"]==m[1])
    stride = 4*(2048 if field=="hidden" else vocab)
    size = path.stat().st_size
    require(size in (stride,stride*summary["returned"]), "selected table extent")
    with path.open("rb") as fp:
        if size>stride:
            fp.seek(list(index).index(pos)*stride)
        data = fp.read(stride)
    require(len(data)==stride and sha(data)==value, "selected row digest")
    return data


def cpu_focus(control,graph,pos,scores):
    """Older CPU controllers retained one row plus a sealed per-row inventory."""
    from .kernel import oracle
    pins,summary,index = graph
    _,p,mode,vocab,ledger = standard_rows(control)
    require(pins["kind"]=="graph" and pins["model"]==control["model"] and
            control["input"]==summary["sequence"], "CPU model or clean sequence")
    require(summary["route"][3:5]==[p,kv.ALL if mode=="all" else kv.LAST]
            and control["receipt"]["request"][3]==64, "CPU selection or width")
    require(pos in index and pos in ledger and index[pos]["target"] is not None, "CPU label")
    left,right = scores
    cpu = blob(left,ledger[pos],4*vocab)
    stack = selected_row(graph,pos,right,"scores")
    result = oracle(cpu,stack,index[pos]["target"])
    require(result.pop("tops")[1]==index[pos]["top"] and
            result["candidate_nll"]==index[pos]["nll"], "graph score drift")
    return dict(position=pos,scores=result,routes=[control["receipt"]["request"][:6],summary["route"]],
                full_cpu_rechecked=False,implementation_isolated=False,deploy=False,price=None)


def focus(left,right,pos,scores,hidden=None):
    from .kernel import oracle
    compare(left,right)
    def vectors(field,files):
        return [selected_row(record,pos,path,field)
                for record,path in zip((left,right),files,strict=True)]
    x,y = vectors("scores",scores)
    a,b = left[2][pos],right[2][pos]
    target = a["target"]
    result = oracle(x,y,target if target is not None else -1)
    require(result.pop("tops")== (a["top"],b["top"]), "Top1 drift")
    if target is not None:
        require((result["reference_nll"],result["candidate_nll"])==(a["nll"],b["nll"]),
                "loss drift")
    before = None
    if hidden:
        x,y = vectors("hidden",hidden)
        diff = oracle(x,y,-1)
        before = dict(first=diff["first"],words=diff["words"],
                      linf=max(abs(i-j) for i,j in zip(row(x),row(y),strict=True)))
    return dict(position=pos,scores=result,hidden=before)


def compare(left,right):
    a,x,u = left
    b,y,v = right
    require(a["model"]==b["model"] and a["contract"]==b["contract"]
            and x["sequence"]==y["sequence"], "different model, contract or input")
    for wide,other in ((x["route"],y["route"]),(y["route"],x["route"])):
        if wide[0]=="wide" and wide[3]>512:
            _,capacity,width,n,_,_ = wide
            require(other==wide or (other[0]=="cpu" and other[1]==capacity and
                    other[2]==512 and other[3:]==[width,n,"all"] and
                    a["identity"]!=b["identity"]), "long prefix requires matching full schedule")
    common = sorted(u.keys() & v.keys())
    require(common, "no shared position")
    scored = [i for i in common if u[i]["target"] is not None]
    changes = [i for i in common if u[i]["scores"]!=v[i]["scores"]]
    hidden = ([i for i in common if u[i]["hidden"]!=v[i]["hidden"]]
              if all(k["kind"] in ("graph","wide") for k in (a,b)) else None)
    for i in common:
        require(u[i]["target"]==v[i]["target"], "target")
        if u[i]["scores"]==v[i]["scores"]:
            require(all(u[i][k]==v[i][k] for k in ("top","nll")), "same scores, different metrics")
    if u.keys()==v.keys() and x["returned"]==y["returned"]==len(common):
        require((a["scores"]==b["scores"])==(not changes), "inconsistent table digest")
    return dict(routes=[x["route"],y["route"]],identities=[a["identity"],b["identity"]],
                shared=len(common),first_position=common[0],last_position=common[-1],
                targets=len(scored),score_changes=changes,hidden_changes=hidden,
                top_changes=[i for i in common if u[i]["top"]!=v[i]["top"]],
                delta_nll_sum=math.fsum(v[i]["nll"]-u[i]["nll"] for i in scored),
                kl=None,implementation_isolated=False,deploy=False,price=None)
