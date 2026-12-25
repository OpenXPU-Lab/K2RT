# SPDX-License-Identifier: Apache-2.0
"""Collect original Mini CPU pairs without loading either model or raw score tables."""
import json
import math
import sys
from pathlib import Path

from . import precision as p, positions
from .integrity import blob, canon, digest, document, require, sha, unique

SHAPE = positions.Shape(p.TOKENS, p.VOCAB, 0, p.MINI["sequence"])
OLD = "main59-mini-f16-q4-cpu-v1"
NEW = "main59-mini-f16-q4-cpu-shard-v2"
OLD_PINS = ("23619014dccfe332b596498f933bdb6e79024fd9536ca3afd5225fc2076e9ef1",
            "1f1e37d512b822df9e18f07e562836bae4e525c35b0aafb17fc23d63f9a6f4b3")
TOOLS = dict(cli="c993dbcc2d52914fc91dbc73ed492d7a18b166703f317c6c2598238f0a7fe62d",
             capture="341a087f549b9b4f24adf3991dcc56b45f3da7b1086a98813c69ef2d319aa88b",
             reducer="f4b6d6ebb9ba9452cea5cf3422af91867028c88ce3db7c56cc39c83df8d138bb")


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, indent=2)+"\n").encode("ascii")


def metadata(path):
    with positions.ordinary(path).open("rb") as f:
        raw = f.read(65537)
    require(len(raw) <= 65536, "oversized CPU receipt")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=positions.no_constant), sha(raw)


def dimensions(first, old):
    n = p.width(first)
    size = n*p.ROWS*p.VOCAB*4
    fields = dict(mode="full" if old else "canonical-shard", first=first, blocks=n,
                  scored_rows=n*p.ROWS, q4_spool_bytes=size, q4_sequence_bytes=p.TOKENS*4,
                  min_free_before_bytes=(30<<30)+(32<<20)+size+p.TOKENS*4)
    if old:
        require(first == 505, "unknown legacy shard")
        fields.update(extra_bytes=32<<20, one_vocab_row_bytes=p.VOCAB*4, f16_score_files=0,
                      spot=dict(capture_row=1419, chunk=510, global_target=261521,
                                logit_position=400, target_position=401))
    return fields


class Blocks:
    def __init__(self):
        self.pending = []
        self.rows = []
        self.target = None

    def observe(self, chunk, pos, f, q, kl, agree, linf, sq):
        p.bound(kl, min(2*linf, .5*linf**2), "position KL")
        p.bound(abs(q-f), 2*linf, "position NLL shift")
        self.pending.append((f, q, kl, sq, agree, linf, abs(q-f)))
        if (chunk,pos) == (510,400):
            self.target = dict(chunk=chunk, position=pos, row=1419, target_position=401,
                global_target=261521, nll_f16=f, nll_q4=q, kl_f16_to_q4=kl, top1_agree=agree,
                nll_q4_minus_f16=q-f, max_abs=linf, rmse=math.sqrt(sq/p.VOCAB))
        if pos != 510:
            return
        require(len(self.pending) == p.ROWS, "block count")
        extrema = {}
        for key, column in zip(p.METRICS, (2,5,6), strict=True):
            index, r = max(enumerate(self.pending), key=lambda pair: pair[1][column])
            i = 256+index
            extrema[key] = dict(value=r[column], chunk=chunk, logit_position=i, target_position=i+1,
                global_target=512*chunk+i+1, nll_q4_minus_f16=r[1]-r[0], top1_agrees=r[4])
        sums = {k: math.fsum(r[j] for r in self.pending) for j,k in enumerate(p.BLOCK[:-1])}
        self.rows.append(dict(**sums, chunk=chunk, targets=p.ROWS, extremes=extrema,
            top1_agreements=sum(r[4] for r in self.pending), max_abs=extrema["logit_linf"]["value"],
            avg_kl=sums["kl"]/p.ROWS, rmse=math.sqrt(sums["sq"]/(p.ROWS*p.VOCAB)),
            ppl_f16=math.exp(sums["nll_f16"]/p.ROWS), ppl_q4=math.exp(sums["nll_q4"]/p.ROWS)))
        self.pending.clear()


def summary_metrics(stats, rows):
    return p.cpu_metrics(dict(nll_f16=stats["nll_cpu"], nll_q4=stats["nll_arm"],
        ppl_f16=math.exp(stats["nll_cpu"]/rows), ppl_q4=math.exp(stats["nll_arm"]/rows),
        kl=stats["kl_sum"], kl_f16_to_q4_mean=stats["kl_sum"]/rows,
        top1_agreements=stats["top1_agree"], max_abs=stats["max_abs"],
        rmse=math.sqrt(stats["sq_error_sum"]/(rows*p.VOCAB))))


def shard(folder, history):
    require(folder.is_dir() and not folder.is_symlink(), "shard directory")
    failure = folder/"failure.json"
    require(not failure.exists() and not failure.is_symlink(), "failed shard")
    run, rpin = metadata(folder/"run.json")
    pair, ppin = metadata(folder/"pair.json")
    first = p.integer(pair["first"], 0, p.CHUNKS-1)
    require(first in p.STARTS, "unscheduled shard")
    old = pair["schema"] == OLD
    if old:
        require((rpin,ppin) == OLD_PINS, "legacy 505 receipts differ")
    else:
        require(pair["schema"] == NEW and pair["cpu_signature_sha256"] == p.CPU, "CPU signature")
    geometry = dimensions(first, old)
    n = geometry["blocks"]
    require(sha(encode(run["loader"])) == p.LOADER, "loader identity")
    expected = dict(**geometry, **TOOLS, corpus=p.MINI["corpus"], sequence=SHAPE.sequence,
        f16_model=p.F16, q4_model=p.MINI["q4"], q4_old_fp32_score=history[first]["score"],
        loader=run["loader"])
    if not old:
        expected["protocol"] = p.MINI["protocol"]
    require(canon(run) == canon(expected), "run identity")
    require(canon({k:pair[k] for k in geometry}) == canon(geometry), "pair geometry")
    blocks = Blocks()
    stats, table, fpin, qpin = positions.read_positions(
        folder/"positions.tsv", SHAPE, first, n, observe=blocks.observe)
    pins = dict(positions_sha256=table, f16_nll_sequence_sha256=fpin, q4_nll_sequence_sha256=qpin)
    require(all(pair[k] == v for k,v in pins.items()), "TSV and NLL identities")
    if blocks.target is not None:
        p.check_metrics(pair["target"], blocks.target)
    fields = [*geometry, *pins, "schema", "q4", "f16", "classification", "metrics"]
    if not old:
        fields.append("cpu_signature_sha256")
    if blocks.target is not None:
        fields.append("target")
    p.exact_fields(pair, fields, "pair receipt")
    q, f = pair["q4"], pair["f16"]
    common = ("score_sha256", "elapsed_seconds", "upstream_ppl")
    p.exact_fields(f, common, "F16")
    p.exact_fields(q, (*common, "classification", "old_q4_score_matches", "score_file_retained"), "Q4")
    for arm, name in ((f,"nll_cpu"), (q,"nll_arm")):
        p.pin(arm["score_sha256"])
        p.number(arm["elapsed_seconds"])
        positions.check_ppl(stats[name], n*p.ROWS, arm["upstream_ppl"])
    matched = q["score_sha256"] == history[first]["score"]
    label = "original_q4_fp32_score_equal" if matched else "distinct_local_q4_score"
    require(q["old_q4_score_matches"] is matched and q["classification"] == pair["classification"] == label
            and q["score_file_retained"] is (old and not matched), "score classification")
    rows = n*p.ROWS
    metrics = summary_metrics(stats, rows)
    p.check_metrics(pair["metrics"], metrics)
    return dict(**pins, first=first, blocks=n, targets=rows, q4_score=q["score_sha256"],
        f16_score=f["score_sha256"], q4_matches_history=matched, metrics=metrics), blocks.rows, old


def collect(folders, history_path):
    history = {r["first"]:r for r in document(history_path,p.HISTORY)["rows"]}
    pairs = {}
    legacy = False
    for folder in folders:
        item, rows, old = shard(folder, history)
        legacy |= old
        first = item["first"]
        require(first not in pairs, "duplicate CPU shard")
        pairs[first] = item, rows
    require(pairs, "no shards")
    shards = [pairs[i][0] for i in sorted(pairs)]
    blocks = [row for i in sorted(pairs) for row in pairs[i][1]]
    matched = [s["first"] for s in shards if s["q4_matches_history"]]
    changed = [s["first"] for s in shards if not s["q4_matches_history"]]
    meta, _ = p.snapshot_meta(blocks, shards, matched, changed)
    full = None
    if meta["complete"]:
        full = p.cpu_metrics(p.overall([p.compact_block(b,i) for i,b in enumerate(blocks)]),full=True)
    data = dict(**meta, shards=shards, blocks=blocks, full_metrics=full)
    report = p.snapshot(data, history)
    return encode(data), dict(**report, positions_rechecked=True, cpu_logs_rechecked=False,
                               legacy_signature_inherited=legacy)


FULL = "5f73cd9bade0896f31541fe70ab60c025333512cf48aba82d2674fe4e326ddbc"
HISTORY_SOURCE = "547f312b6295a616d273cc93ed32eefa0f2dc6380a5eb018d87e80bd96196fc5"
PUBLIC = Path(__file__).with_name("mini-cpu.json")
PUBLIC_SHA = "89b9669eefb0405f1bd71e174526f8f13d53844abe323224282307e7360f4a59"
COLUMNS = ["first","blocks","q4_score_sha256","nll_f16","nll_q4","kl_f16_to_q4_sum",
           "top1_agreements","squared_error_sum","logit_linf"]


def scope():
    n = p.CHUNKS*p.ROWS
    return dict(schema="mini-cpu-pair.v1",comparison="f16_to_q4",dataset="WikiText-2 raw test",
                **p.binding(),context=512,scored_logits=[256,510],targets_per_block=p.ROWS,
                blocks=p.CHUNKS,shards=len(p.STARTS),tail_tokens=p.TOKENS%512,
                targets=n,top1_compared=n,logit_values=n*p.VOCAB,
                sources=dict(witness=FULL,history=p.HISTORY,history_source=HISTORY_SOURCE,
                             cpu=p.CPU,loader=p.LOADER,legacy_505=list(OLD_PINS),tools=TOOLS),
                columns=COLUMNS)


def project(witness,history):
    """Only allowlisted aggregates and commitments leave the closed CPU witness."""
    data = document(witness,FULL)
    result = p.resume(data,history)
    require(result["complete"] and result["historical_q4"]["full_score_equivalent"],
            "incomplete CPU or changed historical Q4")
    rows = []
    for s in data["shards"]:
        i,n,m = s["first"],s["blocks"],s["metrics"]
        sq = math.fsum(b["sq"] for b in data["blocks"][i:i+n])
        rows.append([i,n,s["q4_score"],m["nll_f16"],m["nll_q4"],m["kl_f16_to_q4_sum"],
                     m["top1_agreements"],sq,m["max_abs"]])
    out = dict(**scope(),rows=rows,metrics=p.cpu_metrics(result["full_metrics"],full=True))
    check_projection(out)
    return out


def check_projection(data):
    """Reconstruct the independently pinned historical CPU index from current shard rows."""
    header = scope()
    p.exact_fields(data,(*header,"rows","metrics"),"public CPU")
    require(canon({k:data[k] for k in header})==canon(header),"CPU scope")
    rows = data["rows"]
    require(type(rows) is list and len(rows)==len(p.STARTS),"CPU coverage")
    prior = []
    for i,r in zip(p.STARTS,rows,strict=True):
        require(type(r) is list and len(r)==len(COLUMNS) and canon(r[:2])==canon([i,p.width(i)]),
                "CPU shard order")
        digest(r[2])
        for j in (3,4,5,7,8):
            p.number(r[j])
        n = p.width(i)*p.ROWS
        p.integer(r[6],0,n)
        p.bound(r[8]**2,r[7],"peak logit error")
        p.bound(r[7],n*p.VOCAB*r[8]**2,"squared logit error")
        prior.append(dict(first=i,blocks=r[1],score=r[2],nll_q4=r[4]))
    history = dict(schema="main59-local-q4-history-v1",source=HISTORY_SOURCE,rows=prior,
                   model=p.MINI["q4"],sequence=p.MINI["sequence"],corpus=p.MINI["corpus"],
                   protocol=p.MINI["protocol"])
    require(sha(encode(history))==p.HISTORY,"historical CPU Q4 score or loss")
    targets = header["targets"]
    f,q,kl,sq = (math.fsum(r[j] for r in rows) for j in (3,4,5,7))
    hits = sum(r[6] for r in rows)
    metrics = data["metrics"]
    extreme = metrics["extremes"]
    p.exact_fields(extreme,p.METRICS,"CPU extrema")
    points = {}
    for key,item in extreme.items():
        c = p.integer(item["chunk"],0,p.CHUNKS-1)
        i = p.integer(item["logit_position"],256,510)
        value = p.number(item["value"])
        delta = p.number(item["nll_q4_minus_f16"],False)
        require(type(item["top1_agrees"]) is bool,"Top1 at extreme")
        if key=="absolute_nll_delta":
            p.close(abs(delta),value,"extreme label loss")
        points[key] = [value,c,i,512*c+i+1,delta,item["top1_agrees"]]
    peak = max(r[8] for r in rows)
    p.close(points["logit_linf"][0],peak,"logit maximum")
    expected = p.cpu_metrics(dict(targets=targets,nll_f16=f,nll_q4=q,kl=kl,
        ppl_f16=math.exp(f/targets),ppl_q4=math.exp(q/targets),kl_f16_to_q4_mean=kl/targets,
        top1_agreements=hits,rmse=math.sqrt(sq/header["logit_values"]),max_abs=peak,
        extremes=points),full=True)
    p.check_metrics(metrics,expected)
    return dict(**{k:header[k] for k in ("comparison","blocks","targets","top1_compared","logit_values")},
                metrics=metrics,historical_q4_matched=len(rows),history_sha256=p.HISTORY,
                raw_scores_rechecked=False,deploy=False)


def summary(private=None):
    data = document(PUBLIC,PUBLIC_SHA)
    result = check_projection(data)
    if private is not None:
        require(canon(project(*private))==canon(data),"private CPU projection changed")
    return dict(result,summary_sha256=PUBLIC_SHA,witness_sha256=FULL,
                private_witness_rechecked=private is not None)


def reference_rows(chunk, witness, table):
    p.integer(chunk,0,p.CHUNKS-1)
    sealed = document(witness,FULL)
    first = max(i for i in p.STARTS if i<=chunk)
    return first,reference_group(first,sealed,table)[chunk]


def reference_group(first,sealed,table):
    part = sealed["shards"][p.STARTS.index(first)]
    n = p.width(first)
    require(part["first"]==first and part["blocks"]==n and part["q4_matches_history"] is True,
            "historical Q4 shard")
    baseline = {i:{} for i in range(first,first+n)}

    def observe(c,i,f,q,*_):
        baseline[c][i] = (f,q)

    _,raw,fpin,qpin = positions.read_positions(table,SHAPE,first,n,observe=observe)
    require((raw,fpin,qpin)==(part["positions_sha256"],part["f16_nll_sequence_sha256"],
                               part["q4_nll_sequence_sha256"]), "wrong CPU position evidence")
    return baseline


def compare_block(record, chunk, sequence, witness, table):
    """Compare committed target losses. The legacy TSV has no argmax IDs or vectors."""
    p.integer(chunk,0,p.CHUNKS-1)
    pins,summary,rows = record
    route = summary["route"]
    wide = pins["kind"]=="wide" and route[:5] in (
        ["wide",512,128,512,"all"],["wide",512,129,512,"all"])
    cpu = (pins["kind"]=="standard" and route[:2]==["cpu",512] and
           route[2] in (256,512) and route[3] in (128,129,512) and
           route[4]==512 and route[5] in ("score","all"))
    require((wide or cpu) and pins["model"]==p.MINI["q4"], "Mini Q4 schedule")
    raw = blob(sequence,SHAPE.sequence,4*p.TOKENS)
    block = raw[2048*chunk:2048*(chunk+1)]
    require(sha(block)==pins["input"]==summary["sequence"], "wrong Wiki block or BOS")
    start = 256 if cpu and route[5]=="score" else 0
    require(list(rows)==list(range(start,512)), "incomplete candidate rows")
    first,baseline = reference_rows(chunk,witness,table)
    scored = range(256,511)
    require(len(baseline)==p.ROWS and rows[511]["target"] is None,"score window")
    losses = {i:rows[i]["nll"] for i in scored}
    delta = {i:losses[i]-baseline[i][1] for i in scored}
    peak = max(delta,key=lambda i:abs(delta[i]))
    sums = [math.fsum(baseline[i][k] for i in scored) for k in (0,1)] + [math.fsum(losses.values())]
    return dict(chunk=chunk,shard=first,route=route,targets=p.ROWS,legacy_batch=512,
                global_targets=[512*chunk+257,512*chunk+511],
                order=["legacy_f16","legacy_q4","candidate"],nll_sum=sums,
                ppl=[math.exp(x/p.ROWS) if x/p.ROWS<math.log(sys.float_info.max) else None for x in sums],
                candidate_hits=sum(rows[i]["top"]==rows[i]["target"] for i in scored),
                candidate_minus_legacy_q4=dict(nll_sum=math.fsum(delta.values()),
                    peak_position=peak,peak_signed_delta=delta[peak],
                    first_difference=next((i for i in scored if delta[i]!=0),None),
                    kl=None,top1_agreements=None),
                complete_corpus=False,raw_scores_rechecked=False,deploy=False)
