# SPDX-License-Identifier: Apache-2.0
"""Verify the original Mini precision witness without importing historical tooling."""
from collections import Counter
from pathlib import Path
import math

from .contracts import MINI,F16,MODELS
from .integrity import require as need, digest as pin, document, canon

REFERENCE="2202e59edbe7a7d96a7a7f7d595a6ee72892e1c36d0004246cd3031812f07878"
SCHEMA="main64-mini-wiki-witness-v1"
TOKENS,VOCAB=MODELS["m"][3:5]
CHUNKS,ROWS=TOKENS//512,255
STARTS = (0, *range(1, CHUNKS, 12))
METRICS = ("kl", "logit_linf", "absolute_nll_delta")
BLOCK = ("nll_f16", "nll_q4", "kl", "sq", "top1_agreements")
RANKS = {"p50": (1, 2), "p95": (95, 100), "p99": (99, 100),
         "p99.9": (999, 1000), "p99.99": (9999, 10000),
         "p99.999": (99999, 100000), "maximum": (1, 1)}


class Incomplete(ValueError):
    pass


def integer(value, low, high):
    need(type(value) is int and low <= value <= high, 'invalid integer metric or geometry')
    return value


def number(value, nonnegative=True):
    need(type(value) in (int, float) and math.isfinite(value) and (not nonnegative or value >= 0), 'invalid numerical metric')
    return value


def close(actual, expected, label):
    number(actual, nonnegative=False)
    need(math.isclose(actual, expected, rel_tol=5e-12, abs_tol=1e-12), f'{label} differs')


def exact_fields(value, keys, label):
    need(type(value) is dict and value.keys() == set(keys), f'unexpected {label} fields')


def bound(value, limit, label):
    need(value <= limit + 1e-12 + 5e-12*limit, f'{label} exceeds its envelope')


def width(first):
    return 1 if first == 0 else min(12, CHUNKS-first)


def rank(total, key):
    a, b = RANKS[key]
    return (total*a+b-1)//b


def binding():
    return dict(protocol=MINI["protocol"], corpus_sha256=MINI["corpus"],
                sequence_sha256=MINI["sequence"], model_f16=F16, model_q4=MINI["q4"],
                tokens=TOKENS, vocab=VOCAB, bos=0)


def overall(blocks):
    n = ROWS*len(blocks)
    sums = {key: (sum if key == "top1_agreements" else math.fsum)(b[key] for b in blocks)
            for key in BLOCK}
    extremes = {k: min((b["extremes"][k] for b in blocks),
                       key=lambda x: (-x[0], x[1], x[2])) for k in METRICS}
    return dict(**sums, targets=n, ppl_f16=math.exp(sums["nll_f16"]/n),
                ppl_q4=math.exp(sums["nll_q4"]/n),
                kl_f16_to_q4_mean=sums["kl"]/n, rmse=math.sqrt(sums["sq"]/(n*VOCAB)),
                top1_compared=n, max_abs=extremes["logit_linf"][0], extremes=extremes)


def block_check(block, chunk, *, ranked=True):
    exact_fields(block, ("chunk", *BLOCK, "extremes") + (("kl_ranks",) if ranked else ()), "quantization block")
    integer(block["chunk"], chunk, chunk)
    for key in BLOCK[:-1]:
        number(block[key])
    integer(block["top1_agreements"], 0, ROWS)
    exact_fields(block["extremes"], METRICS, "quantization block extrema")
    for key, item in block["extremes"].items():
        need(type(item) is list and len(item) == 6, "extreme shape")
        value, c, pos, target, delta, agree = item
        integer(c, chunk, chunk)
        integer(pos, 256, 510)
        integer(target, 512*c+pos+1, 512*c+pos+1)
        number(value)
        number(delta, False)
        need(type(agree) is bool, "extreme Top1 flag")
        if key == "absolute_nll_delta":
            close(abs(delta), value, "NLL maximum magnitude")
    kl = block["extremes"]["kl"][0]
    limit = block["extremes"]["logit_linf"][0]
    bound(kl, block["kl"], "KL maximum within mass")
    bound(block["kl"], ROWS*kl, "KL mass within maximum")
    bound(limit**2, block["sq"], "max absolute square")
    bound(block["sq"], ROWS*VOCAB*limit**2, "total square error")
    bound(kl, min(2*limit, .5*limit**2), "quantization KL envelope")
    nll = block["extremes"]["absolute_nll_delta"][0]
    bound(nll, 2*limit, "quantization NLL envelope")
    bound(abs(block["nll_f16"]-block["nll_q4"]), ROWS*nll, "quantization signed NLL sum")
    for item in block["extremes"].values():
        bound(abs(item[4]), nll, "extreme target delta")

    seen={}
    for value,c,pos,target,delta,agree in block["extremes"].values():
        need(seen.setdefault(target,(delta,agree))==(delta,agree),"inconsistent extreme")
    equal=sum(hit for _,hit in seen.values())
    need(equal<=block["top1_agreements"]<=ROWS-len(seen)+equal,"Top1 envelope")


def rank_check(blocks, values):
    exact_fields(values, RANKS, "KL quantile values")
    cuts = [number(values[k]) for k in RANKS]
    need(cuts == sorted(cuts), "unsorted KL quantiles")
    n = ROWS*len(blocks)
    counts = [Counter() for _ in cuts]
    for block in blocks:
        pairs = block["kl_ranks"]
        need(type(pairs) is list and len(pairs) == len(cuts), "KL rank array")
        maximum = block["extremes"]["kl"][0]
        previous_cut = None
        for cut, pair, total in zip(cuts, pairs, counts, strict=True):
            need(type(pair) is list and len(pair) == 2, "KL rank pair")
            lo, eq = pair
            integer(lo, 0, ROWS)
            integer(eq, 0, ROWS-lo)
            if previous_cut is not None:
                need(pair == last_pair if cut == previous_cut else lo >= sum(last_pair),
                       "nonmonotone KL rank counts")
            need((cut < maximum and lo+eq < ROWS) or (cut == maximum and lo < ROWS and lo+eq == ROWS)
                   or (cut > maximum and lo == ROWS), "KL rank disagrees with maximum")
            need(cut != 0 or lo == 0, "negative KL rank")
            # Values strictly above the cutoff contribute at least the cutoff.
            bound((ROWS-lo)*cut if cut <= maximum else 0, block["kl"], "KL rank mass lower limit")
            bound(block["kl"], (lo+eq)*cut+(ROWS-lo-eq)*maximum if cut <= maximum else ROWS*maximum,
                    "KL rank mass upper limit")
            total.update(less=lo, equal=eq)
            previous_cut, last_pair = cut, pair
    result = {}
    for key, cut, count in zip(RANKS, cuts, counts, strict=True):
        r = rank(n, key)
        need(count["less"] < r <= count["less"]+count["equal"], "KL nearest rank is unsupported")
        result[key] = dict(value=cut, one_based_rank=r, **count)
    return result


def replay_quantization(evidence, history, *, require_complete=False):
    exact_fields(evidence, ("schema", "binding", "complete", "source_sha256", "shards", "blocks",
                              "kl_quantiles", "diagnostic_rows"), "MAIN64 witness")
    expected_binding = binding()
    exact_fields(evidence["binding"], expected_binding, "quantization binding")
    need(evidence["schema"] == SCHEMA and all(type(evidence["binding"][key]) is type(value)
           and evidence["binding"][key] == value for key, value in expected_binding.items()), "quantization identity")
    pin(evidence["source_sha256"])
    need(type(evidence["shards"]) is list and type(evidence["blocks"]) is list and evidence["shards"],
           "empty or invalid quantization coverage")
    old_nll = {r[0]: r[2] for r in history["q4"]}
    by_chunk = {}
    missing = set(STARTS)
    results = {}
    expected = []
    previous = -1
    for shard in evidence["shards"]:
        exact_fields(shard, ("first", "positions_sha256", "q4_fp32_matches_historical"), "quantization shard")
        first, matched = shard["first"], shard["q4_fp32_matches_historical"]
        integer(first, 0, CHUNKS-1)
        need(first in missing and first > previous and type(matched) is bool, "duplicate or unscheduled shard")
        pin(shard["positions_sha256"])
        missing.remove(first)
        previous = first
        expected.extend(range(first, first+width(first)))
        results[first] = matched
    complete = not missing
    need(evidence["complete"] is complete, "complete label disagrees with scheduled coverage")
    need(len(expected) == len(evidence["blocks"]), "missing or extra quantization block")
    for chunk, block in zip(expected, evidence["blocks"], strict=True):
        block_check(block, chunk)
        by_chunk[chunk] = block
    for first, matched in results.items():
        if matched:
            close(math.fsum(by_chunk[x]["nll_q4"] for x in range(first, first+width(first))),
                    old_nll[first], "byte-identical historical Q4 NLL")
    quantiles = rank_check(evidence["blocks"], evidence["kl_quantiles"])
    if require_complete and not complete:
        raise Incomplete("quantization requires all 48 scheduled shards")
    return by_chunk, results, dict(
        complete=complete, covered_shards=len(results), expected_shards=len(STARTS),
        covered_blocks=len(by_chunk), expected_blocks=CHUNKS, covered_targets=ROWS*len(by_chunk),
        expected_targets=ROWS*CHUNKS, missing_shards=[[first, width(first)] for first in sorted(missing)],
        full_metrics=overall(evidence["blocks"]) if complete else None,
        covered_metrics=overall(evidence["blocks"]), covered_kl_nearest_rank=quantiles,
        full_kl_nearest_rank=quantiles if complete else None)


def verify(evidence, *, require_complete=False):
    reference=document(Path(__file__).with_name("mini-reference.json"),REFERENCE)
    by_chunk,shards,summary=replay_quantization(evidence,reference,require_complete=require_complete)
    pins=[s["positions_sha256"] for s in evidence["shards"]]
    need(len(set(pins))==len(pins),"duplicate score table")
    expected=[(c,i) for c,i in reference["diagnostics"] if c in by_chunk]
    rows = evidence["diagnostic_rows"]
    need(type(rows) is list and len(rows) == len(expected), "diagnostic position inventory")
    diagnostic = {}
    for item, (chunk, pos) in zip(rows, expected, strict=True):
        need(type(item) is list and len(item) == 8, "diagnostic position shape")
        c, k, f16, q4, kl, linf, agree, sq = item
        integer(c, chunk, chunk)
        integer(k, pos, pos)
        for value in (f16, q4, kl, linf, sq):
            number(value)
        need(type(agree) is bool, "diagnostic Top1 flag")
        block = by_chunk[chunk]
        bound(f16, block["nll_f16"], "position F16 NLL")
        bound(q4, block["nll_q4"], "position Q4 NLL")
        bound(kl, block["extremes"]["kl"][0], "position KL maximum")
        bound(linf, block["extremes"]["logit_linf"][0], "position logit maximum")
        bound(abs(q4-f16), block["extremes"]["absolute_nll_delta"][0], "position NLL maximum")
        bound(linf**2, sq, "position minimum square error")
        bound(sq, min(VOCAB*linf**2, block["sq"]), "position maximum square error")
        bound(kl, min(2*linf, .5*linf**2), "position KL envelope")
        bound(abs(q4-f16), 2*linf, "position NLL envelope")
        for key, value in zip(METRICS, (kl, linf, abs(q4-f16)), strict=True):
            extreme = block["extremes"][key]
            if extreme[2] == pos:
                close(extreme[0], value, "diagnostic extreme value")
                close(extreme[4], q4-f16, "diagnostic extreme delta")
                need(extreme[5] is agree, "diagnostic extreme Top1")
        diagnostic[(chunk, pos)] = item
    shared={c for first,matched in shards.items() if matched
            for c in range(first,first+width(first))}-set(reference["unshared"])
    return dict(**summary,shared_reference_targets=len(shared)*ROWS,
                reference=REFERENCE,comparison="f16_to_q4",deploy=False,
                raw_rechecked=False,diagnostic_points=len(diagnostic))


# Compact CPU snapshots have shard scores and block extrema, but no rank samples.
HISTORY = "d7fb9b58f16492403ffb10ec20068dd2fc2538ca0ef5dd4cd1a4c9e0700e90a8"
CPU = "e3310bda6612e50a1551a45d36c541970fadeb4de0aa3c1f49a0956ac4fe08dc"
LOADER = "8707d13676d53bd9a92abd9b73d082c56ff01e9491138137bff62e32c0831bbe"


def check_metrics(actual, expected):
    exact_fields(actual, expected, "metrics")
    for key, value in expected.items():
        if type(value) is float:
            close(actual[key], value, key)
        else:
            need(canon(actual[key]) == canon(value), key)


def compact_block(row, chunk):
    extra = ("avg_kl", "max_abs", "rmse", "ppl_f16", "ppl_q4", "targets")
    exact_fields(row, ("chunk", *BLOCK, "extremes", *extra), "CPU block")
    exact_fields(row["extremes"], METRICS, "CPU extremes")
    block = {k: row[k] for k in ("chunk", *BLOCK)}
    block["extremes"] = {}
    keys = ("value", "chunk", "logit_position", "global_target", "nll_q4_minus_f16", "top1_agrees")
    for key, point in row["extremes"].items():
        exact_fields(point, (*keys, "target_position"), "CPU point")
        pos = integer(point["logit_position"], 256, 510)
        integer(point["target_position"], pos+1, pos+1)
        block["extremes"][key] = [point[k] for k in keys]
    block_check(block, chunk, ranked=False)
    sums = overall([block])
    check_metrics({k: row[k] for k in extra}, dict(
        avg_kl=sums["kl_f16_to_q4_mean"], **{k: sums[k] for k in extra[1:]}))
    return block


def cpu_metrics(sums, full=False):
    result = {k: sums[k] for k in ("nll_f16", "nll_q4", "ppl_f16", "ppl_q4",
                                    "kl_f16_to_q4_mean", "top1_agreements", "max_abs", "rmse")}
    result["kl_f16_to_q4_sum"] = sums["kl"]
    if full:
        n = sums["targets"]
        result.update(mean_nll_f16=sums["nll_f16"]/n, mean_nll_q4=sums["nll_q4"]/n,
                      mean_nll_q4_minus_f16=(sums["nll_q4"]-sums["nll_f16"])/n,
                      top1_agreement_fraction=sums["top1_agreements"]/n, extremes={})
        for key, (v,c,i,t,d,a) in sums["extremes"].items():
            result["extremes"][key] = dict(value=v, chunk=c, logit_position=i,
                target_position=i+1, global_target=t, nll_q4_minus_f16=d, top1_agrees=a)
    return result


def snapshot_meta(rows, shards, matches, changed):
    missing = [[i,width(i)] for i in STARTS if i not in matches and i not in changed]
    complete = not missing
    coverage = dict(complete=complete, expected_blocks=CHUNKS, covered_blocks=len(rows),
                    expected_targets=CHUNKS*ROWS, covered_targets=len(rows)*ROWS,
                    expected_shards=len(STARTS), covered_shards=len(shards), missing_shards=missing)
    labels = dict(full_score_equivalent=complete and not changed, matched_starts=matches,
                  different_starts=changed)
    meta = dict(**coverage, schema="main59-mini-f16-q4-cpu-full-v2", protocol=MINI["protocol"],
        tokens=TOKENS, vocab=VOCAB, bos=0, tail_tokens=TOKENS%512, scored_position_range=[256,510],
        unscored_targets_in_complete_blocks=(512-ROWS)*CHUNKS, historical_q4=labels,
        model_q4=MINI["q4"], model_f16=F16, corpus=MINI["corpus"], sequence=MINI["sequence"],
        local_history_sha256=HISTORY, cpu_signature_sha256=CPU, loader_summary_sha256=LOADER)
    return meta, coverage


def snapshot(data, history):
    rows, shards = data["blocks"], data["shards"]
    need(type(rows) is list and type(shards) is list and 0 < len(shards) <= len(STARTS),
         "empty or invalid CPU snapshot")
    pins = ("positions_sha256", "f16_score", "q4_score",
            "f16_nll_sequence_sha256", "q4_nll_sequence_sha256")
    seen, blocks, matches, changed = set(), [], [], []
    last = -1
    for shard in shards:
        exact_fields(shard, (*pins, "first", "blocks", "targets", "metrics", "q4_matches_history"),
                     "CPU shard")
        first = integer(shard["first"], last+1, CHUNKS-1)
        need(first in STARTS, "CPU schedule")
        last = first
        n = width(first)
        integer(shard["blocks"], n, n)
        integer(shard["targets"], ROWS*n, ROWS*n)
        for field in pins:
            key = shard[field]
            pin(key)
            need(key not in seen, "duplicate shard digest")
            seen.add(key)
        begin = len(blocks)
        need(begin+n <= len(rows), "missing CPU block")
        part = [compact_block(rows[begin+j], first+j) for j in range(n)]
        blocks.extend(part)
        sums = overall(part)
        check_metrics(shard["metrics"], cpu_metrics(sums))
        matched = history[first]["score"] == shard["q4_score"]
        need(shard["q4_matches_history"] is matched, "historical Q4 score pin")
        if matched:
            close(sums["nll_q4"], history[first]["nll_q4"], "historical Q4 NLL")
        (matches if matched else changed).append(first)
    need(len(rows) == len(blocks), "extra CPU blocks")
    meta, coverage = snapshot_meta(rows, shards, matches, changed)
    exact_fields(data, (*meta, "blocks", "shards", "full_metrics"), "CPU snapshot")
    check_metrics({k: data[k] for k in meta}, meta)
    sums = overall(blocks)
    if meta["complete"]:
        check_metrics(data["full_metrics"], cpu_metrics(sums, full=True))
    else:
        need(data["full_metrics"] is None, "premature CPU result")
    return dict(**coverage, historical_q4=meta["historical_q4"], full_metrics=sums if meta["complete"] else None,
                covered_metrics=sums, shared_reference_targets=ROWS*sum(map(width,matches)),
                raw_rechecked=False, deploy=False, comparison="f16_to_q4")


def resume(current, history_path, previous=None):
    history = {r["first"]: r for r in document(history_path, HISTORY)["rows"]}
    result = snapshot(current, history)
    if previous is not None:
        prior = snapshot(previous, history)
        need(prior["covered_shards"] < result["covered_shards"], "no new shards")
        for name, key in (("shards","first"), ("blocks","chunk")):
            lookup = {r[key]: r for r in current[name]}
            for row in previous[name]:
                need(canon(lookup.get(row[key])) == canon(row), "previous " + name + " changed")
        result["added_blocks"] = result["covered_blocks"] - prior["covered_blocks"]
    return result
