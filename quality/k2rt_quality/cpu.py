# SPDX-License-Identifier: Apache-2.0
"""Read-only offline CPU controls. No device score is inferred from a self-pair."""
import math
import re

from . import positions
from .contracts import MODELS, MINI
from .integrity import canon, digest, require, sha
from .mini import TOOLS, encode, metadata
from .precision import CPU, LOADER, exact_fields, integer, number

PPL = re.compile(rb"Final estimate: PPL = (\d+\.\d{4})(?=[ \r\n]|$)")
CPU_INFO = re.compile(rb"system_info: n_threads = 4 \(n_threads_batch = 4\) / \d+ \| [^\r\n]+")
TINY_REFERENCE = "750fbac5c6936e78f9823839df38b260cbbd75999e5552768a6de8602690b4bb"


def log_bytes(path):
    with positions.ordinary(path).open("rb") as source:
        data = source.read((4 << 20)+1)
    require(len(data) <= 4 << 20, "log size")
    return data


def printed_ppl(folder, n):
    log = b"\n".join(log_bytes(folder/name) for name in ("err.log","out.log"))
    require({sha(value) for value in CPU_INFO.findall(log)} == {CPU}, "CPU signature")
    require(log.count(f"over {n} chunks, n_ctx=512, batch_size=512, n_seq=1".encode()) == 1 and
            not re.search(rb"offloaded\s+[1-9]\d*/|KUNLUN\d+\s+\S+\s+buffer size", log),
            "evaluation mode")
    printed = PPL.findall(log)
    require(len(printed) == 1, "missing or repeated upstream score")
    return float(printed[0])


def shard(folder, tag, shape, starts, tiny):
    require(folder.is_dir() and not folder.is_symlink(), "CPU shard directory")
    failure = folder/"failure.json"
    require(not failure.exists() and not failure.is_symlink(), "failed CPU shard")
    record, receipt_pin = metadata(folder/"receipt.json")
    first = integer(record["first"], 0, shape.chunks-1)
    require(first in starts and (not tiny or (tag,first)==("t",1)), "unscheduled CPU interval")
    n = 1 if first == 0 or tiny else min(12,shape.chunks-first)
    count = n*255
    expected = dict(schema="main59-offline-cpu-shard-v1", family=tag,
        model=MODELS[tag][1], corpus=MINI["corpus"], sequence=shape.sequence,
        cli=TOOLS["cli"], impl=TOOLS["capture"], reduce=TOOLS["reducer"],
        first=first, blocks=n, count=count, tiny_witness_only=tiny)
    exact_fields(record, (*expected, "elapsed_seconds", "nll", "ppl", "score", "positions_sha256",
                          "same_score_reference", "loader"), "CPU receipt")
    require(canon({k:record[k] for k in expected})==canon(expected), "CPU identity")
    require(sha(encode(record["loader"])) == LOADER, "CPU loader")
    require(number(record["elapsed_seconds"]) > 0, "invalid duration")
    digest(record["score"])
    if tiny:
        require(record["same_score_reference"] is True and record["score"] == TINY_REFERENCE,
                "Tiny witness identity")
    else:
        require(record["same_score_reference"] is None or record["same_score_reference"] is True,
                "external score mismatch")
    printed = printed_ppl(folder,n)
    stats, table, ref, arm = positions.read_positions(folder/"positions.tsv",shape,first,n)
    require(table == record["positions_sha256"] and arm == ref and stats["top1_agree"] == count
            and stats["kl_sum"] == stats["max_abs"] == stats["sq_error_sum"] == 0.
            and stats["nll_cpu"] == stats["nll_arm"] == number(record["nll"]), "CPU self-pair")
    ppl = math.exp(stats["nll_cpu"]/count)
    require(abs(ppl-number(record["ppl"])) <= math.ulp(ppl) and abs(ppl-printed) <= .00006,
            "CPU PPL mismatch")
    return dict(first=first, blocks=n, count=count, nll=stats["nll_cpu"], score=record["score"],
                positions=table, nll_stream=ref, receipt_sha256=receipt_pin)


def audit(tag, folders, *, tiny=False):
    _, model, sequence, tokens, vocab, bos, *_ = MODELS[tag]
    shape = positions.Shape(tokens, vocab, bos, sequence)
    starts = (0,*range(1,shape.chunks,12))
    rows = sorted((shard(d,tag,shape,starts,tiny) for d in folders),key=lambda r:r["first"])
    expected = (1,) if tiny else starts[:len(rows)]
    require(rows and tuple(r["first"] for r in rows)==expected, "incomplete prefix or duplicate")
    for key in ("score", "positions", "receipt_sha256"):
        require(len({r[key] for r in rows}) == len(rows), "repeated "+key)
    total = sum(r["blocks"] for r in rows)
    complete = not tiny and total == shape.chunks
    targets = total*255
    nll = math.fsum(r["nll"] for r in rows)
    return dict(family=tag, model=model, corpus=MINI["corpus"], sequence=sequence,
                protocol=MINI["protocol"], cpu_signature_sha256=CPU, loader_summary_sha256=LOADER,
                complete=complete, tiny_witness_only=tiny, chunks=total, planned=shape.chunks,
                targets=targets, planned_targets=shape.chunks*255, tail=tokens%512, shards=rows,
                covered_nll=nll, full_ppl=math.exp(nll/targets) if complete else None,
                backend_comparison=False, deploy=False)
