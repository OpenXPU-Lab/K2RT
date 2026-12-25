# SPDX-License-Identifier: Apache-2.0
"""Offline, single-position audit. All captures remain local."""
import itertools
import json
from pathlib import Path
import struct
import sys

from .contracts import MINI
from .metrics import compare, row
from .integrity import require, unique, sha, digest, canon

ARMS = ("f16", "cpu", "ordered", "device", "fused")
EDGES = ("quantization", "arithmetic", "implementation", "fusion")
STAGES = ("q", "k", "v", "mask", "scores", "p", "pv", "out")


def validate(p):
    require(set(p) == {"schema", "fixture", "target", "f16_model", "prefix",
                       "tokenizer", "run", "arms", "taps"}, "plan fields")
    require(p["schema"] == "line6.v1" and canon(p["fixture"]) == canon(MINI), "fixture")
    require(type(p["target"]) is int and 0 <= p["target"] < MINI["vocab"], "target")
    for k in ("f16_model", "prefix", "tokenizer"):
        digest(p[k])
    require(p["f16_model"] != MINI["q4"], "same weights")
    require(isinstance(p["run"], str) and p["run"].strip(), "run id")
    a = p["arms"]
    require(set(a) == set(ARMS), "missing arm")
    for k in ARMS:
        require(set(a[k]) == {"build", "weights", "order", "route"}, k)
        for v in a[k].values():
            digest(v)
        require(a[k]["weights"] == (p["f16_model"] if k == "f16" else MINI["q4"]), k)
    require(a["cpu"]["build"] == a["f16"]["build"], "CPU build")
    require(a["device"]["build"] == a["fused"]["build"], "device build")
    require(a["device"]["route"] != a["fused"]["route"], "fusion route")
    require(a["ordered"]["order"] == a["device"]["order"], "unmatched arithmetic")
    require(a["ordered"]["build"] != a["device"]["build"], "independent oracle")
    prev = (-1,)
    require(isinstance(p["taps"], list) and p["taps"], "empty trace")
    for layer, stage, query, head, width in p["taps"]:
        require(all(type(i) is int for i in (layer, query, head, width)), "tap types")
        require(0 <= layer and 0 <= query <= 400 and head >= 0 and 0 < width <= 512,
                "tap bounds")
        key = layer, STAGES.index(stage), query, head
        require(key > prev, "tap order or duplicate")
        prev = key


def trace(taps, a, b):
    changes = []
    offset = 0
    for tap in taps:
        end = offset + 4*tap[-1]
        left, right = a[offset:end], b[offset:end]
        x, y = row(left), row(right)
        if left != right:
            diff = [i for i in range(len(x)) if left[4*i:4*i+4] != right[4*i:4*i+4]]
            changes.append(dict(tap=tap, first_channel=diff[0], words=len(diff),
                                linf=max(abs(i-j) for i,j in zip(x,y))))
        offset = end
    require(offset == len(a) == len(b), "trace extent")
    return dict(observed=len(taps), first_observed=changes[0] if changes else None,
                changed=changes)


def audit(folder, plan_sha, receipt_sha):
    def load(name, pin):
        data = (folder/name).read_bytes()
        require(sha(data) == pin, name)
        return json.loads(data, object_pairs_hook=unique)
    p = load("plan.json", plan_sha)
    validate(p)
    receipts = load("receipt.json", receipt_sha)
    require(set(receipts) == set(ARMS), "receipt arms")
    size = 4*MINI["vocab"]
    extent = size + 4*sum(t[-1] for t in p["taps"])
    vectors, traces, scores = {}, {}, {}
    for name in ARMS:
        data = (folder/(name+".bin")).read_bytes()
        require(len(data) == extent, name+" extent")
        expected = dict(plan=plan_sha, actual=p["arms"][name], payload=sha(data),
                        synchronized=True, target=p["target"], prefix=p["prefix"])
        require(canon(receipts[name]) == canon(expected), name+" receipt")
        scores[name] = sha(data[:size])
        vectors[name], traces[name] = row(data[:size]), memoryview(data)[size:]
    edges = {}
    pairs = list(itertools.pairwise(ARMS)) + [("cpu", "device"), ("cpu", "fused"), ("f16", "fused")]
    for label, (i,j) in zip(EDGES + ("backend", "backend_fused", "end_to_end"), pairs):
        edges[label] = dict(pair=[i,j], **compare(vectors[i], vectors[j], p["target"]),
                            **trace(p["taps"], traces[i], traces[j]))
    return dict(run=p["run"], plan=plan_sha, receipt=receipt_sha, edges=edges,
                score_sha256=scores,
                exact_observed=all(not edges[k]["changed"] and scores[i] == scores[j]
                                   for k,(i,j) in zip(EDGES[2:], pairs[2:4])),
                deploy=False, scope="one position, declared taps only")


if __name__ == "__main__":
    try:
        _, root, plan, receipt = sys.argv
        report = audit(Path(root), plan, receipt)
        print(canon(report))
        sys.exit(0 if report["exact_observed"] else 2)
    except (ValueError, KeyError, TypeError, OSError, OverflowError, struct.error) as e:
        print("HOLD", e, file=sys.stderr)
        sys.exit(1)
