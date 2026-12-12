#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark exact Q4 proof planning on the host with deterministic packed operands."""
from argparse import ArgumentParser
from hashlib import sha256, shake_256
import json
from pathlib import Path
from platform import python_version
from statistics import median
from struct import pack
import sys
from time import perf_counter_ns
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "docs/research/reduce11-planner.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from compiler.v04 import reduce11 as proof


def require(ok,message):
    if not ok:
        raise ValueError(message)


def generated(shape):
    _,n,g,_,_ = shape
    _,nw,_,_ = proof.compact_spans(shape)
    weights = shake_256(b"K2RT/reduce11/planner/q4/v1").digest(nw)
    scales = b"".join(pack("<32e",*((1+(lane+3*tile+group)%7)/64 for lane in range(32)))
                      for tile in range(n//32) for group in range(g))
    return weights,scales


def clear():
    with proof._PROOF_LOCK:
        proof._PROOF_CACHE.clear()


def controls():
    shape = (1,128,3,19,proof.ORDERED)
    w,s = generated(shape)
    _,nw,_,_ = proof.compact_spans(shape)
    hostile_bound = b"".join(pack("<e",v)*32 for _ in range(4) for v in (65504,2**-24,65504))
    clear()
    with patch.object(proof,"_prove",wraps=proof._prove) as observed:
        expect = proof.choose(shape,w,s)
        require(expect.shape[-1] == proof.EXACT_TREE and proof.choose(shape,bytearray(w),bytearray(s)) == expect
                and observed.call_count == 1, "identical content did not reuse its exact certificate")
        changed = proof.choose(shape,bytes([w[0]^255])+w[1:],s)
        require(changed.weights_sha256 != expect.weights_sha256 and observed.call_count == 2,
                "changed weight did not trigger a new proof")
        revised = proof.choose(shape,w,pack("<e",1/8)+s[2:])
        require(revised.scale_sha256 != expect.scale_sha256 and observed.call_count == 3,
                "changed coefficient did not trigger a new proof")
        for _ in range(2):
            rejected = proof.choose(shape,bytes([0x78])*nw,hostile_bound)
            require(rejected.shape[-1] == proof.ORDERED and rejected.bound > proof.FP32_INT_LIMIT,
                    "unsafe reassociation passed exactness admission")
        require(observed.call_count == 5, "unproved result was cached")
    try:
        proof.choose(shape,w[:-1],s)
    except ValueError:
        return {"equal_content_hit":True,"weight_change_miss":True,"scale_change_miss":True,
                "unsafe_bound":rejected.bound,"unsafe_order":rejected.shape[-1],"unsafe_reproved":True,
                "invalid_extent_rejected":True}
    raise ValueError("invalid extent accepted")


def collect(shape,weights,scales,samples,backend):
    proof.compact_spans(shape)
    if backend == "scalar":
        worker = proof._scalar_proof
        backend_version = None
    else:
        try:
            import numpy as np
        except ImportError as ex:
            raise ValueError("NumPy backend unavailable") from ex
        worker = lambda shape,w,s,sharing: proof._vector_proof(np,shape,w,s,sharing)
        backend_version = np.__version__

    def timed():
        start = perf_counter_ns()
        result = proof.choose(shape,weights,scales)
        return perf_counter_ns()-start,result

    values = []
    with patch.object(proof,"_prove",worker):
        for _ in range(samples+1):
            clear()
            cold,a = timed()
            warm,b = timed()
            require(a == b and a.shape[-1] == proof.EXACT_TREE and a.bound <= proof.FP32_INT_LIMIT,
                    "benchmark fixture did not prove the exact tree")
            values.append([cold,warm])
    return dict(backend=backend,backend_version=backend_version,python=python_version(),shape=shape,
                weight_bytes=len(weights),scale_bytes=len(scales),weight_sha256=sha256(weights).hexdigest(),
                scale_sha256=sha256(scales).hexdigest(),compiler_sha256=sha256(Path(proof.__file__).read_bytes()).hexdigest(),
                exact_order=a.shape[-1],bound=a.bound,discarded_pairs=1,pairs_ns=values)


def summarize(record):
    shape = proof.compact_spans(tuple(record["shape"]))
    pairs = record["pairs_ns"]
    require(record["backend"] in ("scalar","numpy") and record["discarded_pairs"] == 1 and
            len(pairs) >= 3 and all(len(p) == 2 and all(type(v) is int and v > 0 for v in p) for p in pairs),
            "invalid paired timing samples")
    require(record["exact_order"] == proof.EXACT_TREE and 0 < record["bound"] <= proof.FP32_INT_LIMIT and
            (record["weight_bytes"],record["scale_bytes"]) == shape[1:3], "unproved or mismatched observation")
    miss,hit = (median(p[i] for p in pairs[1:]) for i in (0,1))
    return dict(pairs=len(pairs)-1,miss_ns=miss,hit_ns=hit,ratio=miss/hit)


def recorded():
    doc = json.loads(RECORDED.read_bytes())
    require(doc["schema"] == 1 and doc["scope"] == "host-only-reduction-plan" and set(doc["results"]) == {"captured","synthetic"},
            "recorded benchmark identity")
    summaries = {}
    for name,records in doc["results"].items():
        require({r["backend"] for r in records} == {"scalar","numpy"} and len(records) == 2,
                "recorded backend coverage")
        fields = ("shape","weight_sha256","scale_sha256","bound","compiler_sha256")
        require(all(records[0][key] == records[1][key] for key in fields),"recorded operands or compiler changed between arms")
        for r in records:
            for key in ("weight_sha256","scale_sha256","compiler_sha256"):
                require(len(r[key]) == 64 and all(c in "0123456789abcdef" for c in r[key]),"invalid observation digest")
        if name == "synthetic":
            w,s = generated(tuple(records[0]["shape"]))
            require(sha256(w).hexdigest() == records[0]["weight_sha256"] and
                    sha256(s).hexdigest() == records[0]["scale_sha256"], "public operand generator changed")
        summaries[name] = {r["backend"]:summarize(r) for r in records}
    return summaries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--backend",choices=("scalar","numpy"),default="scalar")
    parser.add_argument("--samples",type=int,default=9)
    parser.add_argument("--n",type=int,default=4096)
    parser.add_argument("--groups",type=int,default=64)
    parser.add_argument("--packed-weights",type=Path)
    parser.add_argument("--packed-scales",type=Path)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--verify-recorded",action="store_true")
    args = parser.parse_args()
    if args.self_test or args.verify_recorded:
        out = {}
        if args.self_test:
            out["controls"] = controls()
        if args.verify_recorded:
            out["recorded"] = recorded()
    else:
        if not 2 <= args.samples <= 100 or bool(args.packed_weights) != bool(args.packed_scales):
            parser.error("set 2 to 100 measured pairs and provide both packed operands if using input files")
        shape = (1,args.n,args.groups,19,proof.ORDERED)
        w,s = ((args.packed_weights.read_bytes(),args.packed_scales.read_bytes()) if args.packed_weights
               else generated(shape))
        metrics = collect(shape,w,s,args.samples,args.backend)
        out = dict(observation=metrics,summary=summarize(metrics))
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
