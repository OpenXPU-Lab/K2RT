# SPDX-License-Identifier: Apache-2.0
"""Official raw WikiText-2 test split and paired score contracts."""
import struct

from . import candidate, collection, positions, wiki
from .contracts import CONTEXT, CORPUS_BYTES, F16, MINI, MODELS, SCORE_START, SCORE_STOP
from .integrity import blob, canon, digest, require, subset


def geometry(tag):
    name,model,sequence,tokens,vocab,bos,*_=MODELS[tag]
    blocks,tail=divmod(tokens,CONTEXT)
    return dict(name=name,model=model,sequence=sequence,tokens=tokens,vocab=vocab,
                add_bos=bos,blocks=blocks,tail=tail,targets=blocks*(SCORE_STOP-SCORE_START))


def verify_corpus(tag,corpus,sequence):
    """Check exact raw bytes and every token in the official complete sequence, including tail."""
    g=geometry(tag)
    require(positions.hash_file(corpus,CORPUS_BYTES)==MINI["corpus"],"raw corpus")
    data=blob(sequence,g["sequence"],4*g["tokens"])
    require(all(0<=i<g["vocab"] for i, in struct.iter_unpack("<i",data)),"token range")
    return dict(g,corpus=MINI["corpus"],retokenized=False,deploy=False)


def check_summary(tag,data,contract_sha):
    """Keep the observed direction. No reversal or addition of KL."""
    digest(contract_sha)
    g=geometry(tag)
    require(data["contract_sha256"]==contract_sha,"unapproved contract")
    c=data["contract"]
    subset(c["shape"],dict(tokens=g["tokens"],vocab=g["vocab"],bos=g["add_bos"],
                           sequence_sha256=g["sequence"]))
    ref,arm=(c["arms"][k] for k in ("reference","candidate"))
    models=[ref["model"],arm["model"]]
    if c["comparison"]=="same-gguf":
        result=candidate.assess(tag,data,contract_sha)
        checked=result["complete"]
        metrics=result["metrics"]
        kind="same_weight_backend"
    else:
        require(tag=="m" and c["comparison"]=="cpu-precision" and
                set(models)=={F16,g["model"]},"unbound precision pair")
        require(canon(dict(ref,model=None))==canon(dict(arm,model=None)),"different CPU implementation")
        result=wiki.review(data)
        checked=result["complete"]
        metrics=result["full_metrics"]
        kind="f16_to_q4" if ref["model"]==F16 else "q4_to_f16"
    for field in ("positions_sha256","receipt_sha256"):
        pins=[s[field] for s in data["shards"]]
        require(len(pins)==len(set(pins)),"reused shard")
        for pin in pins:
            digest(pin)
    return dict(tag=tag,comparison=kind,models_in_kl_order=models,contract=contract_sha,
        complete=checked,covered=data["covered_targets"],expected=g["targets"],
        missing=data["missing_shards"],failed=data["failed_or_incomplete_starts"],
        external_pins_recorded=data["external_receipt_pins_checked"],raw_rechecked=False,
        metrics=metrics if checked else None,deploy=False)


def collect(tag,roots,contract_sha,pins_path,pins_sha):
    digest(contract_sha)
    digest(pins_sha)
    pins=collection.load_receipt_pins(positions,pins_path,pins_sha)
    require(pins,"no independent receipts")
    data=collection.collect(positions,roots,contract_sha,pins)
    check_summary(tag,data,contract_sha)
    return data
