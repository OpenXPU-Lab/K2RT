# SPDX-License-Identifier: Apache-2.0
"""Same-source CPU Q4 to one candidate using the frozen paired result schema."""
import math
from pathlib import Path
import sys

from . import contracts as P
from .integrity import require,digest,canon
from . import wiki


def match(x,y,k):
    require(type(x) in (int,float) and type(y) in (int,float) and
            math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=5e-12,abs_tol=5e-14),k)


def assess(tag,doc,contract_pin):
    digest(contract_pin)
    require(doc["contract_sha256"]==contract_pin,"unapproved contract")
    checked=wiki.review(doc)
    c=doc["contract"]
    model,gguf,sequence,tokens,vocab,bos,*_=P.MODELS[tag]
    require(c["comparison"]=="same-gguf" and c["arms"]["reference"]["backend"]=="cpu",
            "same artifact CPU reference required")
    require(canon(c["shape"])==canon(dict(tokens=tokens,vocab=vocab,bos=bos,sequence_sha256=sequence)),
            "sequence or geometry")
    require(all(a["model"]==gguf for a in c["arms"].values()),"model identity")
    require(c["arms"]["candidate"]!=c["arms"]["reference"],"identical run descriptors")
    for field in ("positions_sha256","receipt_sha256"):
        hashes=[r[field] for r in doc["shards"]]
        require(len(set(hashes))==len(hashes),"duplicate "+field)
        for x in hashes:
            digest(x)
    result=dict(model=model,gguf=gguf,contract=contract_pin,covered=checked["covered"],
                expected=(tokens//512)*255,complete=checked["complete"],
                missing=doc["missing_shards"],failed=doc["failed_or_incomplete_starts"],
                external_pins_recorded=checked["external_pins_recorded"],
                metrics=None,deploy=False,raw_rechecked=False)
    if not checked["complete"]:
        return result
    n=result["expected"]
    stats=[r["stats"] for r in doc["shards"]]
    def per_target(k):
        return math.fsum(r[k] for r in stats)/n
    metrics=dict(ppl_reference=math.exp(per_target("nll_cpu")),
                 ppl_candidate=math.exp(per_target("nll_arm")),
                 kl_reference_to_candidate=per_target("kl_sum"),
                 top1_agreements=sum(r["top1_agree"] for r in stats),
                 rmse=math.sqrt(per_target("sq_error_sum")/vocab),
                 max_abs=max(r["max_abs"] for r in stats))
    metrics["top1_fraction"]=metrics["top1_agreements"]/n
    for k,v in metrics.items():
        match(v,checked["full_metrics"][k],k)
    result["metrics"]=metrics
    return result


if __name__=="__main__":
    try:
        _,tag,path,pin,contract_pin=sys.argv
        r=assess(tag,wiki.read(Path(path),pin),contract_pin)
        print(canon(dict(summary=pin,**r)))
        sys.exit(0 if r["complete"] else 2)
    except (TypeError,ValueError,KeyError,IndexError,AttributeError,OSError,OverflowError) as e:
        print("HOLD",e,file=sys.stderr)
        sys.exit(1)
