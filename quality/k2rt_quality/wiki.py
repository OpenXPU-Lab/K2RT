# SPDX-License-Identifier: Apache-2.0
"""Secondary consistency audit of pinned paired evaluation summaries."""
import math
import json
from pathlib import Path

from .integrity import canon,digest,require,sha,unique
from . import collection as old
from . import positions as STRICT

def bounded(x,y,label):
    # Same compact-statistic comparison envelope used by MAIN60.
    require(x<=y or math.isclose(x,y,rel_tol=5e-13,abs_tol=5e-14),label)


def reconcile(r,vocab):
    stats=r["stats"]
    points=r["extremes"]
    n=r["targets"]
    seen={}
    for name,p in points.items():
        require(set(p)=={"chunk","logit_position","target_position","global_target",
                         "value","nll_candidate_minus_reference","top1_agrees"},"point fields")
        agree=p["top1_agrees"]
        delta=p["nll_candidate_minus_reference"]
        require(type(agree) is bool and type(delta) in (int,float) and math.isfinite(delta),
                "point types")
        key=p["global_target"]
        require(seen.setdefault(key,(agree,delta))==(agree,delta),"inconsistent same position")
        bounded(abs(delta),points["absolute_nll_delta"]["value"],"point NLL envelope")
        bounded(delta,stats["nll_arm"],"candidate NLL")
        bounded(-delta,stats["nll_cpu"],"reference NLL")
    yes=sum(t for t,_ in seen.values())
    require(yes<=stats["top1_agree"]<=n-len(seen)+yes,"Top1 envelope")
    k=points["kl"]["value"]
    d=points["absolute_nll_delta"]["value"]
    a=stats["max_abs"]
    bounded(k,stats["kl_sum"],"KL maximum exceeds sum")
    bounded(stats["kl_sum"]/n,k,"KL mean exceeds maximum")
    bounded(abs(stats["nll_arm"]-stats["nll_cpu"])/n,d,"NLL mean exceeds maximum")
    bounded(a*a,stats["sq_error_sum"],"squared maximum exceeds sum")
    bounded(stats["sq_error_sum"]/(n*vocab),a*a,"mean square exceeds squared maximum")
    # Each logit shift is in [-a,a]. The log partition shift lies there too.
    bounded(max(k,d),2*a,"log probability envelope")


def review(doc):
    result=old.replay(STRICT,doc)
    require(type(doc["external_receipt_pins_checked"]) is bool,"external pin flag")
    rows=doc["shards"]
    digest(doc["positions_sha256"])
    if len(rows)==1:
        require(rows[0]["positions_sha256"]==doc["positions_sha256"],"single table hash")
    for r in rows:
        reconcile(r,doc["contract"]["shape"]["vocab"])
    return dict(**result,covered=doc["covered_targets"],external_pins_recorded=doc["external_receipt_pins_checked"],
                raw_rechecked=False,deploy=False)


def read(path,pin):
    raw=path.read_bytes()
    require(sha(raw)==pin,"summary pin")
    return json.loads(raw,object_pairs_hook=unique)
