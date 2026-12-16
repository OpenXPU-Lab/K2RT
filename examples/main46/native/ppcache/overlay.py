# SPDX-License-Identifier: Apache-2.0
"""Opt-in multirow GDN cache hits with the original byte-exact predicates."""
from pathlib import Path

FLAG="K2RT46_GDN_CACHE_BATCH"

def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("GDN batch cache overlay drift: "+old)
    return text.replace(old,new)

def apply(files):
    key="gdn_owner.inc"
    owner=files[key]
    if isinstance(owner,Path):
        owner=owner.read_bytes()
    text=owner.decode("utf-8")
    text=once(text,"    const bool cache_on=gdn_state_cache_enabled();",'''    const bool cache_on=gdn_state_cache_enabled();
    static const bool cache_batch=[] {
        const auto* flag=std::getenv("K2RT46_GDN_CACHE_BATCH");
        return flag && std::strcmp(flag,"1")==0;
    }();''')
    text=once(text,"cache_on && rows==1,history,state","cache_on && (rows==1 || cache_batch),history,state")
    # Keep pre-state failure in the same cache invalidation envelope as
    # transfer, execution, result validation and retirement failures.
    text=once(text,'''    rc(k2rt_v04_report_state(s,&prior),"GDN pre-state");
    try {''','''    try {
        rc(k2rt_v04_report_state(s,&prior),"GDN pre-state");''')
    out=dict(files)
    out[key]=text.encode()
    return out

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with a.output.open("xb") as f:
        f.write(apply({"gdn_owner.inc":a.input})["gdn_owner.inc"])
