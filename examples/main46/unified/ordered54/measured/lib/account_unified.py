"""Compose the existing Joint and HC40 ledgers, accounting QSA first."""
import re

from account40 import joint as hc_account,FIXED_PDS
from account_joint_direct import account as qsa_account,CALL


def account(base,log,delta,layers,mode,pds):
    if pds!=FIXED_PDS or mode not in ("candidate","control"):
        raise ValueError("unified mode or HC placement")
    baseline=40 if mode=="candidate" else 34
    binding=re.findall(r"^K46 QSA unified bindings pd0_base=(\d+) pd0_final=(\d+) pd1=(\d+) cap=(\d+)$",
                       log,re.MULTILINE)
    arena=re.findall(r"^K46 QSA unified arena pd=([01]) bytes=(\d+)$",log,re.MULTILINE)
    if binding!=[(str(baseline),str(baseline+2),str(baseline),"56")] or arena!=[("0","427776")]:
        raise ValueError("unified QSA arena or per-domain image bindings")
    if any(int(n)>8 for _,n,*_ in CALL.findall(log)):
        raise ValueError("unified QSA pilot row cap")
    final=re.findall(r"^K41 ready allocations=\d+ bindings=(\d+) ",log,re.MULTILINE)
    if final!=[str(baseline*2+2)]:
        raise ValueError("unified Native17 total image bindings")
    def hc(adjusted,remaining,layer_ids):
        return hc_account(base,adjusted,remaining,layer_ids,mode,pds,is_joint=True)
    result=qsa_account(hc,log,delta,layers,required_slots=37)
    result["qsa_direct"]["bindings"]={"base":[baseline,baseline],"final":[baseline+2,baseline],"cap":56}
    return result
