"""Selection of an M-tile layout for one validated quantization contract.

A policy instance belongs to one exact device+implementation identity. A miss
never changes precision. The caller may use a different admitted algorithm.
"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Problem:
    operation: str
    pd: int
    rows: tuple
    n: int
    k: int
    identity: str
    precision: str = "signed-int8-global-scale-f32"
    layout: str = "row-major-tile32"
    residency: str = "weights-hot"

    def __post_init__(self):
        if (not self.operation or not self.precision or not self.layout or not self.residency or not self.identity
            or type(self.pd) is not int or self.pd < 0 or type(self.rows) is not tuple or not self.rows
            or any(type(x) is not int or x<=0 for x in (*self.rows,self.n,self.k))):
            raise ValueError("invalid problem key")

def classify(ratios,threshold=.05):
    ratios=tuple(ratios)
    if not (0<threshold<1) or any(not isfinite(r) or r<=0 for r in ratios):
        raise ValueError("invalid paired measurements")
    if ratios and all(v<=1-threshold for v in ratios):return "packed"
    if ratios and all(v>=1/(1-threshold) for v in ratios):return "separate"
    return None

class ResidentPolicy:
    def __init__(self):
        self._routes={}

    def observe(self,problem,training,validation):
        """Accept only distinct workload draws, verified externally for accuracy.

        Each record has a hash of the complete numerical output, ordered warm
        pairs and observed submission counts. Submitted cells are never timed
        by a host-only estimate.
        """
        if not isinstance(problem,Problem) or problem.residency!="weights-hot":
            raise ValueError("unqualified operating point")
        self._routes.pop(problem,None)
        if training["output_sha256"]==validation["output_sha256"]:
            return None
        calls=((sum(problem.rows)+31)//32,sum((m+31)//32 for m in problem.rows))
        if calls[0]==calls[1]:return None
        order=set()
        winners=set()
        for draw in (training,validation):
            if (draw["packed_calls"],draw["separate_calls"])!=calls or draw["rc"]!=0:
                raise ValueError("unverified launch counts or failure")
            order.update(x["first"] for x in draw["warm_pairs"])
            winners.add(classify(x["packed_over_separate"] for x in draw["warm_pairs"]))
        if order!={"separate","packed"} or len(winners)!=1 or None in winners:return None
        self._routes[problem]=winners.pop()
        return self._routes[problem]

    def lookup(self,problem):
        return self._routes.get(problem)
