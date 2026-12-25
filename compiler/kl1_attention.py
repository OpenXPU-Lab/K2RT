# SPDX-License-Identifier: Apache-2.0
"""Per-query Flash planning for KL1. No environment mutation or device access.

Inputs are views of live tensors, in byte strides, with one batch and one
broadcast mask. The mask proof binds the caller's verified finite ranges,
causal positions, at least one visible cell per query and -inf exclusions.
For F32 queries, qualification covers finite values after the F16 cast
as well as before it. A descriptor by itself cannot establish this.
The runtime still validates ownership, extents, liveness and aliasing.
"""
from dataclasses import dataclass
from .kl1_resident import Workload
from .portfolio import Op, Offer, Registry, View, check, digest, pin, vector


@dataclass(frozen=True)
class Tensor:
    width: int
    shape: tuple
    strides: tuple

    def __post_init__(self):
        check(type(self.width) is int and self.width in (2,4)
              and vector(self.shape,1) and vector(self.strides,1)
              and len(self.shape)==len(self.strides)==3 and self.strides[0]==self.width,
              "one F16 or F32 channel per element")
        span = self.width
        for stride,n in sorted(zip(self.strides,self.shape)):
            check(stride < 1<<31 and not stride % self.width and (n==1 or stride>=span),
                  "overlap or invalid pitch")
            span += (n-1)*stride
        check(span < 1<<31, "device descriptor span")

    def span(self):
        return self.width + sum((n-1)*step for n,step in zip(self.shape,self.strides))

    def dense(self):
        step = self.width
        for dim,stride in zip(self.shape,self.strides):
            if dim>1 and stride!=step:
                return False
            step *= dim
        return True


@dataclass(frozen=True)
class Flash:
    q: Tensor
    k: Tensor
    v: Tensor
    mask: Tensor
    y: Tensor
    scale_bits: int
    # row-kq multiplies Qpeak while dequantizing KQ. row-online postpones
    # it to ordered softmax. These contracts must never share measurements.
    contract: str
    mask_proof: str

    def __post_init__(self):
        check(all(type(t) is Tensor for t in self.views()), "Flash inputs")
        d,m,h = self.q.shape
        _,s,hk = self.k.shape
        check(d in (64,128) and m<=1024 and h<=128 and not h%hk and
              s<=16384 and s%32==0 and self.k.shape==self.v.shape==(d,s,hk)
              and self.k.width==self.v.width==2 and self.y.width==4 and
              self.y.shape==(d,h,m), "head grouping, extent or type")
        check(self.mask.shape[0]==s and self.mask.shape[1]>=m and self.mask.shape[2]==1 and
              self.mask.strides[1]<=1<<20 and self.mask.strides[1]%4==0 and
              pin(self.mask_proof), "mask broadcast and visibility")
        check(type(self.scale_bits) is int and 0<=self.scale_bits<1<<32 and
              (self.scale_bits & 0x7f800000)!=0x7f800000 and
              self.contract in ("row-kq","row-online"), "arithmetic")

    def views(self):
        return (self.q,self.k,self.v,self.mask,self.y)

    def operation(self):
        d,m,h = self.q.shape
        _,s,hk = self.k.shape
        return Op("flash", (m,s,d,h,hk), f"f{8*self.q.width},f16,f16,f{8*self.mask.width}->f32",digest(self))


@dataclass(frozen=True)
class Slice:
    rows: int
    offsets: tuple
    score_bytes: int
    pairs_bytes: int
    ranges_bytes: int
    copy_bytes: int
    copies: tuple
    cast_bytes: int
    blocks: int


@dataclass(frozen=True)
class Plan:
    request: Flash
    phase: str
    parts: tuple

    @property
    def explicit_core(self):
        # Two visibility scans, one Q range and the final output. Each
        # block contributes KQ, ordered softmax and PV. Casts use XDNN.
        return sum(4+3*p.blocks for p in self.parts)

    @property
    def casts(self):
        return sum(p.cast_bytes>0 for p in self.parts)

    @property
    def packs(self):
        return sum(sum(p.copies) for p in self.parts)

    def native_plan(self):
        """Expected descriptors for one supported v1 call, excluding storage tokens."""
        req = self.request
        d,m,h = req.q.shape
        _,s,hk = req.k.shape
        # Match the v1 ABI's conservative Q pitch restriction at
        # the first split, even when the second offset is itself aligned.
        check(req.contract=="row-kq" and m<=129 and s in (256,512) and
              (m<=128 or req.q.strides[1]%32==0) and
              all(n<=65536 for tensor in req.views() for n in tensor.shape) and
              (d,h,hk) in ((128,16,2),(64,32,4)) and len(self.parts)==(m+127)//128,
              "outside the native v1 single-call shape screen")
        return dict(query_rows=m, query_slices=len(self.parts),
                    key_blocks=sum(p.blocks for p in self.parts),
                    row_kernel_launches_expected=self.explicit_core,
                    q_copies_expected=sum(p.copies[0] for p in self.parts),
                    kv_copies_expected=sum(sum(p.copies[1:]) for p in self.parts),
                    q_cast_calls_expected=self.casts, block=min(s,512),query_tile=128)

    @property
    def scratch(self):
        # Slices reuse storage after completion. Charge score + partials
        # even if an L3 reservation succeeds. The same call can need HBM
        # after an unsuccessful reservation. The owner must also budget
        # for allocator rounding, existing buffers, SDK, code and guards.
        sizes = dict(peaks=8192, config=256)
        for name in ("score","pairs","ranges","copy","cast"):
            sizes[name] = max(getattr(p,name+"_bytes") for p in self.parts)
        return sizes


def build(request, *, serial=False):
    """Lower queries only. Keys, values and absolute mask columns never move."""
    check(type(request) is Flash and type(serial) is bool, "request")
    q,k,v,mask,y = request.views()
    d,m,h = q.shape
    _,s,hk = k.shape
    block = min(s,512)
    width = 1 if serial else 128
    parts = []
    for first in range(0,m,width):
        n = min(m-first,width)
        active = h//hk if n==1 else n
        total = n*h*(4*block+8*d+32)
        check(active*block*2 <= 128<<10 and total <= 16<<20, "Flash workspace")
        offsets = (first*q.strides[1],0,0,first*mask.strides[1],first*y.strides[2])
        local = Tensor(q.width,(d,n,h),q.strides)
        copies = 0
        casts = 0
        packing = [0,0,0]
        for index,t in enumerate((local,k,v)):
            count = t.shape[0]*t.shape[1]*t.shape[2]
            if t.width==2 and t.span()==count*2:
                continue
            if not t.dense():
                copies += t.width*count
                packing[index] = 1
            if t.width==4:
                casts += count*2
        parts.append(Slice(n, offsets, total, (4*s+255)//256*256, n*h*32,
                           copies, tuple(packing), casts, (s+511)//512))
    return Plan(request, "decode" if m==1 else "prefill", tuple(parts))


@dataclass(frozen=True)
class Qualification:
    """Construct only from verified run records for a single deployment scope.

    reviews/differences correspond to single-query equivalence, rollback,
    changed future positions, and complete model equivalence. Authenticated
    upstream receipts must also establish input identity, configuration,
    model quality and both unprofiled timing orders. No synthetic component
    diagnostic alone yields this object. peak is a per-domain reservation
    for both arms, including a safe bound for fallback to HBM. Sampled
    HBM use alone does not prove it.
    """
    scope: str
    artifact: str
    hardware: str
    pd: int
    inputs: str
    oracle: str
    output: str
    reviews: tuple
    differences: tuple
    peak: tuple
    guarded: bool
    orders: tuple
    samples: tuple

    def offers(self, work, request):
        check(type(work) is Workload and type(request) is Flash and
              self.scope==digest((work.model,work.inventory,request)) and
              self.artifact==work.backend and self.hardware==work.limits.hardware and
              type(self.pd) is int and self.pd==work.pd==0 and
              request.contract in work.limits.contracts and work.limits.requests==1,
              "unqualified artifact or arithmetic")
        check(all(map(pin,(self.inputs,self.oracle,self.output))) and self.output==self.oracle
              and self.guarded is True and type(self.reviews) is tuple and len(self.reviews)==4
              and all(map(pin,self.reviews)) and len(set(self.reviews))==4
              and vector(self.differences) and self.differences==(0,0,0,0), "numerical proof")
        check(self.orders==("ABBA","BAAB") and type(self.samples) is tuple and len(self.samples)==2
              and all(vector(s,1) and len(s)==4 for s in self.samples), "order evidence")
        timings = {arm:tuple(value for order,times in zip(self.orders,self.samples)
                             for a,value in zip(order,times) if a==arm) for arm in "AB"}
        # Prefer the incumbent on disagreement. A favorable pooled median
        # cannot override a negative result in either order.
        both = all(sum(timings["B"][i:i+2])<sum(timings["A"][i:i+2]) for i in (0,2))
        for arm in ("AB" if both else "A"):
            plan = build(request, serial=arm=="A")
            scratch = sum(plan.scratch.values())
            minimum = sum(v.span() for v in request.views()) + work.shared_reserve + scratch
            check(vector(self.peak) and len(self.peak)==2 and not self.peak[1] and
                  self.peak[0] >= minimum and scratch<=work.extra_budget, "physical reservation")
            offer = Offer("row-single" if arm=="A" else "row-batch", (request.operation(),),
                          View("q-k-v-mask","pd0"), View("f32","pd0"), self.hardware,
                          frozenset(("pd0",self.artifact)),request.contract,self.peak,
                          timings[arm],digest((self,plan)))
            yield plan,offer


def compile_flash(work, request, comparison, lower, *, catalog=None):
    """Select at compile time. A lowerer binds the existing native context."""
    check(type(comparison) is Qualification and callable(lower), "closed evidence")
    registry = Registry()
    registry.register_many((offer,lambda p=plan,o=offer:lower(p,o.recipe))
                           for plan,offer in comparison.offers(work,request))
    return registry.choose((request.operation(),), View("q-k-v-mask","pd0"), View("f32","pd0"),
                           work.limits, catalog=catalog)
