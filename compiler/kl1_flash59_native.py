# SPDX-License-Identifier: Apache-2.0
"""Lower a KL1 Flash plan to the existing Flash59 C descriptor, without device calls."""

import ctypes as C
from dataclasses import dataclass
import os
import struct
import threading

from compiler.kl1_attention import Flash, build
from compiler.kl1_resident import Workload
from compiler.portfolio import Offer, Registry, View, check, digest, pin, vector


ENTRY = 'k2rt_flash_get_api'
ABI_REQUEST = (1,0,0,0,48)  # major, minor_min, minor_max, reserved, table_capacity
CONTRACT = 'row-kq'
CAPACITY = {'short': (256,512), 'long': (256,512,768,1024)}
REQUIRED_ENV = (
    ('K2RT_KL1_FLASH_NATIVE','1'), ('K2RT_KL1_ROW58','1'), ('K2RT_KL1_TG58','0'),
    ('K2RT_KL1_KV57','0'), ('K2RT_KL1_KV57_WHOLE','0'), ('KUNLUN_M1_FAST','0'),
    ('KUNLUN_PP_FAST','0'), ('KUNLUN_FLASH_KV_DMA','0'), ('KUNLUN_FLASH_KV_MAX','0'),
    ('KUNLUN_FLASH_DECODING','0'), ('KUNLUN_FLASH_PIPELINE','0'), ('KUNLUN_FLASH_TG_GROUP','0'),
    ('KUNLUN_LARGE_PP','1'), ('KUNLUN_FLASH_BLOCK','512'), ('KUNLUN_FLASH_QUERY_TILE','128'),
    ('KUNLUN_FLASH_KQ','reuse1024'), ('KUNLUN_FLASH_PV','narrow'), ('KUNLUN_FLASH_ONLINE','ordered'),
)
ABSENT_ENV = {'KUNLUN_FLASH_TRACE','KUNLUN_FLASH_DECODING_PROFILE'}
SOURCE, TARGET = View('q-k-v-mask','pd0'), View('f32','pd0')


class RootV1(C.Structure):
    _fields_ = [('owner',C.c_uint64), ('id',C.c_uint64)]


class ExternalV1(C.Structure):
    _fields_ = [('base',C.c_uint64), ('bytes',C.c_uint64), ('generation',C.c_uint64),
                ('pd',C.c_uint32), ('reserved',C.c_uint32)]


class ViewV1(C.Structure):
    _fields_ = [('ne',C.c_uint32*4), ('nb',C.c_uint32*4), ('offset',C.c_uint64), ('span_bytes',C.c_uint64),
                ('dtype',C.c_uint32), ('storage',C.c_uint32), ('root',RootV1), ('external',ExternalV1)]


class DescV1(C.Structure):
    _fields_ = [('bytes',C.c_uint32), ('contract',C.c_uint32), ('generation',C.c_uint64),
                ('common_runtime',C.c_void_p), ('views',ViewV1*5), ('scale',C.c_float), ('reserved',C.c_uint32),
                ('borrow_owner',C.c_void_p), ('validate_external',C.c_void_p)]


def verify_table(major, minor, written, size, reserved):
    """Check the negotiated v1 header after get_api returns success."""
    values = (major,minor,written,size,reserved)
    check(C.sizeof(C.c_void_p)==8 and vector(values) and values==(1,0,48,48,0), 'Flash59 C table')


@dataclass(frozen=True)
class Layout:
    ne: tuple
    nb: tuple
    span_bytes: int
    dtype: int


@dataclass(frozen=True)
class NativePlan:
    graph: object
    edition: str
    layouts: tuple
    signature: str

    def expected_probe(self, borrowed=0):
        plan = self.graph
        m, s = plan.request.q.shape[1], plan.request.k.shape[1]
        check(type(borrowed) is int and 0 <= borrowed <= 4, 'borrow count')
        return dict(query_rows=m, query_slices=len(plan.parts), key_blocks=sum(p.blocks for p in plan.parts),
                    row_kernel_launches_expected=plan.explicit_core, managed_views=5-borrowed,
                    borrowed_views=borrowed, q_copies_expected=sum(p.copies[0] for p in plan.parts),
                    kv_copies_expected=sum(sum(p.copies[1:]) for p in plan.parts),
                    q_cast_calls_expected=plan.casts, block=min(s,512), query_tile=128)

    @property
    def common_hbm_floor(self):
        return sum(self.graph.scratch.values())


def plan_native(request, edition):
    """Geometry only. Editions share a C table version, not an image or cost scope."""
    check(type(request) is Flash and edition in CAPACITY and request.contract == CONTRACT, 'Flash59 contract')
    d,m,h = request.q.shape
    _,s,hk = request.k.shape
    check((d,h,hk) in ((128,16,2),(64,32,4)) and m <= 129 and s in CAPACITY[edition]
          and (m <= 128 or request.q.strides[1] % 32 == 0)
          and all(n <= 65536 for v in request.views() for n in v.shape), 'Flash59 shape or split pitch')
    layouts = tuple(Layout(v.shape+(1,), v.strides+(v.span(),), v.span(), 1 if v.width == 2 else 2)
                    for v in request.views())
    graph = build(request)
    signature = digest(('k2rt-flash59-c-v1.0', edition, CONTRACT, request, layouts, REQUIRED_ENV))
    return NativePlan(graph, edition, layouts, signature)


def verify_profile(env):
    check(dict(REQUIRED_ENV).items() <= env.items() and not ABSENT_ENV & env.keys(), 'Flash59 process policy')


def u64(x, lo=0):
    return type(x) is int and lo <= x < 1 << 64


@dataclass(frozen=True)
class Context:
    # The embedding adapter supplies live values from the already-open Dense context.
    common_runtime: int
    generation: int
    dense_owner: int
    process: int
    thread: int
    pd: int
    edition: str
    artifact: str
    # External build inventory proves both translation units used the long contract.
    long_build: str | None = None


@dataclass(frozen=True)
class Root:
    storage: str
    owner: int
    id: int
    generation: int


@dataclass(frozen=True)
class Allocation:
    token: Root
    base: int
    bytes: int
    pd: int
    context_generation: int
    # Managed reservations include both guards. Borrowed roots describe their actual extent.
    reserved_base: int
    reserved_bytes: int
    writable: bool
    live: bool = True


@dataclass(frozen=True)
class Binding:
    root: Root
    offset: int


@dataclass(frozen=True)
class Borrow:
    # These pointers belong to the app's existing native owner and validator.
    owner: int
    validator: int


@dataclass(frozen=True)
class Reservation:
    # HBM ranges are counted once regardless of how many matching views are used.
    root_bytes: int
    other_resident_bytes: int
    common_overhead_bytes: int
    common_hbm_floor: int

    @property
    def hbm_bound(self):
        return self.root_bytes + self.other_resident_bytes + self.common_overhead_bytes + self.common_hbm_floor


@dataclass(frozen=True)
class Bound:
    descriptor: DescV1
    reservation: Reservation
    signature: str
    context: Context


def overlap(a, n, b, m):
    return a < b+m and b < a+n


def _span(base, length):
    return u64(base,1) and u64(length,1) and base+length < 1<<64


def bind_native(plan, context, env, bindings, resolve, *, other_resident_bytes, common_overhead_bytes,
                borrow=None, other_managed=()):
    """Build a call-local descriptor from owner-resolved roots. The ABI rechecks on probe/run."""
    verify_profile(env)
    check(type(plan) is NativePlan and type(context) is Context and isinstance(bindings,tuple) and len(bindings)==5
          and callable(resolve) and C.sizeof(C.c_void_p)==8 and C.sizeof(DescV1)==568, 'ABI shape or bitness')
    check(type(context.pd) is int and context.pd==0 and context.edition==plan.edition and pin(context.artifact)
          and (context.long_build is None if plan.edition=='short' else pin(context.long_build))
          and context.process==os.getpid() and context.thread==threading.get_native_id()
          and all(u64(v,1) for v in (context.common_runtime,context.generation,context.dense_owner)), 'owner, target or generation')
    check(vector((other_resident_bytes,common_overhead_bytes)), 'additional reservation')
    roots = {}
    used = []
    out = DescV1()
    out.bytes, out.contract, out.generation = C.sizeof(out), 1, context.generation
    out.common_runtime = context.common_runtime
    out.scale, = struct.unpack('<f',struct.pack('<I',plan.graph.request.scale_bits))
    for i,(shape,ref) in enumerate(zip(plan.layouts,bindings,strict=True)):
        check(type(ref) is Binding and type(ref.root) is Root and u64(ref.offset), 'view binding')
        key = ref.root
        check(key.storage in ('managed','borrowed') and u64(key.owner,1) and u64(key.id)
              and u64(key.generation,1), 'root token')
        if key not in roots:
            roots[key] = resolve(key)
        found = roots[key]
        check(type(found) is Allocation and found.token==key and found.live is True and type(found.pd) is int
              and found.pd==0 and found.context_generation==context.generation and _span(found.base,found.bytes)
              and _span(found.reserved_base,found.reserved_bytes) and found.reserved_base <= found.base
              and found.base+found.bytes <= found.reserved_base+found.reserved_bytes, 'unverified allocation')
        check(ref.offset+shape.span_bytes <= found.bytes, 'view escapes root')
        ptr = found.base+ref.offset
        check(ptr % (32 if i<3 else 4)==0 and ptr>>32==(ptr+shape.span_bytes-1)>>32, 'view alignment or aperture')
        abi = out.views[i]
        abi.ne[:], abi.nb[:] = shape.ne, shape.nb
        abi.offset, abi.span_bytes, abi.dtype = ref.offset, shape.span_bytes, shape.dtype
        if key.storage=='managed':
            check(key.owner==context.dense_owner and key.id and
                  found.base % 256 == 0 and found.base == found.reserved_base+256 and
                  found.reserved_bytes == ((found.bytes+255)//256)*256+512 and
                  (i<4 or found.writable is True), 'managed root ownership, guards or output')
            abi.storage, abi.root = 1, RootV1(key.owner,key.id)
        else:
            check(i<4 and not key.id and type(borrow) is Borrow and u64(borrow.owner,1) and
                  u64(borrow.validator,1) and key.owner==borrow.owner and
                  (found.base,found.bytes)==(found.reserved_base,found.reserved_bytes), 'untrusted external borrow')
            out.borrow_owner, out.validate_external = borrow.owner, borrow.validator
            abi.storage, abi.external = 2, ExternalV1(found.base,found.bytes,key.generation,0,0)
        used.append((ptr,shape.span_bytes))
    y, n = used[-1]
    check(not any(overlap(y,n,x,m) for x,m in used[:-1]), 'output aliases an input')
    spans = [(a.reserved_base,a.reserved_bytes) for a in roots.values()]
    check(all(not overlap(*a,*b) for i,a in enumerate(spans) for b in spans[i+1:]), 'distinct root reservations alias')
    others = tuple(other_managed)
    check(all(_span(base,n) for base,n in others) and sum(n for _,n in others)<=other_resident_bytes,
          'unverified or uncharged managed reservation')
    occupancy = spans+list(others)
    check(all(not overlap(*a,*b) for i,a in enumerate(occupancy) for b in occupancy[i+1:]), 'live reservations alias')
    reserve = Reservation(sum(n for _,n in spans),other_resident_bytes,common_overhead_bytes,plan.common_hbm_floor)
    return Bound(out,reserve,plan.signature,context)


def probe_matches(plan, bound, probe):
    """Check completed probe fields before the caller lets its synchronous ABI execute."""
    borrowed = sum(view.storage == 2 for view in bound.descriptor.views)
    expected = plan.expected_probe(borrowed)
    check(plan.signature == bound.signature and probe == expected and
          all(type(n) is int for n in probe.values()), 'runtime probe drift')


def completed(plan, bound, result):
    """Accept a successful synchronous result's hit counts, never infer physical launches."""
    check(type(result) is dict and result.keys()=={'plan','common_slices','workspace_hbm','workspace_l3'}, 'result extent')
    probe_matches(plan,bound,result['plan'])
    check(type(result['common_slices']) is int and result['common_slices']==len(plan.graph.parts)
          and vector((result['workspace_hbm'],result['workspace_l3'])), 'native completion or workspace drift')


@dataclass(frozen=True)
class MeasuredNative:
    # Construct from authenticated actual branch receipts. A component or mock has no offer.
    scope: str
    level: str
    windows: tuple
    reviews: tuple
    differences: tuple
    guarded: bool
    orders: tuple
    samples: tuple
    peak: tuple
    native_hits: tuple
    physical: tuple


def measurement_scope(work, plan, context):
    return digest(('flash59-same-artifact-native-off-on',work.model,work.inventory,work.limits.hardware,
                   work.backend,context.artifact,context.long_build,plan.signature))


def register_native(registry, work, plan, context, bound, measurement, lower):
    """Register the measured owner-on implementation in the existing Portfolio only."""
    check(type(registry) is Registry and type(work) is Workload and type(plan) is NativePlan
          and type(bound) is Bound and type(context) is Context and type(measurement) is MeasuredNative
          and callable(lower) and work.pd==context.pd==0 and work.backend==context.artifact
          and plan.edition==context.edition and bound.context==context and bound.signature==plan.signature
          and work.limits.requests==1 and CONTRACT in work.limits.contracts,
          'native workload or binding')
    check(measurement.level=='verified-region-same-artifact-native-off-on' and measurement.guarded is True and
          measurement.scope==measurement_scope(work,plan,context) and
          isinstance(measurement.windows,tuple) and len(measurement.windows)==8 and
          isinstance(measurement.reviews,tuple) and len(measurement.reviews)==4 and
          all(map(pin,measurement.windows+measurement.reviews)) and
          len(set(measurement.windows+measurement.reviews))==12 and
          vector(measurement.differences) and measurement.differences==(0,0,0,0), 'no measured equivalence')
    check(measurement.orders==('ABBA','BAAB') and isinstance(measurement.samples,tuple) and
          len(measurement.samples)==2 and all(vector(s,1) and len(s)==4 for s in measurement.samples), 'two timing orders')
    check(vector(measurement.native_hits) and measurement.native_hits==(0,1,1,0,1,0,0,1) and
          isinstance(measurement.physical,tuple) and len(measurement.physical)==8 and all(
              vector(p) and len(p)==3 and p[0]>0 and p[1:]==(0,0) for p in measurement.physical), 'actual dispatch scope')
    a,b = measurement.samples
    check(a[1]+a[2] < a[0]+a[3] and b[0]+b[3] < b[1]+b[2], 'incumbent wins an order')
    q = bound.reservation
    check(q.common_hbm_floor==plan.common_hbm_floor and q.other_resident_bytes>=work.shared_reserve
          and q.common_hbm_floor+q.common_overhead_bytes<=work.extra_budget and vector(measurement.peak)
          and len(measurement.peak)==2 and measurement.peak[1]==0 and measurement.peak[0]>=q.hbm_bound, 'physical budget')
    offer = Offer('flash59-native', (plan.graph.request.operation(),), SOURCE,TARGET,work.limits.hardware,
                  frozenset(('pd0',context.artifact)),CONTRACT,measurement.peak,(a[1],a[2],b[0],b[3]),
                  digest((measurement,plan.signature)))
    check(offer.fits(work.limits), 'portfolio capability or capacity')
    # The adapter performs fresh root resolution, probe verification and synchronous run at invocation.
    registry.register(offer,lambda:lower(plan,offer.proof,offer.peak))
    return offer
