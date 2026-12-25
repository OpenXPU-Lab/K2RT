# SPDX-License-Identifier: Apache-2.0
"""Unpriced compiler lowering for MAIN60's contiguous KV projection ABI."""
from dataclasses import asdict, dataclass
import math
import os
import struct
import threading

from .kl1_attention import Tensor
from .kl1_dense import Projection
from .kl1_flash59_native import Allocation, Binding, Context, Layout, Root, overlap, u64
from .kl1_kv60 import Append, KVLayout, plan_append
from .portfolio import check, digest, pin, vector


VERSION = 'kl1-gqa60-v1'
VIEWS = ('x', 'q', 'k_new', 'v_new', 'y')
WEIGHTS = ('q', 'k', 'v')
PROGRESS = (('started', 1), ('dense', 3), ('rope', 2), ('layer', 1))


def _f32(bits):
    check(type(bits) is int and 0 <= bits < 1 << 32, 'F32 scalar encoding')
    return struct.unpack('<f', struct.pack('<I', bits))[0]


@dataclass(frozen=True)
class GraphContract:
    proof: str
    normalized_f32: bool
    bias: bool = False
    extra_norm: bool = False
    adapters: bool = False
    custom_factors: bool = False
    position_remap: bool = False

    def __post_init__(self):
        check(pin(self.proof) and self.normalized_f32 is True and
              all(x is False for x in (self.bias, self.extra_norm, self.adapters,
                                      self.custom_factors, self.position_remap)), 'plain GQA graph')


@dataclass(frozen=True)
class Rotation:
    n_dims: int
    mode: int
    n_offs: int
    freq_base_bits: int
    freq_scale_bits: int
    attn_factor_bits: int
    ext_factor_bits: int = 0

    def __post_init__(self):
        check(vector((self.n_dims, self.mode, self.n_offs)) and self.n_dims in (64, 128)
              and self.mode == self.n_offs == 0, 'full adjacent RoPE')
        base, scale, attn, ext = self.scalars()
        check(all(map(math.isfinite, (base, scale, attn, ext))) and
              base > 1 and scale > 0 and attn > 0 and ext == 0, 'plain RoPE parameters')

    def scalars(self):
        return tuple(_f32(x) for x in (self.freq_base_bits, self.freq_scale_bits,
                                      self.attn_factor_bits, self.ext_factor_bits))

    def c_fields(self):
        base, scale, attn, ext = self.scalars()
        return dict(n_dims=self.n_dims, mode=self.mode, n_offs=self.n_offs,
                    freq_base=base, freq_scale=scale, attn_factor=attn, ext_factor=ext)


@dataclass(frozen=True)
class Weight:
    role: str
    k: int
    n: int
    weight_sha256: str
    generation: int
    owned: int = 0
    token: int = 0

    def __post_init__(self):
        check(self.role in WEIGHTS and vector((self.k, self.n), 1) and pin(self.weight_sha256) and
              u64(self.generation, 1) and u64(self.owned) and u64(self.token) and
              bool(self.owned) != bool(self.token), 'Q4_0 role or uploaded weight binding')

    def c_fields(self):
        return dict(owned=self.owned, token=dict(id=self.token), generation=self.generation)


@dataclass(frozen=True)
class Layer:
    weight: tuple
    rope: Rotation

    def __post_init__(self):
        check(type(self.rope) is Rotation and type(self.weight) is tuple and len(self.weight) == 3 and
              all(type(w) is Weight for w in self.weight) and tuple(w.role for w in self.weight) == WEIGHTS,
              'ordered Q/K/V weights and RoPE')
        check(len({w.generation for w in self.weight}) == 3 and
              len({(w.owned, w.token) for w in self.weight}) == 3, 'weight alias or repeated generation')

    def c_fields(self):
        return dict(weight=tuple(w.c_fields() for w in self.weight), rope=self.rope.c_fields(), reserved=0)


@dataclass(frozen=True)
class Session:
    kv: KVLayout
    context: Context
    model_epoch: int
    graph: GraphContract
    layers: tuple

    def __post_init__(self):
        check(type(self.kv) is KVLayout and self.kv.writer == 'f32-set-rows' and
              type(self.graph) is GraphContract and u64(self.model_epoch, 1), 'projection KV session contract')
        c = self.context
        check(type(c) is Context and type(c.pd) is int and c.pd == 0 and c.edition == self.kv.edition and
              all(u64(x, 1) for x in (c.common_runtime, c.generation, c.dense_owner, c.process, c.thread)) and
              pin(c.artifact) and (c.long_build is None if c.edition == 'short' else pin(c.long_build)),
              'Dense/Flash owner, generation or edition')
        check(type(self.layers) is tuple and len(self.layers) == self.kv.layers and
              all(type(layer) is Layer for layer in self.layers), 'complete ordered layer manifest')
        k = self.kv.dim * self.kv.heads
        n_kv = self.kv.dim * self.kv.kv_heads
        for layer in self.layers:
            check(layer.rope.n_dims == self.kv.dim and
                  tuple((w.k, w.n) for w in layer.weight) == ((k, k), (k, n_kv), (k, n_kv)),
                  'projection weights or RoPE do not match KV model geometry')
            check((self.kv.capacity - 1) * layer.rope.scalars()[1] <= 32768.0,
                  'RoPE session capacity exceeds the device position range')

    @property
    def signature(self):
        return digest((VERSION, self))

    def open_fields(self):
        """C fields. The caller writes config.bytes from sizeof in the ABI."""
        k, c = self.kv, self.context
        return dict(config=dict(layers=k.layers, capacity=k.capacity, max_rows=k.max_append, d=k.dim,
                                heads=k.heads, kv_heads=k.kv_heads, write_dtype=2, scale=_f32(k.scale_bits),
                                reserved=0, generation=c.generation, common_runtime=c.common_runtime,
                                model_epoch=self.model_epoch),
                    layers=tuple(layer.c_fields() for layer in self.layers), count=k.layers)


def _tight(dim, heads, rows, head_first):
    element, head, row = 4, 4 * dim, 4 * dim * heads
    if head_first:
        return Tensor(element, (dim, heads, rows), (element, head, row))
    return Tensor(element, (dim, rows, heads), (element, row, head))


def _layout(tensor):
    span = tensor.span()
    return Layout(tensor.shape + (1,), tensor.strides + (span,), span, 2)


@dataclass(frozen=True)
class LayerPlan:
    session: Session
    layer: int
    append: Append
    projections: tuple
    views: tuple

    @property
    def signature(self):
        return digest((VERSION, self.session.signature, self.layer, self.append.signature,
                       self.projections, self.views))

    def manifest(self):
        by_role = dict(zip(VIEWS, self.views, strict=True))
        dims = self.session.kv
        rope_views = tuple(_layout(_tight(dims.dim, heads, self.append.rows, True))
                           for heads in (dims.heads, dims.kv_heads))
        submissions = tuple(dict(role=role, operation=asdict(p.operation()), raw_q4_0_bytes=p.sizes()[0],
                                 input_bytes=p.sizes()[1], output_bytes=p.sizes()[2])
                            for role, p in zip(WEIGHTS, self.projections, strict=True))
        return dict(version=VERSION, signature=self.signature, session_signature=self.session.signature,
                    kv_append_signature=self.append.signature, step=self.append.step_fields(self.layer),
                    flash_physical_s=self.append.physical_s, projection=submissions,
                    views={role: dict(access={'x': 'read', 'y': 'write'}.get(role, 'readwrite'), **asdict(layout))
                           for role, layout in by_role.items()},
                    rope=dict(indices_offset=dims.identity_offset + 4*self.append.prefix,
                              indices_bytes_per_call=4*self.append.rows, in_place=('q', 'k_new'),
                              layout=tuple(asdict(x) for x in rope_views)),
                    scratch_logical_bytes=sum(v.span_bytes for v in self.views),
                    projected_bytes=sum(p.sizes()[2] for p in self.projections),
                    kv_written_bytes=2*self.append.rows*dims.row_bytes,
                    expected_progress=dict(PROGRESS), expected_kv_writes=2, expected_flash_calls=1,
                    expected_flash_probe=self.append.native.expected_probe())


def plan_layer(session, layer, prefix, rows, *, activation, oracles, finite_values_proof):
    """Describe one layer of an existing append; no cursor mutation or selection."""
    check(type(session) is Session and vector((layer, prefix, rows)) and
          layer < len(session.layers) and rows > 0, 'layer or append extent')
    check(pin(activation) and type(oracles) is tuple and len(oracles) == 3 and all(map(pin, oracles)),
          'same normalized X evidence and ordered Dense oracles')
    cfg, model_layer = session.kv, session.layers[layer]
    q = _tight(cfg.dim, cfg.heads, rows, False)
    y = _tight(cfg.dim, cfg.heads, rows, True)
    append = plan_append(cfg, prefix, q, y, scale_bits=cfg.scale_bits, model_epoch=session.model_epoch,
                         finite_values_proof=finite_values_proof, writer=cfg.writer)
    check((append.end - 1)*model_layer.rope.scalars()[1] <= 32768.0, 'RoPE position range')
    width = cfg.dim * cfg.heads
    kv = _tight(cfg.dim, cfg.kv_heads, rows, False)
    x = Tensor(4, (width, rows, 1), (4, 4*width, 4*width*rows))
    arithmetic = 'v7-k32' if rows == 1 else 'v7-dual-a8'
    projections = tuple(Projection(w.k, w.n, rows, w.weight_sha256, activation, oracle, arithmetic)
                        for w, oracle in zip(model_layer.weight, oracles, strict=True))
    views = (_layout(x), append.native.layouts[0], _layout(kv), _layout(kv), append.native.layouts[4])
    return LayerPlan(session, layer, append, projections, views)


def bind_layer(plan, bindings, resolve):
    """Validate five owner snapshots and produce call-local C field values."""
    check(type(plan) is LayerPlan and type(bindings) is tuple and len(bindings) == len(VIEWS) and
          callable(resolve), 'projection argument shape')
    c = plan.session.context
    check(c.process == os.getpid() and c.thread == threading.get_native_id(), 'Dense owner process or thread')
    roots, used, records = {}, [], []
    for role, binding, layout in zip(VIEWS, bindings, plan.views, strict=True):
        check(type(binding) is Binding and type(binding.root) is Root and u64(binding.offset), 'view binding')
        token = binding.root
        check(token.storage == 'managed' and token.owner == c.dense_owner and
              all(u64(x, 1) for x in (token.owner, token.id, token.generation)), 'managed Dense root token')
        if token not in roots:
            a = resolve(token)
            check(type(a) is Allocation and a.token == token and a.live is True and
                  type(a.pd) is int and a.pd == c.pd and u64(a.context_generation, 1) and
                  a.context_generation == c.generation and
                  all(u64(n, 1) for n in (a.base, a.bytes, a.reserved_base, a.reserved_bytes)) and
                  u64(a.reserved_base + a.reserved_bytes, 1) and a.base % 256 == 0 and
                  a.base == a.reserved_base + 256 and
                  a.reserved_bytes == ((a.bytes + 255)//256)*256 + 512,
                  'unverified root, guard or context generation')
            check(all(not overlap(a.reserved_base, a.reserved_bytes, b.reserved_base, b.reserved_bytes)
                      for b in roots.values()), 'distinct tokens alias a managed reservation')
            roots[token] = a
        a = roots[token]
        length = layout.span_bytes
        ptr = a.base + binding.offset
        align = 4 if role == 'y' else 32
        check((role == 'x' or a.writable is True) and binding.offset + length <= a.bytes and
              ptr % align == 0 and ptr >> 32 == (ptr + length - 1) >> 32,
              'view writability, extent, alignment or aperture')
        check(all(not overlap(ptr, length, p, n) for p, n in used), 'X/Q/K/V/Y overlap')
        used.append((ptr, length))
        records.append(dict(root=dict(owner=token.owner, id=token.id), offset=binding.offset))
    step = plan.append.step_fields(plan.layer)
    step.update({role: dict(**record, **asdict(layout), storage=1)
                 for role, record, layout in zip(VIEWS[1:], records[1:], plan.views[1:], strict=True)})
    # The adapter sets step.bytes to sizeof(k2rt_kv_step_v1), zeros each external
    # member, and passes the live cursor separately, without rebuilding it.
    request = dict(step=step, x=records[0]['root'], offset=records[0]['offset'])
    return dict(request=request, signature=digest((VERSION, plan.signature, bindings, tuple(roots.values()))))
