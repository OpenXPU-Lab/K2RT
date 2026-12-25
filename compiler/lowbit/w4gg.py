# SPDX-License-Identifier: Apache-2.0
"""Descriptor and capacity admission only for derived group-scaled four-bit panels."""

from dataclasses import dataclass
from typing import ClassVar

from compiler.portfolio import check, digest, names, pin, vector
from .capacity import Budget, Shard, Span
from .formats import Weight
from .provider import Precision


@dataclass(frozen=True)
class DenseSource:
    """Identity of the exact row-major source tensor supplied to the quantizer."""

    name: str
    dtype: str
    n: int
    k: int
    sha256: str

    def __post_init__(self):
        check(names(self.name, self.dtype) and self.dtype in ("f16", "bf16", "f32")
              and vector((self.n, self.k), 1) and pin(self.sha256)
              and self.n * self.k * (4 if self.dtype == "f32" else 2) < 2**64,
              "invalid dense source")


N32 = "n32.group.k-pair.lane.s4.lo-first.v1"


@dataclass(frozen=True)
class W4Gg:
    """One proposed encoding. It is not a GGML type or a native entry.

    This revision describes two separate planes, with complete groups along K.
    Each row of codes has two signed nibbles per byte. Each row of scales
    has one little-endian scale per group. No implicit padding or zero points.
    """

    group_size: int
    scale_dtype: str
    layout: str
    precision: Precision
    quantizer_sha256: str
    format: ClassVar[str] = "W4-Gg"
    descriptor_only: ClassVar[bool] = True

    def __post_init__(self):
        check(type(self.group_size) is int and 0 < self.group_size < 2**63
              and self.group_size % 2 == 0, "group must contain complete nibble pairs")
        check(names(self.layout, self.scale_dtype)
              and self.layout in ("nk.s4.lo-first.v1", "nk.s4.hi-first.v1", N32)
              and self.scale_dtype in ("f16", "bf16", "f32") and pin(self.quantizer_sha256),
              "unsupported W4-Gg panel encoding or missing quantizer identity")
        p = self.precision
        check(type(p) is Precision and p.scale == self.scale_dtype
              and names(p.activation, p.accumulator, p.rounding, p.reduction)
              and p.reduction != "none", "explicit W4-Gg arithmetic and reduction order required")

    @property
    def scale_bytes(self):
        return 4 if self.scale_dtype == "f32" else 2


def g128_b(quantizer_sha256):
    """Describe the two-plane G128 research contract without registering a kernel."""
    precision = Precision("f32", "s8.full-row.peak127.residual2", "s4xs8.k128",
                          "i32.dot.f32.split", "f32", "f16", "rn32.separate-products.add.scale",
                          "f32.positive-zero.increasing-group", "f32", scale_subnormals="preserve")
    return W4Gg(128, "f16", N32, precision, quantizer_sha256)


@dataclass(frozen=True)
class DerivedPanel:
    """Bind a transform to its source without retyping the original matrix."""

    source: Weight | DenseSource
    encoding: W4Gg
    shards: tuple[Shard, ...]

    def __post_init__(self):
        check(type(self.source) in (Weight, DenseSource) and type(self.encoding) is W4Gg
              and type(self.shards) is tuple and self.shards
              and all(type(s) is Shard for s in self.shards)
              and len({s.pd for s in self.shards}) == len(self.shards),
              "expected one W4-Gg shard per participating domain")
        n, k = self.source.n, self.source.k
        g = self.encoding.group_size
        check(not k % g and all(not s.k0 % g and not s.cols % g for s in self.shards),
              "W4-Gg shards must preserve whole groups")
        # A derived K partition need not coincide with the original GGUF blocks.
        # The transform is applied to the complete source before partitioning.
        rows = all(s.k0 == 0 and s.cols == k for s in self.shards)
        cursor = 0
        for s in self.shards:
            if self.encoding.layout == N32:
                check(not s.n0 % 32 and not s.rows % 32, "complete N32 panels required")
            if rows:
                check(s.n0 == cursor, "incomplete or unordered N partition")
                cursor += s.rows
            else:
                check(s.n0 == 0 and s.rows == n and s.k0 == cursor, "invalid K partition")
                cursor += s.cols
            check(max(self.plane_bytes(s)) < 2**64, "panel byte extent overflow")
        check(cursor == (n if rows else k), "incomplete W4-Gg weight coverage")

    @property
    def identity(self):
        """Logical preparation key. Actual uploaded bytes require separate evidence."""
        return digest(("k2rt.derived.W4-Gg.v1", self.source, self.encoding, self.shards))

    def plane_bytes(self, shard):
        check(type(shard) is Shard and shard in self.shards, "foreign W4-Gg shard")
        values = shard.rows * shard.cols
        return values // 2, values // self.encoding.group_size * self.encoding.scale_bytes

    def g128_workspace(self, begin, end, *, alignment=64):
        """M1 two-plane producer and P only. Excludes input, final reduction and guards."""
        check(self.encoding == g128_b(self.encoding.quantizer_sha256)
              and all(s.cols == self.source.k for s in self.shards),
              "G128 B needs full-row activation encoding")
        return tuple(Span(f"{self.identity}.{name}", s.pd, "hbm", size, begin, end, alignment)
                     for s in self.shards
                     for name, size in (("q", 2*s.cols + 4096), ("params", 64),
                                        ("partial", 4*s.rows*(s.cols//128))))

    def spans(self, begin, end, *, alignment=64, tier="hbm"):
        """Reserve derived planes. Account for retained originals separately."""
        check(vector((begin, end)) and begin < end, "invalid panel lifetime")
        return tuple(Span(f"{self.identity}.{plane}", s.pd, tier, size, begin, end, alignment)
                     for s in self.shards
                     for plane, size in zip(("codes", "scales"), self.plane_bytes(s), strict=True))

    def admit_capacity(self, budget, begin, end, *, workspace=(), alignment=64, tier="hbm"):
        """Return pool peaks including KV/state and caller-declared preparation scratch."""
        check(type(budget) is Budget and type(workspace) is tuple
              and all(type(s) is Span for s in workspace), "invalid panel budget")
        usage = budget.footprint(*self.spans(begin, end, alignment=alignment, tier=tier), *workspace)
        check(budget.fits(usage), "derived panel exceeds pool budget")
        return usage
