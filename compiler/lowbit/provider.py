# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for decoded weight tiles and low-bit providers."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from ..portfolio import pin
from .activation import ActivationRange
from .binding import Entry
from .capacity import SCALE_SUBNORMAL_POLICIES, PanelLayout, Shard, resident
from .formats import FORMATS, Weight
from .scales import ScaleBounds


_DENSE = ("f16", "bf16", "f32")
_STAGES = ("decode", "scale", "dot")
DESCRIPTOR_ONLY_FORMATS = frozenset({"IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S"})


def _named(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _validate_panel(panel, gguf_format, precision):
    if panel is None:
        return
    if type(panel) is not PanelLayout or panel.format != gguf_format:
        raise ValueError("panel layout must match the GGUF weight format")
    required = panel.required_scale_subnormals
    if required is not None and required != precision.scale_subnormals:
        raise ValueError("panel layout requires matching scale subnormal handling")


@dataclass(frozen=True)
class Precision:
    """External dense types and the independent internal arithmetic contract.

    Activation describes the representation consumed by the dot stage.
    Product, accumulator, scale, rounding and reduction identify the exact
    rules agreed upon by the caller and provider. Reduction defaults to none
    for projections that produce their complete sum on one PD.
    Scale subnormal handling is explicit. It either preserves subnormal
    scales or replaces them with zero of the same sign.
    """

    source: str
    activation: str
    product: str
    accumulator: str
    output: str
    scale: str
    rounding: str
    reduction: str = "none"
    partial: str = "none"
    scale_subnormals: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if not all(map(_named, (self.source, self.activation, self.product, self.accumulator,
                                self.output, self.scale, self.rounding, self.reduction))):
            raise ValueError("precision requires nonempty type and arithmetic identities")
        if self.partial not in ("none", "i32", *_DENSE):
            raise ValueError("unknown partial sum representation")
        if self.source not in _DENSE or self.output not in _DENSE:
            raise ValueError("precision requires dense f16, bf16 or f32 source and output")
        if type(self.scale_subnormals) is not str or self.scale_subnormals not in SCALE_SUBNORMAL_POLICIES:
            raise ValueError("unknown scale subnormal handling")


@dataclass(frozen=True)
class Layer:
    """A projection with one whole weight shard per participating PD.

    The weight has N output rows and K input columns. The projection consumes
    M activation rows. Two or more shards must split one weight axis.
    A panel declares a derived resident layout. Set keep_raw to retain the
    original GGUF blocks alongside that layout. Layouts with scale limits
    require bounds verified against the original weight.
    """

    weight: Weight
    m: int
    precision: Precision
    shards: tuple[Shard, ...]
    input_range: ActivationRange | None = field(default=None, kw_only=True)
    panel: PanelLayout | None = field(default=None, kw_only=True)
    keep_raw: bool = field(default=False, kw_only=True)
    scale_bounds: ScaleBounds | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.weight, Weight) or not isinstance(self.precision, Precision):
            raise ValueError("layer requires a weight and a precision contract")
        if type(self.m) is not int or self.m <= 0 or type(self.shards) is not tuple:
            raise ValueError("layer requires a positive M and a shard tuple")
        if self.input_range is not None and (
                self.precision.source != "f32" or type(self.input_range) is not ActivationRange):
            raise ValueError("a binary32 input range requires an FP32 source")
        _validate_panel(self.panel, self.weight.format, self.precision)
        if type(self.keep_raw) is not bool or (self.keep_raw and self.panel is None):
            raise ValueError("keep_raw requires a panel layout")
        bounds = self.scale_bounds
        if bounds is not None and (type(bounds) is not ScaleBounds or bounds.weight != self.weight):
            raise ValueError("scale bounds must identify this exact weight")
        limits = self.panel.scale_limits if self.panel is not None else None
        if limits is not None and (bounds is None or not bounds.covers(self.weight, limits)):
            raise ValueError("panel scale limits require source bounds within the limits")
        # Reuse the compressed-residency geometry check with a unit lifetime.
        resident(self.weight, self.shards, begin=0, end=1)
        if len({shard.pd for shard in self.shards}) != len(self.shards):
            raise ValueError("layer requires at most one weight shard per PD")
        if len(self.shards) > 1 and not (
            all(shard.rows == self.weight.n for shard in self.shards)
            or all(shard.cols == self.weight.k for shard in self.shards)
        ):
            raise ValueError("layer shards must partition one axis")

    @property
    def split(self) -> str:
        if len(self.shards) == 1:
            return "none"
        return "k" if self.shards[0].rows == self.weight.n else "n"


@dataclass(frozen=True)
class Tile:
    """A weight tile. Spans are absolute input bytes, one per weight row."""

    rows: int
    cols: int
    n0: int
    k0: int
    spans: tuple[tuple[int, int], ...]
    pd: int
    space: str = "gguf"


@dataclass(frozen=True)
class Provider:
    """A provider description identified by format, arithmetic and image.

    Loader and dot are descriptive identities. Tile rows refer to weight rows
    and tile blocks refer to original GGUF blocks on K. Each group in fusion
    consists of consecutive stages that the provider places together.
    The image digest identifies the original machine code. A native entry
    also requires an independent digest of the exact bytes supplied for upload.
    """

    name: str
    format: str
    precision: Precision
    loader: str
    dot: str
    tile_rows: int
    tile_blocks: int
    fusion: tuple[tuple[str, ...], ...]
    requires: frozenset[str]
    image_sha256: str | None = None
    entry: Entry | None = field(default=None, kw_only=True)
    upload_sha256: str | None = field(default=None, kw_only=True)
    activation_domain: ActivationRange | None = field(default=None, kw_only=True)
    panel: PanelLayout | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not all(map(_named, (self.name, self.format, self.loader, self.dot))):
            raise ValueError("provider requires a name, format, loader and dot identity")
        if self.format not in FORMATS or not isinstance(self.precision, Precision):
            raise ValueError("provider requires a supported weight format and precision")
        if any(type(size) is not int or size <= 0 for size in (self.tile_rows, self.tile_blocks)):
            raise ValueError("tile rows and block count must be positive integers")
        if (type(self.fusion) is not tuple
                or not all(type(group) is tuple and group and all(map(_named, group)) for group in self.fusion)
                or tuple(stage for group in self.fusion for stage in group) != _STAGES):
            raise ValueError("fusion must group decode, scale and dot in order")
        if type(self.requires) is not frozenset or not all(map(_named, self.requires)):
            raise ValueError("provider requires named capabilities")
        descriptor_only = self.format in DESCRIPTOR_ONLY_FORMATS
        if not pin(self.image_sha256) and (self.image_sha256 is not None or not descriptor_only):
            raise ValueError("provider requires an image SHA-256")

        if self.entry is not None and type(self.entry) is not Entry:
            raise ValueError("invalid image entry")
        if self.entry is None and self.upload_sha256 is not None:
            raise ValueError("upload SHA-256 requires an image entry")
        if self.entry is not None and not pin(self.upload_sha256):
            raise ValueError("image entry requires an explicit upload SHA-256")
        if descriptor_only and self.entry is not None:
            raise ValueError("descriptor-only format cannot declare a native entry")
        if self.activation_domain is not None and (
                self.precision.source != "f32" or type(self.activation_domain) is not ActivationRange):
            raise ValueError("a binary32 activation domain requires an FP32 source")
        _validate_panel(self.panel, self.format, self.precision)

    def covers_input(self, layer: Layer) -> bool:
        """Unknown FP32 bounds allow geometry inspection only, never offline selection."""
        if self.precision.source != layer.precision.source:
            return False
        if self.precision.source != "f32":
            return True
        return (self.activation_domain is not None and layer.input_range is not None
                and self.activation_domain.covers(layer.input_range))

    def tiles(self, layer: Layer, shard: Shard, *, space: str = "gguf") -> Iterator[Tile]:
        """Yield raw block addresses in the original file or a raw resident shard."""
        if not isinstance(layer, Layer) or self.format != layer.weight.format or self.precision != layer.precision:
            raise ValueError("provider format and precision must match the layer")
        if layer.input_range is not None and not self.covers_input(layer):
            raise ValueError("activation outside declared domain")
        if not isinstance(shard, Shard) or shard not in layer.shards:
            raise ValueError("tile shard must belong to the layer")

        if space not in ("gguf", "resident"):
            raise ValueError("unknown tile address space")
        if space == "resident" and (self.panel is not None or layer.panel is not None):
            raise ValueError("raw resident tile addresses are unavailable for a derived panel")
        weight = layer.weight
        block_values = weight.layout.block_values
        tile_cols = self.tile_blocks * block_values
        n_end = shard.n0 + shard.rows
        k_end = shard.k0 + shard.cols

        def descriptions() -> Iterator[Tile]:
            for n0 in range(shard.n0, n_end, self.tile_rows):
                rows = min(self.tile_rows, n_end - n0)
                for k0 in range(shard.k0, k_end, tile_cols):
                    cols = min(tile_cols, k_end - k0)
                    if space == "gguf":
                        spans = tuple(weight.tile(n0, rows, k0, cols))
                    else:
                        # Byte offsets relative to this shard's allocation.
                        # K slicing retains the original blocks, not the file stride.
                        stride = shard.cols // block_values * weight.layout.block_bytes
                        first = ((n0 - shard.n0) * stride
                                 + (k0 - shard.k0) // block_values * weight.layout.block_bytes)
                        size = cols // block_values * weight.layout.block_bytes
                        spans = tuple((first + row * stride, size) for row in range(rows))
                    yield Tile(rows, cols, n0, k0, spans, shard.pd, space)

        return descriptions()
