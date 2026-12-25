# SPDX-License-Identifier: Apache-2.0
"""Original GGUF block layouts and byte-only views of contiguous weight rows."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType


@dataclass(frozen=True)
class BlockField:
    """A byte range within one block and its little-endian encoding."""

    name: str
    byte_offset: int
    byte_length: int
    encoding: str
    meaning: str


@dataclass(frozen=True)
class Codebook:
    """Identity and logical entry geometry of a GGML lookup table."""

    name: str
    entries: int
    values_per_entry: int


@dataclass(frozen=True)
class BlockLayout:
    """Physical representation of one quantization block in a GGUF row."""

    type_id: int
    block_values: int
    block_bytes: int
    scale_group_values: int
    fields: tuple[BlockField, ...]
    codebook: Codebook | None = None
    sign_codebook: Codebook | None = None


# Type IDs, field extents and decoder interpretation checked against GGML at
# 792fcf4e7501972b595d3aeeb85153f9926f6aef. Lookup data stays in the provider.
_SCALE = BlockField("scale", 0, 2, "fp16", "Block scale factor.")
_SIGNS = Codebook("ksigns_iq2xs", 128, 8)
_IQ2_SUBSCALES = "One nibble per 16 values, low nibble first. Nibble s multiplies the block scale by (s + 0.5) / 4."

FORMATS: Mapping[str, BlockLayout] = MappingProxyType({
    "Q4_0": BlockLayout(2, 32, 18, 32, (
        _SCALE,
        BlockField("quant_codes", 2, 16, "16 nibble pairs",
                   "Low nibbles cover the first 16 values and high nibbles the last 16. Subtract eight before scaling."),
    )),
    "Q4_K": BlockLayout(12, 256, 144, 32, (
        _SCALE,
        BlockField("minimum_scale", 2, 2, "fp16", "Block factor for the per-group minimum codes."),
        BlockField("group_scales_and_minima", 4, 12, "16 packed unsigned six-bit codes",
                   "Each group of 32 uses a scale code and a minimum code. For groups 0-3, the scale and minimum "
                   "codes occupy the lower six bits of the first and second four bytes, respectively. The upper "
                   "two bits of those bytes extend codes for groups 4-7, whose low bits are the scale and minimum "
                   "nibbles of the final four bytes. The scaled minimum is subtracted from the scaled quant code."),
        BlockField("quant_codes", 16, 128, "128 nibble pairs",
                   "Each set of 32 bytes stores one group in the low nibbles and the next in the high nibbles."),
    )),
    "IQ3_XXS": BlockLayout(18, 256, 98, 32, (
        _SCALE,
        BlockField("grid_indices", 2, 64, "64 unsigned eight-bit indices", "Each index selects four magnitudes."),
        BlockField("group_scales_and_signs", 66, 32, "8 packed u32 words",
                   "Each 32-value word packs four seven-bit sign-table indices followed by one scale nibble s. "
                   "The nibble multiplies the block scale by (s + 0.5) / 2."),
    ), Codebook("iq3xxs_grid", 256, 4), _SIGNS),
    "IQ3_S": BlockLayout(21, 256, 110, 32, (
        _SCALE,
        BlockField("grid_index_low", 2, 64, "64 unsigned eight-bit parts",
                   "Low eight bits of each nine-bit grid index. An index selects four magnitudes."),
        BlockField("grid_index_high", 66, 8, "64 packed high bits", "One high bit per grid index, low bit first."),
        BlockField("signs", 74, 32, "32 direct sign masks", "Bit j negates value j within each group of eight."),
        BlockField("group_scales", 106, 4, "8 scale nibbles",
                   "One nibble per 32 values, low nibble first. Nibble s multiplies the block scale by 1 + 2*s."),
    ), Codebook("iq3s_grid", 512, 4)),
    "IQ2_XXS": BlockLayout(16, 256, 66, 32, (
        _SCALE,
        BlockField("group_indices_scales_and_signs", 2, 64, "8 packed eight-byte records",
                   "Each 32-value record starts with four eight-bit grid indices for groups of eight. The trailing "
                   "u32 packs four seven-bit sign-table indices and a nibble s that multiplies the scale by (s + 0.5) / 4."),
    ), Codebook("iq2xxs_grid", 256, 8), _SIGNS),
    "IQ2_XS": BlockLayout(17, 256, 74, 16, (
        _SCALE,
        BlockField("grid_and_sign_indices", 2, 64, "32 packed u16 words",
                   "For each eight values, the low nine bits select magnitudes and the top seven select signs."),
        BlockField("group_scales", 66, 8, "16 scale nibbles", _IQ2_SUBSCALES),
    ), Codebook("iq2xs_grid", 512, 8), _SIGNS),
    "IQ2_S": BlockLayout(22, 256, 82, 16, (
        _SCALE,
        BlockField("grid_index_low", 2, 32, "32 unsigned eight-bit parts",
                   "Low eight bits of each ten-bit grid index. An index selects eight magnitudes."),
        BlockField("signs", 34, 32, "32 direct sign masks", "Bit j negates value j within each group of eight."),
        BlockField("grid_index_high", 66, 8, "32 packed two-bit parts",
                   "Each byte stores high bits for four successive grid indices, low pair first."),
        BlockField("group_scales", 74, 8, "16 scale nibbles", _IQ2_SUBSCALES),
    ), Codebook("iq2s_grid", 1024, 8)),
})


_MAX_DIMENSION = (1 << 63) - 1
_MAX_BYTE_END = (1 << 64) - 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Weight:
    """An N by K tensor of consecutive encoded rows at an absolute source offset.

    For a GGUF file, the caller adds the tensor-data base to the relative GGUF
    offset before creating this descriptor. All byte intervals are half-open
    and their exclusive endpoint must fit an unsigned 64-bit integer.
    """

    name: str
    format: str
    n: int
    k: int
    sha256: str
    offset: int = 0

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("weight requires a name")
        if type(self.format) is not str or self.format not in FORMATS:
            raise ValueError("unsupported GGUF weight format")
        if any(type(size) is not int or not 1 <= size <= _MAX_DIMENSION for size in (self.n, self.k)):
            raise ValueError("weight dimensions must be positive signed 64-bit integers")
        if self.k % self.layout.block_values:
            raise ValueError("weight K must contain complete GGUF blocks")
        if type(self.sha256) is not str or _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("weight requires a lowercase SHA-256 digest")
        if type(self.offset) is not int or self.offset < 0 or self.offset + self.nbytes > _MAX_BYTE_END:
            raise ValueError("weight byte range must fit an unsigned 64-bit extent")

    @property
    def layout(self) -> BlockLayout:
        return FORMATS[self.format]

    @property
    def row_bytes(self) -> int:
        return self.k // self.layout.block_values * self.layout.block_bytes

    @property
    def nbytes(self) -> int:
        return self.n * self.row_bytes

    def tile(self, n0: int, rows: int, k0: int, cols: int) -> Iterator[tuple[int, int]]:
        """Yield one absolute (byte offset, byte length) pair per selected row.

        The tile must be nonempty, fit the tensor and select whole blocks in K.
        Validation occurs before the returned row iterator is consumed.
        """
        if any(type(value) is not int for value in (n0, rows, k0, cols)):
            raise ValueError("tile coordinates and extents must be integers")
        if n0 < 0 or k0 < 0 or rows <= 0 or cols <= 0 or n0 + rows > self.n or k0 + cols > self.k:
            raise ValueError("tile must be nonempty and within the weight")
        layout = self.layout
        if k0 % layout.block_values or cols % layout.block_values:
            raise ValueError("tile K start and width must align to GGUF blocks")
        stride = self.row_bytes
        first = self.offset + n0 * stride + k0 // layout.block_values * layout.block_bytes
        length = cols // layout.block_values * layout.block_bytes
        return ((first + row * stride, length) for row in range(rows))
