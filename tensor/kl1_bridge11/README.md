# KL1 device activation bridge

The bridge converts row-major little-endian FP32 projection outputs to the
signed A8 or A4 input layout of the ordered SDNN pipeline. Each image launches
on the CL engine at PC 0 with four clusters and sixteen cores per cluster.
Pointers are 64-bit and precede the unsigned 32-bit scalar arguments.

| Entry | Arguments after the pointer list | Pointer order |
| --- | --- | --- |
| `k2rt_bridge11` | `M, K, stride, shift, flags` | `x, y, status` |
| `k2rt_bridge11_fast` | `M, K, stride, shift, flags` | `x, y, status` |
| `k2rt_bridge11_dynamic` | `M, K, stride, flags` | `x, y, rowmeta` |
| `k2rt_bridge11_dynamic_fast` | `M, K, stride, flags` | `x, y, rowmeta` |
| `k2rt_bridge11_dynamic_max` | `M, K, stride, flags` | `x, y, rowmeta` |
| `k2rt_rowscale11` | `M, N` | `x, rowmeta, y` |

## Fixed and dynamic codes

Use `1 <= M <= 32` and K between 32 and 1024 in multiples of 32. With
`G = K / 32`, require `M * G <= 64`. The source stride is measured in FP32
elements. It is a multiple of 128 and between K and 2²⁵. The readable X
extent is `4 * ((M - 1) * stride + K)` bytes.

Set bit 0 of `flags` for four-bit codes, bit 1 for compact storage and bit 2
for ReLU. All other bits must be zero. Values round to the nearest integer
with ties away from zero. A8 saturates to [−128, 127] and A4 to [−8, 7].
A4 stores the earlier K code in the low nibble. The fixed bridge uses
`x * 2^-shift` with shift from 0 through 30. In particular shift 4 reproduces
the signed Optdigits postprocessing `(abs(x) + 8) // 16` for its integer
FP32 accumulators before saturation.

Let `q` be M rounded up to a multiple of four and `dx` be 32 for A8 or 16
for A4. Set `pitch` to q for compact storage or 32 for ordinary padded
storage. The full Y allocation holds `((G - 1) * pitch + 32) * dx` bytes.
Clear Y to zero before its first use. The bridge writes the first q rows
of each group and clears the unused lanes among those q rows. The remaining
padding and compact tail retain their initial zero value.

The fixed bridge gives each K32 group a 64-byte status record, for `64 * G`
bytes total. Its first little-endian U32 is a row bitmap for non-finite
input. The affected group-row codes and the other status words are zero.
A caller supervising a chain rejects its result if any group bitmap is nonzero.

The parallel fixed entry has the same bytes and numerical contract. Each
worker encodes two A8 rows or four A4 rows at a time. The first worker for
each K32 group owns its status record and checks the remaining input rows
for non-finite values. This extra read trades traffic for shorter paths
on multi-row inputs. The baseline and parallel image use separate pins.

The dynamic bridge chooses the smallest representable FP32 power of two
for which the rounded row maximum fits the positive code range. This is
the maximum magnitude in signed mode and the positive peak with ReLU.
It records one 64-byte metadata record per logical row, for `64 * M` bytes.
The first word is the little-endian FP32 dequantization factor. The second
U32 is zero for finite input or one for a non-finite row. All remaining
words are zero. A zero peak yields factor one. Any non-finite value in the
source row yields zero codes and factor zero, including with ReLU.
Process the row status before accepting a result.

The original `dynamic` entry scans and encodes every K32 group of a four-row
slab on one worker. The `dynamic_fast` entry divides each slab among workers
over one K32 group for `G < 8`, two for `8 <= G < 16`, and up to four for
`G >= 16`. Workers are distributed across the four clusters. Each reads its
complete input rows to compute the same scale and detect non-finites, then
encodes only its groups. The worker serving group zero writes metadata.

For a nonzero peak `2^e * z` with `1 <= z < 2`, the fast entries start at
scale exponent `e - (bits - 2)`. They increase it by one when the normalized
significand reaches `2 - 2^(1 - bits)`, the first point where half-away
rounding would exceed the positive code range. This corresponds to fraction
bits `0x7f0000` for A8 and `0x700000` for A4. They normalize a subnormal peak
before this comparison and limit the scale exponent to at least −149.

The `dynamic_max` entry uses the same worker and DMA schedule as `dynamic_fast`.
It reduces signless FP32 words with the signed KL1 `max` instruction. With the
row scale selected, a code magnitude with binary significand `s` and right
shift `r` is `((s << 1) + (1 << r)) >> (r + 1)`. This includes `r = 0` and
rounds exact half values up before the sign is applied. The implementation
clamps the shift to [0, 25] before either shift executes. Shifts above 24
yield zero. The lower bound handles negative ReLU inputs that exceed the
positive row peak in magnitude. Their results are cleared by the sign mask.

## Apply the dynamic factors

The row scale entry multiplies a contiguous FP32 `[M,N]` matrix by those
per-row factors on the device. It takes M from 1 through 32 and N from 128
through 4096 in multiples of 128. X and Y each hold `4 * M * N` bytes and
rowmeta holds `64 * M` bytes. A nonzero row status or invalid factor yields
a zero output row. The status remains available to the caller.

Use disjoint allocations for all views. The kernels verify 64-byte base
alignment and check that each view stays within one 4 GiB aperture in the
36-bit GM address space.
Runtime admission must also establish allocation sizes and ownership.

## Reproduce the image and proof

Use a local Linux build image with Bash, Python 3.10+, and GNU shell
utilities. The checkout supplies the build and proof sources. Supply the KL1
XTDK and emulator bundle in a separately obtained archive that matches the
build script's digest. The disconnected build mounts the checkout and
toolchain read-only and writes to an empty output directory. Run from the
checkout root with `BRIDGE_BUILD_IMAGE` set to the local Linux image name and
`BRIDGE_SDK` set to the absolute archive path. [KL1 toolchain build script](../../tools/kl1/build_kernel.sh)

```sh
bridge_kind=dynamic_max
bridge_out=$(mktemp -d)
docker run --rm --pull never --network none --cap-drop ALL \
  --security-opt no-new-privileges \
  --mount "type=bind,src=$PWD,dst=/src,readonly" \
  --mount "type=bind,src=$BRIDGE_SDK,dst=/pkg/sdk.tgz,readonly" \
  --mount "type=bind,src=$bridge_out,dst=/out" \
  "$BRIDGE_BUILD_IMAGE" bash /src/tensor/kl1_bridge11/build.sh "$bridge_kind"
python3 -B -m tensor.kl1_bridge11.proof "$bridge_out" --kind "$bridge_kind" \
  --shape 2 1024 1024 2 --shape 5 96 128 2 --scale-boundaries
```

Choose `fixed`, `fast`, `dynamic`, `dynamic_fast`, `dynamic_max` or `rowscale`
and use a fresh output directory for each build. The script independently
links both `a/` and `b/` and compares the regenerated artifacts. The following
examples assume the corresponding output directories already exist.

```sh
python3 -B -m tensor.kl1_bridge11.proof /path/to/fixed --shape 8 64 128 4 2
python3 -B -m tensor.kl1_bridge11.proof /path/to/fast --kind fast --shape 8 64 128 4 2
python3 -B -m tensor.kl1_bridge11.proof /path/to/dynamic --kind dynamic --shape 8 64 128 2
python3 -B -m tensor.kl1_bridge11.proof /path/to/dynamic-fast --kind dynamic_fast --shape 2 1024 1024 2 --scale-boundaries
python3 -B -m tensor.kl1_bridge11.proof /path/to/dynamic-max --kind dynamic_max --shape 2 1024 1024 2 --scale-boundaries
python3 -B -m tensor.kl1_bridge11.proof /path/to/rowscale --kind rowscale --shape 8 128
python3 -B -m unittest tensor.kl1_bridge11.test_contract
```

The checker runs on a host with the checkout, the two sets of build outputs,
and Python 3.10+ with its standard library. It pins the bridge
source, shared header, raw image, linked ELF, IR, and assembly listing.
It normalizes the linked listing's path banner and verifies every linked
instruction word. The scalar replay checks GM and LM extents, DMA fences,
writer coverage, and output bytes against the independent host reference
for the requested physical shapes. It also checks the shift operands for
`dynamic_max`. The report includes invalid-launch controls and the exact
view sizes. [KL1 image admission](../kl1_isa8/admission.py) · [Ordered-pipeline proof](../kl1_flow9/proof.py)

For the dynamic entries, `--scale-boundaries` replays 32-row A8/A4 cases
with signed or ReLU input, neighboring FP32 words around scale transitions,
subnormals, and non-finites. Two additional ReLU cases combine subnormal
positive peaks with the largest finite negative FP32 value in the same row.

The dynamic variants reproduced these linked-image results. The step counts
are the longest worker path in the offline finite-input replay.

| Variant | Decoded words | LM frame bytes | M2, K1024, compact A8 | M5, K96, compact A8 |
| --- | ---: | ---: | ---: | ---: |
| `dynamic` | 1525 | 8448 | 172153 | 28218 |
| `dynamic_fast` | 3725 | 4928 | 59597 | 14938 |
| `dynamic_max` | 2762 | 4928 | 24286 | 7303 |

All three images matched packed output and row metadata for six physical
shapes, four scale-boundary replays, and two ReLU range replays. Each passed
eight invalid-launch controls. Input reads for M2, K1024 grow from 8 KiB to
64 KiB in the parallel schedules. Device qualification and elapsed-time
measurement remain separate platform steps.
