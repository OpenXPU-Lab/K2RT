# Ordered packed matrix projection

The ordered KL1 pipeline takes signed activation and weight codes and one
weight factor per output column and K32 group. It returns FP32 rows. Each K32
dot product is evaluated in integer arithmetic, scaled in FP32 and accumulated
in ascending K order. The compiler binds this contract to modes 16 (A8W8),
18 (A8W4) and 19 (A4W4).

## Prepare and lower a projection

- `prepare_activations(raw, m, k, mode, activation_scales=1.0)` accepts
  little-endian FP32 `[M][K]`. It divides by the supplied scale, rounds to the
  nearest integer with ties to even and saturates to the signed code range.
- `pack_activation_codes(codes, m, k, mode, activation_scales=1.0)` accepts
  row-major two's-complement bytes, including for A4. It snapshots existing
  codes and emits the wire layout once per M tile. Compatible weight matrices
  and every N shard share the resulting activation tile.
- `prepare_activation_blocks(raw, m, k, mode)` accepts GGML Q8_0 or Q4_0 A
  blocks. The scale for a given K32 block must match across the M rows.
- `prepare_weights(raw, n, k, mode, max_n=4096, activation_scales=1.0, scale_dtype="f16")` accepts
  GGML Q8_0 or Q4_0 W blocks in `[N][K/32]` order. It preserves the signed
  codes. The source weight factors are preserved at activation scale 1.
  Explicit activation scales are folded into the corresponding W factors
  during preparation. With FP16 storage every product must be exactly
  representable. With FP32 storage the product rounds once to FP32, then each
  dot product times its stored factor rounds to FP32 before accumulation.
  The standard-library packer works without NumPy. Large inputs use the
  equivalent NumPy packer when available. Set `use_numpy=False` to select the
  scalar packer explicitly.
- `projection_tiles(activations, weights)` supplies the physical geometry and
  logical origins. `plan_projection` binds local aligned buffer views to
  typed compiler operations. Call `commands.lower` with `KERNELS` and the
  actual capacities and capabilities.
- `assemble_output(activations, weights, payloads)` copies the FP32 logical
  columns into a row-major result. `reference_fp32` evaluates the source
  codes and GGML blocks independently of the native panel layout.

A scale can be a scalar or a K32 sequence shared by every activation row.
The operator returns the final scaled values from the device. The host copies
output bytes when assembling a sharded result. Device admission, uploads and
stream lifetime belong to the caller.

## Wire layout and geometry

| Pointer | Layout | Length |
| --- | --- | --- |
| `x` | `[G][32 rows][K-code bytes]`, zero-filled unused rows | `G * 32 * (32 or 16)` |
| `w` | `[N/32][G][K-code bytes][32 columns]` | `N * G * (32 or 16)` |
| `scale` | little-endian `[N/32][G][32 columns]` | `N * G * 2` with FP16 or `N * G * 4` with FP32 |
| `y` | little-endian FP32 `[M][N]` | `M * N * 4` |

The compact activation image uses FP16 scales and the same launch arguments.
Let `q` be M rounded up to a multiple of four and `dx` be the activation
bytes in one K32 row. X contains `[G][q][dx]` followed by
`(32 - q) * dx` zero bytes. Pad the unused rows in each group to `q` with
zeros. The resulting length `((G - 1) * q + 32) * dx` is 64-byte aligned.
The two shuffles for group `i` source the two halves of the 32-row window at
`i * q * dx` and write to the original L1D banks at `i * 32 * dx`. The
matrix engine consumes the first M rows. For M1/G64 the A8 upload decreases
from 65,536 to 9,088 bytes per staged tile.

For four-bit panels the earlier K code occupies the low nibble and the later K
code occupies the high nibble. Each nibble is two's-complement. GGML Q4_0's
biased, split-half encoding is converted during packing.

The physical launch requires four clusters and eight roles per cluster. The
entry is `k2rt_block8(x,w,scale,y,M,N,G,mode,1)`, with four 64-bit buffer
arguments and five 32-bit scalars. Each pointer must be 64-byte aligned. The
extent of each physical view must fit its device allocation and DMA aperture.
The required capabilities are `kl1.cl4.core8`, `kl1.le` and `kl1.global.dma`.
Use `KERNELS_F16` with the qualified FP16-scale image. FP32 scale buffers
require a separately admitted FP32-scale image and `kl1.flow.scale.f32`.

The launch accepts `1 <= M <= 32`, `M * G <= 64`, and `128 <= N <= 4096`
in multiples of 128. Mode 16 accepts at most 32 K32 groups. Modes 18 and 19
accept up to 64. The planner can split M into consecutive row tiles and can
split N into disjoint column shards. A short final column shard is padded
with zero weights and factors. All shards retain the full K extent and
original reduction order.

`contract.require_image` checks the SHA-256 of the previously qualified
FP16-scale image. Keep the platform's machine-code review and device
admission checks when preparing a launch.

## Reproduce the static image proof

Build the selected variant with `build.sh`, `build_f32.sh` or
`build_compact.sh` in a disconnected cross-compilation environment. The scripts use a read-only
source tree at `/src`, a separately available toolchain package at
`/pkg/sdk.tgz` and an empty writable `/out` for each variant.

From the public checkout, pass the build output directory containing the
`a/` and `b/` builds to the host-only checker.

```sh
python3 -B tools/check_packed_image.py /path/to/fp32-build --scale-dtype f32 \
  --shape 1 128 1 18 1 --shape 1 2048 64 18 1
python3 -B tools/check_packed_image.py /path/to/compact-build --scale-dtype f16 \
  --activation-layout compact --shape 1 2048 64 18 1
python3 -B -m unittest tensor.kl1_flow9.test_proof
```

The checker pins the public source and both copies of `block.bin`,
`block.elf`, `block.ll` and `block.asm`. It normalizes only the objdump
banner's file path. It extracts and verifies every linked instruction word,
checks the matrix opcodes and replays the full command schedule for every
cluster and role at each requested physical shape. The optional `--bases`
arguments supply four aligned GM addresses for a specific replay. The default
addresses are synthetic. The JSON records the exact pointer extents checked.

The proof covers the pinned ordered images and the supplied shapes and
addresses. Keep build provenance, live allocation admission and numerical
device qualification in the platform workflow.

## Produce guarded host inputs

```sh
python3 -B -m compiler.v04.packed_math --mode 18 --m 1 --n 257 --k 128 \
  --activation-format codes --activations a.bin --weights w.q4 \
  --max-n 128 --reference --output packed
```

Choose a new output directory. The manifest records the physical ABI arguments,
logical origins, file lengths and SHA-256 values. Each launch uses the X, W,
scale and optional reference paths recorded in its manifest entry. The guarded
host takes the ordinal, reviewed image path, those four input paths, the
five scalar arguments and the launch count. Each `ref.bin` includes the
physical row stride, including column padding. Every N shard of the same M
tile references the same X file.
