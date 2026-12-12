# KL1 tiled attention

The entries run on the CL engine at PC 0 over four clusters with sixteen
cores each. Physical views contain little-endian FP32 values with stride
128. Pointers are 64-bit. They precede three U32 scalars, or four for direct encoding.

| Entry | Pointers | Scalars | Input rows |
| --- | --- | --- | --- |
| `k2rt_attention12` | `Q, K, V, Y` | `S, H, flags` | Each row contains H consecutive 32-element heads |
| `k2rt_qkv12` | `QKV, Y` | `S, 1, flags` | Each row has 32 Q, 32 K, 32 V and 32 padding elements |
| `k2rt_group12` | `QKV, Y` | `S, B, flags` | B consecutive equal-length sequences in the QKV layout |
| `k2rt_group_rows12` | `QKV, Y` | `S, B, flags` | Equal-length QKV sequences, with workers assigned by query row |
| `k2rt_group_codes12` | `QKV, codes, status` | `S, B, flags, shift_biased` | Equal-length QKV sequences with fused A8 output |

`S` ranges from 1 to 32. Split input supports `H` from 1 to 4. All packed
entries use one head. A grouped launch has `1 <= B` and `B * S <= 32`.
It evaluates each sequence independently, including the causal positions.
Pass `flags = 0` to attend to the whole sequence or
`flags = 1` to attend to keys at or before the query. Views are disjoint,
64-byte aligned and each fits within one 4 GiB aperture in 36-bit GM.
The FP32 views have `S` physical rows, or `B * S` for grouped input.
FP32 output has active heads first and positive zero in unused slots.
`k2rt_group_rows12` rotates query rows across the four clusters and writes
each completed physical row in one DMA.

Active inputs must be finite and have magnitude at most 16. If a query,
visible key or corresponding value violates this condition, the worker
writes `0x7fc00000` to the affected query-head's 32 output words. A future
key or value has no effect on an earlier causal query. The interleaved
padding may contain arbitrary bits.

Each worker computes one query-head at a time. It loads up to four contiguous
row spans for K and V, takes scaled 32-term dot products, and updates the
running maximum, normalizer and 32-element weighted sum. When the maximum
rises, the existing normalizer and weighted sum are rescaled before the new
tile is added. The worker scales by `1/sqrt(32)`, evaluates the exponential
using an FP32 range reduction and polynomial, and normalizes with a
reciprocal refined by four Newton steps. The implementation stores only the
tile and the running state in LM. The O(S²) dot-product work uses no global
score matrix or extra global scratch.

`k2rt_group_codes12` quantizes the weighted sum in LM. It divides each
normalized FP32 value by `2^(shift_biased-32)` with `shift_biased` from 0
to 63, rounds ties away from zero, and clamps to signed A8. The code output
is exactly 1024 bytes. Each row occupies 32 contiguous bytes and unused rows
are zero. A worker owns two rows so it can write a complete, aligned 64-byte
code tile. The status output holds one 64-byte record per logical row. Its
first U32 is 1 for an invalid row and 0 otherwise. Other words and invalid
codes are zero. The status must be supervised before accepting the output.

## Offline build and proof

Use a local disconnected Linux build environment with a read-only checkout
at `/src`, the separately available pinned KL1 toolchain archive at
`/pkg/sdk.tgz`, and an empty writable `/out` for each image. The script
builds and compares `a/` and `b/`. [Shared KL1 build script](../../tools/kl1/build_kernel.sh)

```sh
# Select split, qkv, group, group_rows or group_codes, each on a fresh /out mount.
bash /src/tensor/kl1_attention12/build.sh "${ATTN_LAYOUT:-split}"

# In the checkout with those two output directories available.
python3 -B -m tensor.kl1_attention12.proof /path/to/split \
  --shape 7 2 1 --shape 32 4 0 --stress
python3 -B -m tensor.kl1_attention12.proof /path/to/qkv --layout qkv \
  --shape 7 1 1 --shape 32 1 0 --stress
python3 -B -m tensor.kl1_attention12.proof /path/to/group --layout group \
  --shape 8 2 0 --shape 8 4 1 --stress
python3 -B -m tensor.kl1_attention12.proof /path/to/group-rows --layout group_rows \
  --shape 8 4 0 --shape 8 4 1 --stress
python3 -B -m tensor.kl1_attention12.codes_proof /path/to/group-codes /path/to/group-rows \
  --shape 8 4 0 29 --shape 5 3 1 30 --stress
python3 -B -m unittest tensor.kl1_attention12.test_contract
```

The Python proof pins both build outputs, checks every linked word and the
CL SSE code-size boundary, and replays the executable entry for each launch
shape against a direct binary64 softmax oracle. It checks GM/LM bounds and
DMA fences, inactive heads, non-finite propagation, and invalid launches.
The result reports exact output hashes and error against the oracle. The
oracle's tolerance accounts for FP32 score rounding as a function of input
magnitude. The grouped poison fixture alters only one sequence, and its
replay compares hashes of the other sequences byte for byte. Device measurements
use the separately checked platform launch and readback path.

For fused output the proof compares code and status bytes with an independent
integer-rounding oracle applied to the separately linked FP32 result. It also
checks the integer shift operands, the complete 1024-byte code write coverage,
and the row status strides.
