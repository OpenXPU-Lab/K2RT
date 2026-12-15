# IQ3_S same-expert prefill on KL1

This source increment targets `examples/main45/operators/moe`. It adds an opt-in
Native17 entry point for 1–8 rows of routed Top8, plus an independent SDNN
reduction experiment. It does not change the graph's default dispatch.

## Offline Linux test

From this directory run `bash test.sh K2RT_ROOT` with the path to a K2RT
checkout containing MAIN45 (tested against commit `269f799`). Use a Linux
x86-64 host with Bash, Git, Python 3, GNU coreutils and GCC/G++ with UBSan.
The test stages the existing MAIN41 provider patch into temporary storage.
It needs no device, model, SDK, network access or installed K2RT libraries.

* `test_native.cpp` supplies a mock Native17 session with synthetic data. It
  checks four five-row calls in ABBA order, every launch argument, shared
  expert views, the M1 tail, transfer accounting, output commit and 13 failure
  cases. The mock supplies intermediate values and does not time inference.
* `test_kernels.cpp` executes the actual CL gather, scatter, FoldM4 and Finish45
  sources at both full shapes using the repository's rows12 host DMA checks
  and three scalar SIMD shims. It models the SDNN outputs on the CPU and
  checks the K256 tree against a direct signed-odd dot. It also checks
  rejected shapes, aliasing, zero padding and the arithmetic boundary at
  −128. These tests do not execute SDNN instructions or validate device timing.
* `sources.sha256` pins the six measured kernel sources, native implementation,
  ABI header and W13 license. Run both test suites at -O0 and -O3 with
  floating-point contraction disabled. Keep assertions enabled.

## Integration

Use the [C ABI](moe45.h) and [implementation](moe45.cpp) with the existing
`examples/main45/native/dispatch.h` and staged Native17 provider headers.
Compile as C++17 with `-fno-fast-math -ffp-contract=off`. Bind the actual
provider in the owner process. Do not link the test doubles into the runtime.
The opening thread borrows the live session, binds the ten programs in header
order and keeps slot 1 empty. The owner verifies domain, generation, content,
address bounds, kernel identities and the layer-to-expert mapping before use.
Keep at least 1 MiB of stack available. Use round-to-nearest-even.

Supply FP32 X and normalized coefficients, eight distinct expert IDs in
0–255 per row and immutable resident GU/Down views per ID. MAIN43 WSD stores
128 B of signed W4, 16 B of FP16 odd S and 2 B of FP16 D per 256 weights.
Each expert needs 1,196,032 B for Gate followed by Up and 598,016 B for Down.
Raw 110 B IQ3_S blocks cannot be passed as WSD. No per-call weight upload is
required. Repeated IDs must use identical views. Keep workspace exclusive
through the last wait. View offsets are 256 B aligned.

Arm A schedules each slot as M1. Arm B takes successive groups of four
occurrences of an ID in row-major order and scatters to original slots.
Remainders use M1. Allocate one scratch set per full group, up to 16 sets.
The four views of each projection are X4, AR4, P4 and Y4 in that order.

| Projection | K × N | Scratch bytes per group |
|---|---|---|
| Gate/Up | 2048 × 1024 | 65536, 1280, 1048576, 16384 |
| Down | 512 × 2048 | 16384, 512, 524288, 32768 |

The call returns synchronously after four phases. GU encoding is shared
within a row. GU projection and SwiGLU precede Down encoding and the final
projection with ordered FP32 combination. The entry checks Q8_K codes and
intermediate H on the host. Only success commits host Y. Discard device
results on error and retire the owner when `owner_must_retire` is set.
There is no per-layer file protocol or Python execution in this path.

## Device source map

For an SDK build, stage these tensor subdirectories in a **fresh** build
tree alongside the repository's `tensor/kl1_rows12/common.h`. Use the
existing `tools/kl1/build_kernel.sh` with the following entry symbols.
Keep the M4 correction separate from MAIN45's M1 Fold43E source of the same
filename. Use CL geometry 4 × 16 and SDNN geometry 4 × 1 for these six sources.

| Under tensor/ | Engine | ENTRY |
|---|---|---|
| kl1_moe45_io/gather.xpu | CL | k2rt_moe45_gather |
| kl1_iq_mac43/product.xpu | SDNN | k2rt_hpc_iq_mac43 |
| kl1_iq3s_fold43/correction.xpu | CL | k2rt_iq3s_fold43_m4 |
| kl1_moe45_io/scatter.xpu | CL | k2rt_moe45_scatter |
| kl1_iq_reduce45/product.xpu | SDNN | k2rt_hpc_iq_reduce45 |
| kl1_iq_finish45/finish.xpu | CL | k2rt_hpc_iq_finish45 |

The last two sources are a separate diagnostic pair. Reduce45 uses a
4096-byte panel filled with 0x11 and writes FP32 integers U in
[N/32,K/256,M,32] order for M=1 or 4. Its input X is [K/32,32,32] with
unused rows zeroed. For signed W4 t and Q8_K q, P=sum(tq), R=sum(q).
Each K256 subtotal sums eight S(2P+R) terms exactly, then Finish45 applies
D/1024 and activation scales in increasing block order. Production q lies
in [−127,127]. The −128 stress case can produce P=32768, so never narrow P
to int16 or binary16. The M4 native path keeps MAC43 and FoldM4.

## Measurement scope

One K200 domain, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, layer 7 IQ3_S experts.
Each comparison used a correctness pair then three ABBA rounds. For five
real prefill rows, two M4 groups and 32 M1 slots reduced the median full
routed ABI time from 8.864489 to 8.425792 ms, with 180 vs 164 launches and
four waits each. This includes activation encoding, transfers and waits.
It excludes cold loading, router, shared expert and external validation.
It is a single routing sample, not a model throughput estimate.

For one pre-encoded M4 expert, gather through scatter took 320.7365 vs
339.4895 µs for GU and 145.8700 vs 190.4805 µs for Down, comparing MAC43
to Reduce45, four launches and one wait each. The reduced partial buffer
used one eighth the bytes but both projections took longer. These historical
device observations are separate from the offline tests.

## Licensing

K2RT contributions follow the repository's Apache-2.0 license. The W4 DS
organization follows the W13 implementation from UnagiDojyou/kunlunK200_lib.
Retain the original MIT notice in [W13-LICENSE](W13-LICENSE) with both
SDNN sources.
