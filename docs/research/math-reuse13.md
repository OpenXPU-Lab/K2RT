# Direct math reuse on KL1

K2RT now has a host adapter that calls the original MIT-licensed
`kunlun::pack_native_q4` from `kunlunK200_lib` at `6c710210`. Its output
feeds K2RT's existing ordered GEMV/GEMM plans using the existing provider,
device image and resource owner. The adapter preserves finite FP16 weight
scales and supports A8W4 and A4W4 with unit shared activation scales. It
extends the upstream N32 tail to the provider's N128 alignment. Six offline
cases produced identical code bytes, scale bytes and launch plans to
K2RT's original packer. They cover N tails, multiple shards, signed zeros
and subnormal FP16 scales. Three invalid inputs were rejected. The adapter
and upstream packer built twice to the same host library without an
XRE, XDNN or community runtime dependency. [Upstream packer](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/src/q4-layout.cpp) · [MIT license](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/LICENSE) · [K2RT adapter](../../tools/reuse13/q4_repack.py)

To build the host adapter, supply the pinned upstream source and retain its
MIT notice with the compiled library. Vendor SDKs and binaries have separate
terms. The command links the CPU packer and discards the unused upstream
device-upload entry. [Upstream third-party inventory](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/THIRD_PARTY.md)

```sh
c++ -std=c++17 -O2 -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections \
  -I"$community/include" -shared -Wl,--gc-sections,-z,defs \
  "$community/src/q4-layout.cpp" tools/reuse13/q4_bridge.cpp -o libq4-reuse13.so
python3 -B -m tools.reuse13.q4_repack ./libq4-reuse13.so --sha256 "$library_sha"
```

`CommunityQ4.weights` returns the `Weights` object accepted by
`runtime.packed.PackedSession`. Mode `18` selects A8W4 and mode `19`
selects A4W4.

## Direct packer comparison on PD0

Each fixture used the same admitted compact image, placement, provider,
activation and weight bytes. Four independent owner sessions ran in
K2RT, community, community, K2RT order. Each session packed once and
executed three resident launches with one wait each. All 12 FP32 readbacks
matched the CPU oracle byte for byte. The controller counted 36 tasks on
PD0 and zero on PD1. [Sanitized device receipt](math-reuse13.json)

| M × K × N and mode | K2RT / community host pack median | K2RT / community warm graph median |
| --- | ---: | ---: |
| 1 × 256 × 512 A8W4 | 24.590 / 0.598 ms | 61.925 / 62.553 µs |
| 4 × 128 × 256 A8W4 | 6.330 / 0.159 ms | 61.705 / 30.762 µs |
| 8 × 256 × 257 A4W4 | 12.758 / 0.327 ms | 62.068 / 62.976 µs |

Host pack time includes adapter validation and conversion of the returned
panels. K2RT used its scalar Python packer at these sizes. Each median has
two packing observations per arm. The graph timing covers launch and wait
with buffers resident, excludes the first launch of each session and has
four warm observations per arm. The executed device work is identical.
Replay regenerates the input and CPU FP32 oracle and checks all recorded
output digests, queue counts and sample order.

```sh
python3 -B -m tools.reuse13.q4_replay --recorded docs/research/math-reuse13.json
```

For a fresh device comparison, first generate the bundles and admit the
three printed compact launch shapes. The isolated window controller
supplies the provider, live grants, runtime environment and physical
queue counts. [Provider and image setup](../../examples/packed/README.md)

```sh
python3 -B -m tools.reuse13.q4_device --prepare "$bundles" --pd 0
python3 -IB tools/check_packed_image.py "$compact_build" --scale-dtype f16 \
  --activation-layout compact --shape 1 512 8 18 1 \
  --shape 4 256 4 18 1 --shape 8 384 8 19 1
python3 -B -m tools.reuse13.q4_device --plan "$bundles/gemv/plan.json" \
  --pd 0 --grants "$grants" --native "$provider" --native-sha256 "$provider_sha" \
  --image "$compact_build/a/block.bin" --library "$library" \
  --library-sha256 "$library_sha" --out "$run"
```

Use a fresh output directory for each bundle. Each case issues 12 tasks
on the selected domain. The GEMM cases are `gemm` and `gemm-tail`.

The existing K2RT A8W4 `1×2048×4096` resident projection measured
125.024 µs across two domains. The changed-input request measured
265.053 µs from signed activation codes through FP32 readback. These
pre-existing timings describe the unchanged device path and its published
measurement boundaries. Host packing and resident execution are separate
intervals in the direct reuse comparison. [K2RT packed measurements](packed.md)

## Device math candidates

| Path | Verified boundary |
| --- | --- |
| Common-Q4 GEMV | Upstream common Q4 adds two-component A8 arithmetic, versioned weights and activation snapshot ownership. Its stream path supports specific M1 geometries. K2RT's direct adapter covers CPU weight packing into its own ordered provider. Upstream GEMV scheduling and throughput remain separate. |
| Community FlashAttention | At `bd99c9d`, the unchanged KQ reuse1024, ordered CL softmax, PV wide and range sources rebuilt twice with identical ELF, entry and KERNEL bytes and passed K2RT's linked instruction admission. Their raw-image sizes are 3,236, 4,372, 2,096 and 1,652 bytes respectively. Full replay needs the caller's F16 layout, checked dimension and stride configuration, Q/K/V maxima, shared score and state allocations, and ordered SDNN/CL completion. |
| K2RT paged attention | The resident CL path has its own FP32 contract, device page IDs and variable query prefixes. In the PD0 comparison through 16,384 tokens, its paged and contiguous layouts were bitwise equal. It uses a different kernel and KV representation from community FlashAttention. |
| Historical SD1.5 | W51's full-head kernel has a byte-identical offline rebuild. The archived B1 same-session median moved from 244.040 to 235.512 ms per U-Net evaluation. The current replicas profile calls XDNN and uses separate 512-row HBM QK, softmax, and PV. The W53-specific kernels have a separate admission boundary. |

[Common-Q4 stream contract](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/docs/q4-mac-dma.md) · [Pinned FlashAttention source](https://github.com/UnagiDojyou/kunlunK200_lib/tree/bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc/kernels) · [K2RT paged attention](../../examples/paged13/README.md) · [Current SD1.5 path](sd15-full13.md)

In the historical SD1.5 FlashAttention trial, the community ordered path
took 126.64 ms for the 4,096-query self-attention fixture, compared
with 61.22 ms for the selected tiled SDK baseline. Different F16 staging
and launch counts were part of that comparison. The four rebuilt images
therefore provide a direct reuse candidate for a qualified attention
fixture. The historical trial provides no evidence of a speedup for that
workload. [Community FlashAttention contract](https://github.com/UnagiDojyou/kunlunK200_lib/blob/bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc/docs/flash-attention.md)
