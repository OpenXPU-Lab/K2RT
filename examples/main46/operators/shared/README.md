# Shared expert on one KL1 domain

MOE49 passed a **DEVICE** precision pilot. This directory adds two CL kernels and a C++17
device-to-device operator. The SDNN kernel is the unmodified [Dense09 ordered stream](../../../main45/operators/dense/w8stream/stream.xpu).
Its [upstream license](../../../main45/operators/dense/w8stream/LICENSE.upstream) remains in that directory.
No runtime, model, SDK, image or service is distributed here.

## Offline checks and build

Run these from this directory with a clean K2RT checkout. Each output directory must be new.

```sh
bash test.sh "$K2RT_ROOT"
bash build.sh "$K2RT_ROOT" "$NATIVE17_DIR/libk2rt-v04-native17.so" "$OUT/host"
bash build_images.sh "$K2RT_ROOT" "$SDK_TGZ" "$OUT/device"
```

The mock uses only public headers, Git, Python 3, gcc and g++ with UBSan.
The host library requires a matching Native17 library and an x86-64 Haswell
or later host. The KL1 script uses the pinned cross toolchain, builds twice,
compares raw images and ELF files and checks zero-padding and loader digests
against [images.json](images.json). SHA-256 of this manifest with LF endings
is `83003705193afa9d031ff6cb2aae8019c6fe0a5b845394b976c52a730d83d6e4`.
Binding the unmodified Dense09 **encoder** in place of this new encoder is invalid.

## Runtime contract

Call [k2rt46_shared_v1](shared.h) on the thread that opened an idle Native17
session. The trusted owner validates the current generation, actual physical
apertures, image identities, layouts and input domains before lending the
session and holding an exclusive lease through the final wait. Bind handles
in order encode (CL 4×16), ordered (SDNN 4×8), epi (CL 4×16). All use PC 0.
Pass 14 device views in the following order, with byte offsets aligned to
256, no overlap and no low-32-bit aperture wrap. The owner can suballocate
one larger buffer. The ABI returns zero on command success. Only publish
finite Y after the owner checks the numerical contract. On failure discard
all outputs and retire the session if requested. A failed wait is never retried.

| Slot | Bytes | Representation |
|---|---:|---|
| WGU | 2097152 | I8 Gate then Up, N32 × K32 panels |
| DGU | 131072 | original F16 scales |
| WDOWN | 1048576 | I8 Down, N32 × K32 panels |
| DDOWN | 65536 | original F16 scales |
| GATE | 8192 | F32 shared gate vector |
| X | 8192 | F32 input row |
| QGU | 65536 | expanded I8 codes |
| ASGU | 4096 | expanded F16 scales |
| GU | 4096 | F32 Gate then Up |
| H | 2048 | F32 SwiGLU |
| QDOWN | 16384 | expanded I8 codes |
| ASDOWN | 1024 | expanded F16 scales |
| DOWN | 8192 | F32 ungated projection |
| Y | 8192 | F32 gated output |

Use the existing [weight pack](../../../main45/operators/dense/w8k32/pack.h).
W axes are N/32, K/32, K lane, N lane. D axes are N/32, K/32, N lane.
Q replicates each signed K32 group in 32 rows. AS replicates its F16 scale
32 times. Persistent weights consume 3,350,528 bytes. Private intermediates
consume 101,376 bytes in addition to X and Y. Device allocations, alignment
rounding and code pools are the owner's responsibility.

The six launches share one ordered queue. Encode X, project K2048 N1024,
apply SiLU(Gate) × Up, encode that H, project K512 N2048 and multiply by
sigmoid(dot(X,GATE)). One final wait completes the operator. No intermediate
upload, host transfer, implicit CPU path, file I/O or allocation occurs inside.
Execution is synchronous at the operator boundary. This specialization handles
one row and has no assumption about a layer number, token ID or routing ID.
It does not run the routed experts, router, residual or other model nodes.

## Numerical scope and evidence

For each block of 32 finite FP32 inputs, round peak/127 and 127/peak independently
to FP32. Round the scaled activation to nearest even and convert the scale to
F16. A block peak below 2^-95 emits zero codes with zero scale. That exceptional
case preserves the projected zero contribution but does not guarantee code
identity. Nonfinite input or an overflowing scale is outside the admitted
domain. The encoder emits an infinite scale marker for invalid blocks.
Callers must ensure valid X, scales and a bounded H before using this fast path.
The operator reports runtime health, not a proof of numerical validity.

Both matrix products use ordered K32 FP32 accumulation. SiLU and sigmoid use
the CL polynomial and four reciprocal refinements in [epi.xpu](epi.xpu).
The shared gate uses increasing K and separate FP32 multiply and add. All
64 workers repeat this gate dot, with 1 MiB logical X and gate reads across
the workers. Do not treat this as measured HBM traffic.

The offline reference for Qwen4 GSQ-RCO L1, t02 steps 1–3 has SHA-256
`6d3e4c960ba95cc58be85cd705a55e47201bcfd02413d77c69350295412fbb1b`
for its manifest. Relative L2 against the original GGML gated node is
1.187e-6, 1.644e-6 and 4.181e-7. These are host comparisons.
The CL replay covers all six Q/AS endpoints and all six H/Y endpoints.
The host mock checks command ordering and failure accounting only.

## Device precision pilot

[Device extract](device49.json) covers three actual L1 inputs on PD0. Each of
the eight intermediate or output buffers matched the same-order oracle
byte for byte at all three steps. All 84 guarded reads passed. The owner
reported zero transfers inside the six-launch call. The 3,725,312 bytes
uploaded and 20,852,736 bytes downloaded for setup and diagnostics are separate
from the operator times, as are code transfers of 14,656 bytes each way.
Sampled HBM was 5,111,808 bytes after allocation and 5,505,024 after binding.

| Step | Submit + wait (µs) | Host call (µs) | Relative L2 vs GGML |
|---|---:|---:|---:|
| 1 | 299.153 | 314.965 | 1.187e-6 |
| 2 | 298.822 | 310.504 | 1.644e-6 |
| 3 | 298.196 | 310.495 | 4.181e-7 |

Host call time includes the foreign-function call and Native17 checks.
The logical weight rate for step 2 was 11.212 GB/s using submission through
wait, or 10.791 GB/s using host call time. These are diagnostic samples,
not a paired performance result or a whole-model estimate. No other layer
or domain was run in this pilot.
