# Compatible nearest-even pack for KL1 SDNN

[Measurements and limits](../../docs/research/hpc-exact.md) · [FP32 kernel](exact.xpu) · [integer reference](contract.py) · [linked replay](proof.py).

Use the one-row [single](single.py) or four-row [quad](quad.py) adapter. Each returns a CL launch followed by an existing SDNN launch. Append the caller's terminal Wait. Both launches must use the same PD, with ordering guaranteed between them. Supply the six disjoint, 64-byte aligned views X, A, metadata, W, S, Y and their allocation extents. Each view must fit within one low-32-bit aperture of the 36-bit address space. A catalog directory contains the pinned pack.bin and the product.bin selected by that adapter. The image pair is checked on import into a plan. The caller owns storage lifetime, input validation, execution and final error handling.

| Adapter | Scalars passed to the adapter | Confirmed geometry and exponent split |
|---|---|---|
| single.lower_stream | N, G, 16, 0 | N=2048 at G=64/192, N=2432 at G=128. The log2 worker counts per slice are 5/3/3 for G=64/128/192. |
| quad.lower_multi | 4, N, G, pitch | N=512/2048/6144 at G=64, N=2048 at G=192, N=2432 at G=128. Exact pitches are enumerated in SHAPES. Log2 counts are 3/2/1 respectively for G=64/128/192. |

G=K/32. The calibrated tables intentionally cover fewer geometries than the encoding primitive. For example, a 6144-wide FFN output and a 6144-deep FFN input use different tables. The integer 16 in the single-row descriptor belongs to Stream16. Preserve the weight layout of the corresponding product, including per-K32 FP16 scales. See [T4](../kl1_hpc_four/README.md) and [Stream16](../../compiler/v04/stream16.py). Neither adapter repacks weights at submission time.

## Storage and error propagation

* X is contiguous row-major FP32, M×K elements. Y is FP32 with a span of (M−1)×pitch+N, pitch=N for M=1. Leave gaps untouched.
* A occupies ((G−1)×4M+32)×32 bytes. Its group step is 128M bytes. Each token writes 128 bytes in the group, with either two or three signed digits of 32 bytes each and zero padding. Only the last group extends to 32 physical rows. Allocate the full trailing zeros for SDNN fetches.
* Metadata is token-major with one little-endian 64-byte record per K1024 slice. Word 0 is the signed base-two exponent, word 1 the invalid flag, words 2–15 zero. All zeros in X produce exponent 0 and a valid row. An invalid slice produces zero digits, exponent 0 and flag 1. Supported products suppress that token. Reject the request on a flagged record or nonfinite output, even when returned values are zero. Inputs with nonfinite scales are outside the contract.
* A single 4×16 CL grid partitions K32 groups within one or more K1024 slices. Each active worker reads all 4096 source bytes of its slice, computes a private maximum, then writes every P-th group for P workers per slice. Only worker zero of that slice writes its record. Token zero owns the terminal padding. This avoids shared temporary storage at the expense of repeated local transfers.

## Why the code bytes match

For a nonzero slice with peak h, first choose p=floor(log2(h))−6. Increase it by one if h×2^(−p) ≥ 127.5. Accept p between −80 and 64 inclusive. Compare the magnitude bits directly to detect a nonfinite peak. For digit d, let u=2^(p−7d) and Qd=RNE(x/u). The digits are Q0, Q1−128Q0 and, for M=4, Q2−128Q1. Q0 is in [−127,127]. Each following residual is between −64 and 64, inclusive.

Let b=1.5×2^23×u. Even at d=2, abs(x/u) < 127.5×2^14 < 2^21. The real sum b+x remains in a single normal FP32 binade, with at least 2^21 ulps of margin to either boundary. Its ulp is u and b/u is an even integer divisible by 256. Under one FP32 addition rounded to nearest even, the low byte of the word is Qd modulo 256. Subtracting the preceding word shifted left by seven yields the exact signed residual byte. Taking the low byte after unsigned subtraction also handles negative x. This argument assumes IEEE FP32 addition and the calibrated ranges. It does not cover arbitrary reassociation or replacement by another rounding mode.

The [unit tests](test_exact.py) compare neighboring binary32 words at ties to independent integer rounding. The linked interpreter checks the emitted instructions and all DMA ranges for selected shapes and fixtures. The device runs test both signs, invalid values, exponent limits, real captures and pitched gaps. These are complementary checks. Exactness here refers to the specified quantization and folding, with separate error measurements against the unencoded FP64 dot product.

## Reproduction

Run tensor/kl1_hpc_exact/build.sh in the same reviewed build environment with source at /src, the vendor SDK at /pkg/sdk.tgz and a fresh writable /out. It builds twice and checks ELF, code, IR and normalized disassembly. No proprietary SDK files or captured model data are included. With the retained build directory as BUILD, run these CPU checks from the repository root.

~~~sh
python3 -B -m unittest tensor.kl1_hpc_exact.test_exact tensor.kl1_hpc_exact.test_quad
python3 -B -m tensor.kl1_hpc_exact.proof "$BUILD" --shape 1 64 5 --shape 4 192 1
python3 -B -m tools.hpc.replay docs/research/hpc-exact.json docs/research/hpc-match17.json
~~~

Timing entry points are [bench_exact](../../examples/hpc/bench_exact.py) and [bench_four](../../examples/hpc/bench_four.py) with --native-rounding. They require owner grants, private tensors, the exact image and library identities and an exclusive hardware window. The joint encoder benchmark checks the full adapter tuple and worker count, including pitch=N for M=1. Standalone pack-only research may vary the worker split within the linked, reviewed scope. The --single pack-only control uses one worker per K1024. It cannot select a product configuration.
