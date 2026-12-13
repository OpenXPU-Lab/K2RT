# Partitioned exact activation encoding on KL1

This component compares the existing single-launch exact pack with two ordered peak-to-pack graphs. Two choices control parallel work independently. `peak_shift` partitions each FP32 K1024 slice into consecutive ranges and records one exact absolute maximum per range. `pack_shift` assigns consecutive K32 groups to each encoding worker. The second launch reduces the range maxima and reads only its assigned FP32 inputs. The scalar and SIMD encoders use the same input views, transfer schedule, magnitude limits, layouts and scratch. The SIMD variant uses the reviewed SDK `_x256_svadd_ls` operation to apply each FP32 rounding offset to eight elements in LM. It then uses scalar bit operations for signed extraction and byte placement.

The peak uses unsigned comparisons on sign-cleared FP32 words. The archived KL1 SDK vector entry points used by existing K2RT cover FP32 add/subtract/multiply, integer XOR/XNOR and popcount. The candidate combines the exact scalar peak with task partitioning, and uses vectors for FP32 addition. The older K2RT vec7 implementation also uses an FP32 bias and scalar byte packing. The public community comparison has a SIMD8 online-softmax mode with its own contract. [Community reference and source policy](https://github.com/UnagiDojyou/kunlunK200_lib/blob/main/README.md) · [Oriented KL1 hardware evidence](../../docs/research/hardware.md)

## ABI

Both stages use four CL clusters, sixteen core IDs and PC 0. Global views use 64-byte alignment, one 4 GiB aperture each, disjoint extents and one owner. `groups` is K divided by 32, and must be a multiple of 32 between 32 and 192. `m` is 1 or 4. Both partition exponents must be 0–5 and independently satisfy `m * (groups / 32) * 2**shift <= 64`. Each stage maps to an explicit stream, one after the other with a terminal wait.

| Entry | Pointers in order | U32 values in order |
| --- | --- | --- |
| `k2rt_hpc_simd_peak` | X, peak scratch | m, groups, peak_shift |
| `k2rt_hpc_simd_scalar` and `k2rt_hpc_simd_pack` | X, peak scratch, codes, metadata | m, groups, peak_shift, pack_shift |

Peak scratch has `m * (groups / 32) * 2**peak_shift` records of 64 bytes. Each record stores an absolute FP32 bit pattern first, followed by zeros. Its logical indexing is row, K1024 slice and peak partition. Codes and metadata match the [exact pack contract](../kl1_hpc_exact/contract.py). There are two digits for M1 and three for M4. The encoder uses an identical per-slice power, status, nearest-even rounding and arbitrary-sign behavior. M1 writes a consecutive set of K32 groups in one bulk DMA. M4 emits each token's disjoint 128-byte group separately. The one final-group worker writes the inherited padding.

For a valid exponent `p` and digit index `d`, the offset has ulp `2**(p - 7*d)`. The rounded sum stays in that offset's binade because `abs(x) / ulp < 127.5 * 2**14 < 2**21` and the offset is centered in its binade. Its low byte carries the nearest-even rounded integer modulo 256. Subtracting the previous digit word shifted by seven yields the residual byte. At the smallest supported step, binary32 subnormal inputs are below half an ulp of the offset. The independent reference scales by explicit powers of two and uses integer nearest-even rounding before packing. NaNs and infinities are detected by the exact peak bits before any SIMD execution.

## Rebuild and prove

Use the standard disconnected KL1 build container with `/src`, `/pkg/sdk.tgz` and a fresh `/out`. The proof compares the independently linked images and walks the fully decoded programs. It checks the exact addresses and lengths of every DMA, all lane accesses alongside the defined LM stack interval and the raw verified `svadd_s` encoding. It compares every output byte with the independently calculated FP32 peak, packed integer bytes and metadata. It exercises bad geometry, malformed address, alignment and engine configuration before any permitted DMA.

```sh
bash /src/tensor/kl1_hpc_simd/build.sh
python3 -B -m tensor.kl1_hpc_simd.proof "$build" --case ties --case invalid \
  --shape 1 64 3 5 --shape 4 64 2 3 --out "$diagnostic_proof"
python3 -B -m tensor.kl1_hpc_simd.proof "$build" --raw "$resident_f32" \
  --label capture --shape 1 64 3 5 --out "$workload_proof"
```

The device harness runs in a controller-owned window. A is the qualified exact pack (`f83abea1…`), B is partitioned scalar and C is partitioned SIMD. It alternates ABC with CBA, with a fresh sentinel before every independently timed arm. Each warm round has five total physical CL tasks and three terminal waits. The harness checks each retained code, scale, status, scratch and guard. Pack times exclude transfer from the host and output readback.

```sh
python3 -B -m tensor.kl1_hpc_simd.run --native "$provider" \
  --native-sha256 "$provider_sha256" --grants "$grants" --build "$build" \
  --baseline "$exact_image" --proof "$workload_proof" --proof-sha256 "$proof_sha256" \
  --input "$resident_f32" --out "$new_directory" --case capture --pd 0 \
  --shape 1 64 3 5 --baseline-shift 5 --warm-pairs 4
```

## Reuse with the original M1 and M4 encodings

`lowering.py` supplies both `scalar` and `simd` variants for M1/M4 with 64, 128 and 192 groups, the existing K2048, K4096 and K6144 cases. `scratch_bytes((m, groups))` sizes the caller-owned aligned storage. `lower_pack` accepts the owner, existing source and output views, the new scratch view, `(m, groups)`, allocation capacities, and the `variant` keyword. It returns the ordered peak and encode launches. The caller combines them with its existing consumer and completion contract. `catalog` pins both cold artifacts' executable identity. `test_lowering.py` covers all twelve variant and shape combinations on both owners, nested operand ordering and disjoint storage requirements.
