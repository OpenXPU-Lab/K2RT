# Segmented SIMD8 Q5_K fold for Native17

[Owner adapter](binding46b.py) · [Launch descriptions](fold46b.py) · [Image pins](images.csv) · [Measurements and per-pair times](evidence.json)

## Scope and binding

Use the original [W5](../w5) F32 encoder and unsigned W8 MAC. Only the final CL fold changes. The graph retains the P allocation, 16-byte original header per K256, auxiliary values, buffer names, alignment, state parity, status checks and order. The loader for the new symbol uses 6,208 bytes. The original scalar loader uses 6,336 bytes. There is no extra tensor allocation. Replacing a binding requires preparing a new graph before submission. Keep the scalar route available.

```python
import binding46b, gdn_middle
p = binding46b.select(entry, gdn_middle)
ops = p.commands(p.views(arenas, parity), caps, pd)
```

The single owner resolves unique projection symbols once, before graph preparation. For a Q5_K end call `binding46b.bind(native, pd, op.kernel, loader_bytes, elf_bytes)` once per unbound role from SPECS. Reuse the owner registry for the existing encoder and MAC when already bound, verifying hashes and ABI. Other projections and the middle keep their original registrations. The adapter does not open a session, upload weights, dispatch, or publish state. It verifies the loader, ELF, symbol, engine, grid, argument kinds, PC, padding and Native17 binding result. The owner still enforces compiler admission, PD identity, mapping, generation, aperture, physical disjointness, guard checks and exclusive leases. Retire on any error. Check every status row after the sole tail wait before publishing state or Y.

The opt-in function selects exactly 14 front and 16 back matrices in 21 of the 30 GDN layers. It leaves all other ends unchanged, including Q4_K Out through the existing W8 bridge. An individual layer is placed wholly on one PD. In the original 30-layer inventory, 120 mock prepare checks cover both placements and both state directions. The total remains 331 launches and 30 tail waits. The 30-matrix numerical check uses three real samples per matrix on the host. The isolated projection timings here cover layer 10. The owner separately reported an integrated 30-layer pass in m43gdnd.

## CL contract and precision

Entry k2rt46b_w8_q5_simd_m1 takes four device pointers P, header, aux, Y, followed by U32 K and N. PC is zero. The CL grid is 4 × 16. Each of 64 workers handles N32 tiles, loading four K256 blocks of P per DMA. The SIMD lanes cover eight independent columns. Strictly preserve FP32 rounding and disable contraction.

| K × N | P bytes | Original header bytes | Aux bytes | Y bytes |
| --- | ---: | ---: | ---: | ---: |
| 2048 × 12288 | 3145728 | 1572864 | 320 | 49152 |
| 4096 × 2048 | 1048576 | 524288 | 576 | 8192 |

P holds FP32 integer dot products in [N/32, K/32, 32]. Aux holds one FP32 gain per K256 followed by signed int32 K32 sums. Consume only verified finite factors and activations in the original W5 range. Each 6-bit scale is split into a multiple of four and a remainder in 0..3. The high sum and every prefix are multiples of four with absolute value ≤60,948,480. The low and minimum sums are bounded by 3,047,424 and 2,064,384. Thus each subtotal is exactly representable. One FP32 addition rounds the combined integer moment to nearest even. Compute d times gain and dmin times gain separately, multiply by the respective moments, subtract, then add the blocks in order. Conversion of each small integer uses its exact FP32 significand at 2^23 and an exact subtraction. The emitted image contains no unknown instruction or contracted multiply-add.

## Device evidence

One K200 PD0 window used the recorded layer-10 F32 input and the actual recurrent middle outputs of three earlier steps. It verified six isolated folds first, then the complete F32 → Q8_K → W8 → SIMD8 → F32 projections. All 404 guarded reads passed. PD0 issued 114 launches with 42 waits. PD1 issued zero. Allocation and binding took PD0 to 42,205,184 bytes including the test harness. The owner closed successfully.

Each side used AB and BA warmups followed by ABBA and BAAB at each step, 12 timed pairs per shape. A is four-thread GGML on the same host. B includes F32 upload, the resident three-launch graph, one wait and Y download. Static packing, owner setup, weight upload and diagnostic reads are excluded. Each implementation matched its own frozen reference exactly. The CPU and the device use different reduction orders.

| Projection | CPU median ms | K200 median ms | Graph and wait median ms | Maximum relative L2 vs CPU |
| --- | ---: | ---: | ---: | ---: |
| QKVZ | 1.189034 | 3.672591 | 3.597921 | 1.190e-7 |
| Out | 0.491283 | 1.477338 | 1.428690 | 1.520e-6 |

The CPU won all 24 timed pairs. Keep this projection selectable for resident graphs. No full GDN step or generation speed is inferred here.

## Reproduction

Run from the K2RT checkout root on Linux x86-64 with Python 3, GCC and UBSan. The first command checks BF16 rounding, both full SIMD shapes, both BF16 manifests, the original geometry and Native17 preparation on both domains and both state directions. It needs no model, device or SDK.

```sh
op=examples/main46/operators
bash "$op/simd46b/verify_host.sh"
```

For a native rebuild use the KL1 SDK accepted by tools/kl1/build_kernel.sh. Run three separate offline containers with the repository at /src, the SDK archive at /pkg/sdk.tgz and one operator directory at /candidate. Mount a fresh writable directory at /out for each build. Use gdn46, w5 and simd46b in turn. Run `bash /candidate/build_kernels.sh` in each container. Each script compares two cold builds before checking the manifest. Keep separate output trees under the corresponding names in BUILD. The provider still supplies the other three images identified in [gdn46](../gdn46/).

```sh
bash "$op/simd46b/verify_host.sh" "$BUILD/w5/admitted" "$BUILD/simd46b/admitted"
```

This repeats the host checks, then verifies W5 and SIMD loader and ELF identities, bad-image rejection and idempotent registration through runtime.native17. The test replaces the final DSO call with a recorder. To also build the C chain, use the existing [MAIN46 host suite](../../test.sh). Keep the original device admission and state publication gates.
