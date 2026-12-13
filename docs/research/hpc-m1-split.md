# Stream16 single-row activation encoding

The split SIMD encoder cut resident encoding time by **2.20–2.32×** on two MiniCPM5-2B decode activations. The control was the one-launch exact encoder. Peak and SIMD pack used two ordered launches with the same FP32 input, code output and status output addresses. Both arms retired at one terminal wait. This compares the encoder stages at the component boundary. [Trial ledger](hpc-m1-split.json)

| Decode input | K | Domain | Exact median, µs | Split median, µs | AB / BA speedup | Stratified 95% interval |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Q | 2048 | PD0 | 109.281 | 49.367 | 2.214 / 2.213 | 2.196–2.226 |
| Q | 2048 | PD1 | 109.208 | 49.618 | 2.200 / 2.202 | 2.180–2.218 |
| FFN down | 6144 | PD0 | 114.476 | 49.572 | 2.313 / 2.306 | 2.289–2.313 |
| FFN down | 6144 | PD1 | 114.137 | 49.451 | 2.305 / 2.324 | 2.296–2.329 |

The table uses 24 paired trials per input and domain, with 12 in each order. Each pair divides the exact time by the split time and then contributes to its order's median. The 95% intervals resample those ratios within each order, then take a pooled median. They describe variation within the measured window. A separate four-pair screen ran on PD0. The two windows account for 220 trials including qualification, 330 physical launches, and 550 complete readbacks. The original readbacks were each verified against their independent expected code, status or peak digest. The public ledger preserves outcome hashes, relative host times and timed owner counters. Absolute timestamps and raw activations are omitted. [Recomputation](../../tools/hpc/m1split.py)

Timing starts at the first host submission call and ends on return from the one terminal wait. Allocation, image binding, uploads, poisoning, readback and comparisons occur outside that interval. Every trial checks the entire code buffer, including padding, and all bytes of the status buffer. Each split trial also checks every partial peak record. Device queue deltas were reconciled with runtime launch counters. Zero sampled HBM bytes indicate that the allocation was missed by the sampling cadence. The ledger records each logical owner arena separately. [Trial ledger](hpc-m1-split.json)

## Calling contract

Use `lower_pack(pd, source, scratch, codes, metadata, (1, groups), capacities, variant="simd")` on the existing CL queue. The returned launches are `k2rt_hpc_simd_peak` and `k2rt_hpc_simd_pack` in that order. Keep the following consumer after both launches on the same ordered stream. The caller retains the graph's existing terminal synchronization and checks every 64-byte metadata record's status word at byte 4 before consuming a result. [Lowering and executable catalog](../../tensor/kl1_hpc_simd/lowering.py)

| K | Groups | Peak shift | Pack shift | FP32 input, B | Extra scratch, B | Codes, B | Metadata, B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 64 | 3 | 5 | 8,192 | 1,024 | 9,088 | 128 |
| 6144 | 192 | 3 | 3 | 24,576 | 3,072 | 25,472 | 384 |

The four views are disjoint and 64-byte aligned in the same owner. Each range fits within a 4 GiB DMA aperture. Peak writes one 64-byte record for each of eight sections per K1024 slice. Each record contains an unsigned absolute FP32 peak word at offset 0, with zero padding. Pack reduces the section peaks, preserves the per-slice power-of-two exponent and emits two signed INT8 digits using nearest-even rounding. For bad input, the existing state field marks the slice and its codes are zero. The consumer reads the same activation layout and metadata as the exact arm. W8 bytes, K32 weight scales and the product reduction order belong to the existing product contract. [Encoding layout and proof](../../tensor/kl1_hpc_simd/README.md)

| Executable | Raw SHA-256 |
| --- | --- |
| `k2rt_hpc_exact_pack` | `f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97` |
| `k2rt_hpc_simd_peak` | `8d40d0f1a57fed28a53000444b5fb515bd72f90ee29eaad9ef000434c3209722` |
| `k2rt_hpc_simd_pack` | `df0bab15ac9d7902e36f3ae03affc559c9ff8e90e8f914cbe82ad51d09853b3b` |

The linked simulator validates both cold builds, checks input- and shape-specific instruction and DMA paths, and matches every output byte to the independent FP32 reference. The component evidence covers the K2048 and K6144 decode inputs identified in the ledger. Whole-model scheduling and token latency require separate paired evidence with the actual program. [Build and linked admission instructions](../../tensor/kl1_hpc_simd/README.md)

From the repository root, replay the pinned public inventory without a device.

```sh
python -B -m tools.hpc.m1split docs/research/hpc-m1-split.json
```
