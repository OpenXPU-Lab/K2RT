# Single-row decode projections on KL1

These measurements cover two resident layer-zero projections from MiniCPM5-2B Q8_0. Q uses `[M,N,K,pitch]=[1,2048,2048,2048]`. FFN down uses `[1,2048,6144,2048]`. All arms in each case share the same archived FP32 decode activation and the same original Q8_0 weight values. Each arm has an independently calculated arithmetic reference and row error against the common FP64 projection. The experiments measure components under an exclusive test owner. Model token rate, other layers and full-model generation accuracy remain outside this calibration.

## Direct grouped W8 screen

Grouped W8 uses split peak and SIMD activation encoding followed by the grouped Stream16 arithmetic. W/S is a reversible permutation of the original Q8_0 values. The test owner has one W8 W/S allocation. The other arms use D512 scale slices. W12 reconstructs the output from its W8 and signed W4 planes after split activation packing. Native A16/W16 uses four peak subdivisions and four encoding workers per slice, native INT16 mode0 MAC and an ordered FP32 sum across slices. Grouped W8 and the original SIMD W8 produce identical complete output and activation hashes on both inputs.

| Projection | Grouped W8 µs | W12 µs | Native A16/W16 µs | Grouped W8 ÷ W12 AB / BA | Grouped W8 ÷ native AB / BA | W12 ÷ native AB / BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q | 163.65 | 188.44 | 169.49 | 0.869 / 0.866 | 0.966 / 0.961 | 1.052 / 0.975 |
| FFN down | 339.04 | 391.33 | 378.02 | 0.869 / 0.865 | 0.893 / 0.900 | 1.042 / 1.031 |

The grouped screen uses PD0 and four paired observations in each order and comparison. The grouped-versus-native stratified intervals are [0.956, 0.969] for Q and [0.891, 0.902] for down. The direct W12-versus-native Q comparison changes direction with order. This screen favors grouped W8 on these two decode inputs. It contains 272 physical tasks and 374 independently checked files. [Grouped screen ledger](hpc-precision-grouped.json)

## Comparisons against the original Stream16 product

The wider comparisons share the original Stream16 W8 product with SIMD encoding, K256 activation quantization with the original W8 weights, and D512 split W12. The first also includes D512 split W16. The second includes native A16/W16. Each projection ran on PD0 and PD1 in separate cases with 12 pairs per order and comparison. The following table gives PD0 medians and the range of the relevant paired order medians across both domains.

| Case | SIMD W8 µs | K256 W8 µs | W12 µs | W16 route µs | SIMD W8 ÷ W12 | SIMD W8 ÷ W16 route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q, split W16 | 194.28 | 236.13 | 163.24 | 178.95 | 1.190–1.192 | 1.082–1.088 |
| Down, split W16 | 506.02 | 497.11 | 391.55 | 440.74 | 1.293–1.297 | 1.147–1.150 |
| Q, native A16/W16 | 194.33 | 235.78 | 163.10 | 143.80 | 1.190–1.193 | 1.350–1.366 |
| Down, native A16/W16 | 480.77 | 471.78 | 366.11 | 353.86 | 1.314–1.317 | 1.357–1.373 |

Sampled speedups apply to the named control and window. Use the grouped screen for the direct grouped control. The split confirmation contains 2,244 physical tasks and 3,220 complete readbacks. The native confirmation contains 2,440 tasks and 3,416 complete readbacks. [Split confirmation ledger](hpc-precision-long.json) · [Native confirmation ledger](hpc-precision-native16.json)

## Accuracy and memory

| Route | Q relative L2 | Down relative L2 | Q weight + scale bytes | Down weight + scale bytes |
| --- | ---: | ---: | ---: | ---: |
| Original or grouped SIMD W8 | 2.151e−4 | 3.642e−4 | 4,456,448 | 13,369,344 |
| K256 W8 | 5.816e−5 | 9.354e−5 | 4,456,448 | 13,369,344 |
| D512 split W12 | 2.727e−4 | 3.354e−4 | 6,324,224 | 18,972,672 |
| D512 split W16 | 7.517e−5 | 1.258e−4 | 8,421,376 | 25,264,128 |
| D512 native A16/W16 | 1.596e−4 | 2.785e−4 | 8,421,376 | 25,264,128 |

All accuracy values refer to the single active output row and the common FP64 dot products on the archived FP32 input and original Q8_0 values. Native A16/W16 uses signed codes in ±16,383 and signed 64-bit host reference dots. Each D512 result converts to FP32, applies the FP32 column scale and row power of two, and enters the low-to-high K sum. The smaller native row errors relative to original W8 are observations on these two inputs.

The split owner uses 19,302,208 / 57,882,176 logical arena bytes for Q/down. The native and grouped owners use 19,369,280 / 58,082,880. These include all three work-item weight representations, actual activation and peak views, metadata and guards. Peak sampled active-domain HBM bytes were 20,316,160 / 58,851,328 for split confirmation, 20,709,376 / 59,506,688 for native confirmation, and 20,447,232 / 59,244,544 for the grouped screen. The controller converted pages to bytes before publication. HBM samples include owner overhead and can miss short peaks. Logical MAC counts and operand bytes appear separately from the sampled allocations. No HBM transaction counter was used.

## Evidence and replay

Timing starts immediately before submission of the resident pack and product chain and ends after its one terminal wait. The retained counters cover actual launches, launch and wait intervals, and physical per-domain queues. Setup, output poisoning, transfers, profile collection and output checking fall outside the timed interval. Every trial has its own protected full readback. The private audit reopens the immutable receipt, pins the manifest and images, reconciles raw queue records and sampled HBM bytes, and independently checks every retained file against the corresponding fixture. It also reconstructs the original Q8_0 hash and recomputes the diagnostic FP64 row errors.

The anonymous ledgers retain relative host timing, exact image and fixture identities, physical counts, paired design, readback identities and memory samples. The public replay checks the complete published content digest and recomputes pair medians and the order-stratified 10,000-resample percentile interval. The reported interval is conditional on each shape, domain, recorded window and pair order. Private logs and data remain necessary for independent board attestation and byte-level recomputation.

```sh
python3 -B -m tools.hpc.precision docs/research/hpc-precision-long.json docs/research/hpc-precision-native16.json docs/research/hpc-precision-grouped.json
python3 -B -m unittest tools.hpc.test_precision_ledger
```
