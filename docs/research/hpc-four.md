# Four-row W8 projection on KL1

This independent component is released for integration review. The measured control is W17 three-digit T2 called twice. The candidate issues one T4 pack and one T4 product on the same physical domain (PD). Both preserve the same three signed digits and FP32 folding order. Source is Apache-2.0. The kernels derive from the K2RT W17 design and internal staging sources. The vector coefficient experiment uses SDK interfaces, with no vendor headers, binaries, weights or third-party source distributed here. See the [kernel contract](../../tensor/kl1_hpc_four/README.md), [runner](../../examples/hpc/bench_four.py), [paired ledger](hpc-four.json) and [acceptance process](provider-intake.md).

Use the matching compiler and runtime from revision 56fb0ec. Initial tests used cf24efb plus the frozen W17 control, subsequently matched to its published source. In the isolated cold builds the pack and product ELF files and raw images are each identical across runs and across both staging locations. The absolute source path in LLVM IR differs between the original staging root and this checkout. Each build pair is checked independently.

| Stage | Raw image SHA-256 | Linked ELF SHA-256 |
|---|---|---|
| T4 CL pack | ec7542614f05e884f126f6dc0df881da89e9ff3635bdda6de804e8e0b8f11113 | b390614a1ff7a01dde6c70627e53b4db6008df6a91ad394ff3b3a8bd8fa6eae5 |
| T4 SDNN product | 72e1841ce9d1d421c817a3472a9d844ca435c3f90332c9e8d7bd52f592613eca | e096f258aaeff00e15ab9aae322e4e27d8db3ccd06c35966054e48befe5534ef |

## Confirmed resident measurements

The table reports medians in microseconds on PD0 and paired median speed ratios on each PD. Performance was measured sequentially, one PD at a time. I/O outside the interval includes output poisoning, readback, validation and guard inspection. Each timed interval starts immediately before host submission of the on-card work and ends after one terminal wait. No payload copy, allocation, module upload or profiling occurs in the interval. These are component latencies with prepared W8 and FP16 scale planes. They exclude host packing and the first upload. A faster result here need not produce a proportional prefill benefit.

| Case | M × K × N | Pitch, FP32 elements | T2 twice µs | T4 µs | PD0 | PD1 | Worst row relative L2 vs FP64 |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 Q | 4 × 2048 × 2048 | 2048 | 1356.84 | 856.00 | 1.585× | 1.603× | 1.85e-6 |
| MiniCPM5 FFN down | 4 × 6144 × 2048 | 2176 | 2215.79 | 1583.11 | 1.400× | 1.399× | 2.26e-6 |
| Dense generated | 4 × 4096 × 2432 | 2688 | 1998 | 1374 | 1.454× | 1.454× | 5.80e-7 |

The screen used the first four activation rows. The confirm window used offsets 16 and 20 respectively, with the same original layer weights. The generated case reused its input in a fresh timing window. It tests another geometry without claiming statistical independence of inputs. All 312 confirm outputs, including verification and explicit warm-up runs, matched the independent ordered result including pitched gaps. Device task deltas totaled 936, with zero unexplained launches. An independent direct calculation used the original Q8_0 block scales and codes in FP64. These numerical comparisons apply to projections. They do not establish an error bound for stacked transformer layers.

## Capacity and execution

For g = K/32 the weights occupy 34Ng bytes across the two planes. At N=2048 they use 4,456,448 or 13,369,344 bytes in the Q and down cases. In each plane, columns are tiled by 32. Code order is [N/32, g, 32 K values, 32 output lanes] and FP16 scale order is [N/32, g, 32 output lanes]. K32 dot products have an absolute integer bound of 32 × 127 × 128. Products with scales, K32 additions and positional recombination follow the reference order, with FP32 rounding. Keep the exact power and validation rules of the packer. Use finite FP16 scales and tested input ranges. Consumers must reject invalid metadata and nonfinite results. All base addresses and transfer sizes require 64-byte alignment. Use disjoint 36-bit views whose address ranges stay within a single low-32-bit aperture. The source uses row-major FP32 with stride K and the result spans (3 × pitch + N) FP32 elements.

The code plane has ((g−1) × 16 + 32) × 32 bytes. The last K32 block includes 16 zero rows. Token-major metadata uses four 64-byte records per K1024. The two separate T2 scratch sets in the comparison require 1,024 additional bytes. A serial caller reusing one T2 buffer changes that comparison.

| Confirmed case | T4 scratch B | L1D high-water B | L1W high-water B | L1E high-water B | Sampled active PD maximum B |
|---|---:|---:|---:|---:|---:|
| Q, K2048 | 33,792 | 65,536 | 49,152 | 199,680 | 5,373,952 |
| Down, K6144 | 100,352 | 196,608 | 49,152 | 199,680 | 14,417,920 |
| Generated, K4096 | 67,072 | 131,072 | 49,152 | 199,680 | 11,534,336 |

The v2 ledger corrects a v1 unit error. The controller had already converted page counts to bytes. The initial exporter applied a second factor of 131,072. The corrected exporter reads the named hbm_bytes field once, preserving elapsed sample time and both PD byte readings. Confirmation uses the displayed maximum on each active PD and zero on the inactive one. Both arms, the owner, guards and the entire test arena share that measurement. Sparse sampling cannot certify an instantaneous peak. The L1 high-water offsets describe this program's address use only. Traffic inferred from layouts and instruction traces cannot be used as physical HBM counters.

## Negative experiment and replay

A coefficient probe distinguished vector broadcast from rowwise addressing at 4 and 16 physical rows. A compact variant lowered its L1E address high-water mark to 77,824 bytes and produced identical complete outputs. Its six-pair product-only screen on PD0 took 574 vs 406 µs for Q, 1622 vs 1109 µs for down and 1294 vs 888 µs on the generated case. The smaller scale representation also lost in whole-chain time. The altered mix of EW commands and coefficient programming needs separate measurement before assigning cause. Keep this variant as a diagnostic.

Run the following from the repository root.

~~~sh
python3 -B -m unittest tensor.kl1_hpc_four.test_contract tools.hpc.test_replay
python3 -B -m tools.hpc.replay docs/research/hpc-four.json
~~~

The ledger contains 456 trials. Each compact trial records pair, arm, start offset, elapsed time, native launch time and native wait time. All times are nanoseconds. Pair 0 verifies output, −1 warms the opposite order and positive IDs are measured. The screen uses six alternating pairs. Independent confirmation uses 24 and reverses the first order. Ratios are A/B per pair. The interval is a 4,000-resample percentile bootstrap stratified by order, seed 20261213. It describes repeatability within these windows, with no extrapolation to other cards. The replay checks image allowlists, geometry, numerical fields, time ordering, physical issue totals, trial and readback counts, transfer exclusions and recomputed HBM sample maxima. A separate source pin covers the canonical complete case inventory and all field values. Full protected logs, original input hashes and binary readbacks are retained separately under the window IDs in the ledger. This public replay cannot independently recover private tensors or attest hardware identity.
