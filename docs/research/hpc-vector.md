# KL1 vector arithmetic, packing and paged reductions

These are measurements on one K200. PD0 and PD1 ran separately. The comparison unit is a resident operator through a single terminal wait including host submission. A repeated input has its own reset and full readback outside the timer. Allocation, host transfers, image binding and profiling are excluded. All ratios below use within-round times. No token rate, DRAM traffic counter, hardware utilization or concurrent throughput follows from these numbers.

## Where the time went

| Operator and input | Direct control | Candidate | Evidence |
| --- | --- | --- | --- |
| D32 synthetic long pages | paged13 | 4 or 16 page ranges plus a merge | 3.83–15.06× in the PD0 confirmations, dependent on shape |
| D32 short Optdigits replay | paged13 | four ranges | 0.694× in the screen. Keep the serial route here |
| D128 one active query head | eight ranges | 64 ranges with compact scratch | 3.83–3.89× on the two PD0 captures |
| D128 four active heads | four ranges | 16 ranges per head | 3.21–3.28× on the two PD0 captures |
| D128 one head, 64 ranges | eight-row value tile with scalar QK and merge | strict vector QK and vector merge | 1.74–1.80× across captures and domains |
| D128 four heads, 16 ranges | same control | same strict change | 1.16–1.17× |
| M1 K2048 RMSNorm to two-digit codes | ordered RMS followed by partitioned SIMD pack | eight partial square sums and a certified peak, 64 encode workers | 1.43–1.68× over five real inputs on both domains, changed reduction order |

Each line is an independent comparison. Never multiply these ratios to claim an application speedup. Paired warm observations alternate direction. The multi-arm schedule alternates the whole order, so position and interactions with the preceding arm remain possible sources of variation. A bootstrap stratified by order estimates sampling spread within a process. It does not model different boards or long-run clock variation. A new deployment needs a new measurement.

## D128 at the arithmetic boundary

The real workload consists of four archived MiniCPM GQA input captures, with one query, one KV head, four physical query/output head slots, 2048 logical KV slots and 135 physical pages. The visible lengths are 1824, 1863, 1823 and 1864. The first two samples activate one query head. The others activate four. All input, reference and output identities are recorded. For this geometry both selected schedules hold 64 FP32 records of 576 bytes each, 36,864 bytes of device scratch. Two launches share it. The page order is checked even when the physical order differs.

The serial per-head control is useful for finding work imbalance. The direct compact comparisons use the earlier split implementation as the control. The next change holds that split count fixed, transfers eight rows, computes four at a time and uses separate multiply and add for the weighted values. On PD0, changing only the tile moved the single-head median from 790 to 779 microseconds. Adding vector arithmetic took it to 672. For four heads the corresponding times were 1764, 1709 and 1278 microseconds. This separates the effect of transfer shape from arithmetic.

The final six-arm comparison keeps the value tile fixed. A is the selected value tile with original dot and merge. B changes the four-lane QK product. C changes only the merge. D changes both. E and F use eight dot accumulators with the old and new merge respectively. A–D preserve the full intermediate and output bytes for every timed case. This equivalence is relative to the selected split order. Changing the split count also changes softmax reduction order. E/F use their own linked arithmetic reference, retain exact agreement with each other, and have distinct ordered semantics. All arms are checked against the same FP64 reference per active head and check unused heads.

| PD0 real input | A (µs) | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One active head | 672.1 | 649.2 | 395.0 | 385.3 | 609.5 | 346.3 |
| Four active heads | 1278.7 | 1185.8 | 1189.8 | 1099.1 | 1039.3 | 941.2 |

For one head most of the strict gain comes from the merge. For four heads the split kernel and merge each matter. F is an explicit precision choice, 1.93–2.02× and 1.35–1.37× over A on the measured one-head and four-head cases. Maximum per-head relative L2 for the changed order was below 2.13e-7. Keep D for the four-accumulator contract. The data do not establish general equivalence for reassociated arithmetic or other masks.

## Activation encoding and RMSNorm

The SIMD adapter in `tensor.kl1_hpc_simd.lowering` returns ordered peak and encode launches. Its caller owns separate 64-byte-aligned peak scratch. A single unchanged product consumes either encoding. Arms A/B/C compare single-stage native rounding, partitioned scalar and partitioned SIMD. Peak and metadata padding are part of the checked output. Direct measurements below are warm PD0 medians in microseconds, without the subsequent product.

| Rows | K | Single | Partitioned scalar | Partitioned SIMD |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 109.2 | 49.5 | 49.3 |
| 1 | 6144 | 89.6 | 55.3 | 52.9 |
| 4 | 2048 | 115.3 | 59.0 | 56.4 |
| 4 | 6144 | 146.4 | 163.3 | 148.9 |

The K2048 gains mostly come from removing redundant peak scans. K6144 M4 keeps the single-stage encoder. A smaller packing time alone is insufficient to choose a paired projection. K4096 appears only as a held-out screen.

For M1 RMSNorm, A/B/C first run ordered RMS followed by these three encoders. D uses the earlier two-launch fusion. E reduces eight partial square sums as in D and carries bounds on each unnormalized peak. The scale exponent is accepted only when the interval stays in one bin. Otherwise the kernel scans that slice after normalization. The evaluation order of each output is preserved. See the [bound and fallback](../../tensor/kl1_hpc_rms_peak/README.md) and the independent per-word reference in that directory.

At worker shift 5 on the five measured real inputs, both slices certified, and all five arms produced identical codes and metadata. On PD0, C to E was about 140 to 97 microseconds on prefill and 145 to 87 on decode. A generated safe case differs by two code bytes between the ordered and segmented RMS reductions. The generated threshold case requires one fallback. At shift 3 it took 227 microseconds for E versus 141 for C. D and E agree within the segmented contract. A caller needing guaranteed ordered RMS should keep A/B/C. Tests include non-finite gamma, non-finite input and sum overflow.

## Reproduction and scope

The public files contain hashed data identities, per-trial times and command counts, physical domain deltas, sampled HBM, numerical checks and original receipt identities. They exclude captures, the SDK and executable blobs. Each directory has its own linked-image proof, source and device harness. Device runs require an authorized owner, matching data and independently validated artifacts. Workstation-only staging utilities mentioned in individual lab notes are outside this public tree.

```sh
python3 -B -m tools.hpc.replay docs/research/hpc-vector.json docs/research/hpc-many.json
python3 -B -m tools.hpc.rounds docs/research/hpc-transfer.json docs/research/hpc-dot.json docs/research/hpc-rmspeak.json
python3 -B -m unittest tools.hpc.test_rounds tensor.kl1_hpc_simd.test_lowering
python3 -B -m tensor.kl1_hpc_tests
```

The first command covers 57 processes and 1,806 trials. The second covers 56 processes and 4,252 trials. Together they represent 13,422 retained output or intermediate files. Use the JSON output switch on the replay programs for all pairs and both orders. Confirmations and screens remain distinguishable. Correctness diagnostics run separately. A sampled HBM high-water mark is in bytes and can miss short-lived allocations.

Partitioning KV and merging softmax states follows the general [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) idea. The device code, Paged13-compatible page traversal, LM transfers, ordered arithmetic and verification are specific to this project. No third-party kernel source or SDK header is redistributed.
