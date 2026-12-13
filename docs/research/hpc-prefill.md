# Contiguous M28 projections on KL1

The FP32 source is the complete 28-row W17 prompt fixture. Upstream normalization, FFN and attention results are reconstructed using the archived reference recipe. The retained T4 input slices at rows 0 and 16 or 20 and the SHA-256 of all 28 rows must match the existing fixture identities. Each projection shares its original signed Q8_0 weights and binary16 scales across both graphs. Reverse packing must restore the original block bytes. The five projections represent KV, Q, gate, up and down. They do not sample every layer or a live request.

## Resident results

Each row below compares seven optimized four-row graphs with one three-launch M28 graph. Both start with FP32 X and end with all 28 FP32 rows. Each submits one terminal wait. Timings are warm medians in microseconds. Ratios are medians of paired measurements, with 24 fresh pairs on each physical domain and both orders represented equally. The two domains were tested separately.

| Projection | N | K | PD0 seven T4 | PD0 M28 | PD0 ratio | PD1 seven T4 | PD1 M28 | PD1 ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KV | 512 | 2048 | 1054.7 | 517.0 | 2.039 | 1052.1 | 516.5 | 2.036 |
| Q | 2048 | 2048 | 2874.3 | 1500.4 | 1.916 | 2894.0 | 1535.4 | 1.885 |
| Gate | 6144 | 2048 | 7750.0 | 4148.1 | 1.868 | 7742.9 | 4141.3 | 1.870 |
| Up | 6144 | 2048 | 7749.6 | 4147.9 | 1.868 | 7742.8 | 4141.7 | 1.870 |
| Down | 2048 | 6144 | 8253.6 | 4488.6 | 1.839 | 8248.0 | 4483.9 | 1.840 |

The K2048 control runs peak, partitioned SIMD encode and T4 product seven times, 21 launches. For K6144 the faster control uses native rounding followed by T4 seven times, 14 launches. All use distinct per-block scratch and one terminal wait. Host transfer, setup, poisoning, guard checks and output reads occur outside each timed interval. A case uses identical resident X/W/S and output addresses in both arms. Both orders and the 95% stratified interval favor M28 for all ten domain/fixture pairs. These results are local to the named inputs, board and timer.

The inputs, product, partials and finish are covered by linked proofs. Seven independent ordered T4 references agree with the M28 reference. Across all rows the largest relative L2 versus FP64 on the original Q8_0 blocks was 4.619e-6 or less, and maximum absolute error was under 7.38e-6. Every timed output was compared byte for byte with its ordered reference after writing the bitwise inverse. The initial verification additionally reads all code and metadata, partials and applicable control peak buffers with their padding. All source buffers and guards are checked. The tested guarantee is conditional on finite admitted data and the current reduction order.

## Storage and handoff

Use the [plan adapter](../../tensor/kl1_hpc_dense/plan.py) with shapes (M, N, K/32, output pitch in FP32 elements). The contiguous set is exactly the four geometries above. The earlier down case with pitch 2176 remains a separate calibration. The plan checks disjoint storage, capacity and owner and returns three launches in CL, SDNN, CL order. Bind the pinned pack, product and finish images. Keep every row/slice status and wait for completion before reusing either temporary. All scratch figures below exclude alignment, guards, runtime and other graph data.

| Projection | W and scales once (bytes) | Packed activation | Metadata | Partial scratch |
| --- | ---: | ---: | ---: | ---: |
| KV | 1,114,112 | 270,336 | 3,584 | 524,288 |
| Q | 4,456,448 | 270,336 | 3,584 | 2,097,152 |
| Gate or up | 13,369,344 | 270,336 | 3,584 | 6,291,456 |
| Down | 13,369,344 | 794,624 | 10,752 | 6,291,456 |

One pass over W and its K32 scales replaces seven logical passes. The physical product writes 128 rows per K1024 slice, of which the finish consumes 84 digit rows. These are logical operands and writes. The ledger separately records physical queue deltas and sampled HBM allocation in bytes. Neither yields a measured HBM bus rate. The earlier [M28 note](hpc-dense.md) documents the ordered digit reconstruction, status behavior and build dependencies.

## Verification

The [public ledger](hpc-prefill.json) covers 600 verification, warmup and timed trials including the screen, 6,780 physical launches and 630 retained files. The auxiliary archives hold exact byte arrays for the initial intermediate checks. The private audit reads each archive and compares every member's length, type and content with the reconstructed row or partial oracle. Public replay checks the recorded identities, order, physical counts, bytes, numerical gate and intervals. Real data, binaries and SDK headers remain outside this checkout.

```sh
python3 -B -m tools.hpc.replay docs/research/hpc-prefill.json
python3 -B -m unittest tensor.kl1_hpc_dense.test_plan
```
