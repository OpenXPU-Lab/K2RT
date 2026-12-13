# Paired SDNN projection in the full Q8_0 graph

One K200 card ran the same 42-layer, 2B-parameter checkpoint across both physical domains. The Q8_0 fuse control and the two paired candidates used the same 28-token prompt, five one-token decode graphs and 130,560-logit last-row outputs. Each candidate first ran one fixed oracle trajectory, then three greedy requests. The matched timing comparison uses the three greedy requests per process. The host still prepares weights and RoPE coefficients, orchestrates the graph and reads logits to select tokens. CPU operator fallback was disabled. [Q8_0 fuse control](block15.md) · [Paired model ledger](paired15.json)

## Executed route

The first paired decoder replaces 210 of the 254 original Q8_0 projection dispatches per decode call, or 82.7%. The substitution is 168 on PD0 and 42 on PD1. The expanded planner admits narrower and wide terminal decode projections and replaces all 254 original dispatches, 169 on PD0 and 85 on PD1. Some wide output panels are partitioned further, yielding 284 paired parts per decode call. Both candidates retain the original 718-launch prefill, including the last-row SIMD output. The coverage denominator counts original projection dispatches. It excludes attention, normalization and other nonprojection work.

| Decode route | Replaced SIMD projections | SDNN product tasks per step | Associated CL tasks per step | All launches per decode | Physical tasks over three greedy requests, PD0 / PD1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 fuse | 0/254 | 0 | 0 | 718 | 11,394 / 1,530 |
| Paired SDNN | 210/254 | 756 | 1,806 | 3,070 | 39,744 / 8,460 |
| Expanded paired SDNN | 254/254 | 904 | 2,176 | 3,544 | 41,409 / 13,905 |

The CL tasks pack activations, merge residuals and reduce the slice products. Physical queue deltas cover both engines and match the sum of the lowered graph counters. The SDNN split comes from the verified product image binding and planned symbol counts reconciled with provider launch totals. [Compiler lowering](../../compiler/v04/paired_graph15.py) · [Reviewed image catalog](../../compiler/v04/paired_images15.py)

The SDNN path uses the original K32 Q8 codes and FP16 scales with K-sliced execution. On each slice, device code forms a main and a residual INT8 activation row, combines their products and accumulates the slice results in FP32 order. This changes the activation and reduction arithmetic relative to the original FP32-input SIMD path. The runner checks the PACK and ADD error fields from device status slabs after each paired decode graph. The first candidate downloads 311,808 bytes per decode call and the expanded candidate downloads 368,768 bytes. These are additional to the full-logit reads and host-staged data transfer. [Activation codec](../../compiler/v04/packed_residual15.py) · [Status checks](../../compiler/v04/paired_graph15.py)

## Numerical checks

The independent FP64 gate requires the same top-1 ID and relative L2 error at most 0.001 per full-vocabulary row. Each candidate passed all six fixed-trajectory captures and all 18 greedy captures. The ordered top five also matched for every row. The paired greedy requests committed the same six IDs as the FP64 and Q8_0 control sequences, including the initial prefill result. The fixed-trajectory runs validate graph outputs on prescribed inputs.

| Arm | FP64 gate | Worst relative L2 | Bitwise equal rows against Q8_0 fuse |
| --- | ---: | ---: | ---: |
| Q8_0 fuse greedy | 18/18 | 0.000006866 | Control |
| Paired SDNN fixed trajectory | 6/6 | 0.000605804 | 1/6 |
| Paired SDNN greedy | 18/18 | 0.000605804 | 3/18 |
| Expanded paired SDNN fixed trajectory | 6/6 | 0.000744323 | 1/6 |
| Expanded paired SDNN greedy | 18/18 | 0.000744323 | 3/18 |

The three bitwise-equal greedy rows in each candidate are prefill. Of 1,958,400 FP32 words in the 15 greedy decode rows, 1,958,271 in the first candidate and 1,958,340 in the expanded candidate differ from the Q8_0 control. The prompt passed the greedy output and error-threshold gates. [Original array digests and per-row comparisons](paired15.json)

## Time, memory and transfer

The request interval includes all graph submissions and waits, status checks, full-logit readback, materialization and argmax. It excludes weight loading and packing, post-request FP64 comparison and output archival. Decode throughput counts the 15 real tokens after prefill across the three greedy requests and divides by the summed decode intervals. Time to first result is measured at the prefill argmax.

| Greedy arm | First result median (s) | Decode median (s) | Decode tok/s | Request median (s) | Weight upload (B) | Peak simultaneous HBM (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 fuse | 3.366 | 3.581 | 1.396 | 6.948 | 2,674,565,120 | 2,703,228,928 |
| Paired SDNN | 3.365 | 2.139 | 2.341 | 5.503 | 4,735,747,200 | 4,765,646,848 |
| Expanded paired SDNN | 3.364 | 1.772 | 2.825 | 5.137 | 5,069,073,664 | 5,098,831,872 |

Relative to Q8_0 fuse, paired decode throughput increased by 67.7% in the first candidate and 102.4% in the expanded candidate. Median hot request time decreased by 20.8% and 26.1%, respectively. The fixed-trajectory requests took 5.496 s and 5.147 s. They spent 2.131 s and 1.779 s on five forced decode calls. Both layouts are simultaneously resident. Retaining the original SIMD payload and adding paired arenas increased weight and constant upload by 2,061,182,080 B in the first candidate and 2,394,508,544 B in the expanded candidate. Their whole-process times including startup and post-request work were 36.381 s and 38.246 s. The Q8_0 control process took 35.137 s.

| Three greedy requests | Host-staged bytes per direction | All hot H2D bytes | All hot D2H bytes | Hot device status bytes |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 fuse | 183,674,880 | 183,726,912 | 193,075,200 | 0 |
| Paired SDNN | 183,674,880 | 183,726,912 | 197,752,320 | 4,677,120 |
| Expanded paired SDNN | 183,674,880 | 183,726,912 | 198,606,720 | 5,531,520 |

All three paths use explicit host staging for the same cross-domain spans. The experiment covers one fixture, separate process windows and three greedy requests per timed arm. The paired path uses a mixed-engine provider build and its own runner hash. It keeps the checkpoint, graph input, retained runtime owner and validation fixture pinned. [Per-window identities, counters and relative samples](paired15.json)

The separate Direct15 host-bridge run reported a six-request pooled median of 0.616 s for the same six-token request extent. The expanded paired SDNN median was 5.137 s, about 8.3 times that host-bridge timing. The host-bridge model uses the folded three-plane, nine-term scaled INT8 representation. The paired path uses original K32 weights and two INT8 activation rows per slice. Each numerical result is measured under its own arithmetic contract. The separate windows and provider builds do not isolate the effect of any single operator or the transport. [Direct15 host-bridge arms](direct15.md) · [Folded arithmetic](provider14.md)

## Replay

```sh
python3 -IB tools/replay_paired15.py
python3 -IB tools/replay_paired15.py --evidence /path/to/evidence-root --reference /path/to/fp64
```

The first command checks the published counters, relative timing and HBM samples, and numerical gate from the recorded distances and output digests. Authorized raw replay additionally verifies each receipt and manifest, decodes the physical queue snapshots, checks the original NPZ bytes and recomputes logits comparisons using the pinned FP64 reference and the Q8_0 control. It expects `evidence/<tag>/receipt.json`, `evidence/<tag>/manifest.json` and `readback/<tag>/<case>/output/model-<repeat>-<step>.npz`. The FP64 directory contains the pinned `run.json` and six `call-*.npz` files. The public ledger contains hashes and aggregate data. [Verifier](../../tools/replay_paired15.py)

## Interpreting the remaining gap

[Per-step counters](paired15-timing.json) cover all 15 greedy decode calls in each arm. Each row below is the mean in milliseconds.

| Implementation | Application | Launch calls | Wait calls | Upload | Download |
|---|---:|---:|---:|---:|---:|
| Ordered SIMD | 716.172 | 1.725 | 706.255 | 4.298 | 2.757 |
| Paired, 210 projections | 427.108 | 7.525 | 408.395 | 3.992 | 2.974 |
| Paired, 254 projections | 353.923 | 8.132 | 335.446 | 3.722 | 2.939 |

All three schedules make 255 waits and stage 2,075,648 bytes between domains per decode step. The provider clocks are host intervals. A wait includes unfinished device work and time spent joining separate streams. These numbers do not attribute 335 ms to synchronization overhead or establish an HBM bandwidth limit. Even eliminating the measured launch interval alone would save about 2.3% of the expanded step under an additive assumption.

The paired plan sends two activation rows to each SDNN product, performs K32 scaling, merges residuals and adds partial FP32 outputs. It retains the original layout for prefill, the packed layout for decode, and separate status regions. The remaining execution target is a common prefill/decode layout and a fused K-slice reduction with status propagation. Any replacement must retain the same error checks, remeasure both phases and compare against the folded route.

## Executing with authorized assets

Use the [model harness](../../examples/kl1_v04/README.md) with an admitted Q8 interleave bundle, vector gate, scalar norm and tiled score kernels. Enable mixed CL and SDNN support in the provider build (`K2RT_ENABLE_SDNN_BIND=1`). Add a directory with `compact.bin`, `rows.bin`, `residual_pack.bin` and `residual_merge.bin` matching the catalog above. The [resident chain](../../examples/reuse13/flash15/README.md) uses these same four images. In addition to the environment-specific assets, owner grants and digest arguments, the matched run uses these options.

```sh
--stage model --profile single-last --on-pd 0 --workers full --steps 6 \
--lane-weights interleave --simd-max-terms 536870912 --fanout fuse --resident \
--replay --tiled-score --row-gate vector --row-norm scalar \
--paired-images "$PAIRED" --paired-all --repeat 3
```

For the 210-dispatch arm omit `--paired-all`. For the ordered control omit both paired options. Start a paired candidate with one repeat and `--fixed-input`. Require every call to pass independently before running greedy requests. A fixed capture records completion even outside tolerance. Supply fresh grants, verify the device condition and use exclusive ownership. The public tree contains no vendor images or checkpoint. The general compiler also supports standalone single-row programs with `preserve_first=False`. This option was added after the application runs and has CPU coverage only.
