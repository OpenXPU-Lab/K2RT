# Dual-domain Q8_0 and signed 4-bit full-model inference

One K200 card ran the same 42-layer, 2B-parameter graph across two physical domains. Each of five processes ran three requests after loading weights. A request contained one 28-token prefill and five single-token decode calls. The Q8_0 arms ran greedy decoding and committed six IDs per request, including the prefill result. The signed 4-bit (S4) arms replayed the FP64 oracle's fixed input trajectory and captured six argmax results per repeat. The host prepared the weights and RoPE coefficients, orchestrated submissions, materialized the result and selected tokens. CPU operator fallback was disabled. [Model runner](../../examples/kl1_v04/run.py)

The Q8_0 projection path uses K32 groups and the original FP16 factors. The S4 control and candidate quantize the same projection blocks with the same signed codes and FP16 factors. The widened control stores each 4-bit code in an 8-bit lane. The packed kernel reads two codes per byte with the same accumulation order. This experiment re-quantizes the pinned Q8_0 checkpoint's projection weights. The unchanged payload, including embedding weights, still occupies 284,794,880 bytes in each arm. [S4 codec and projection contract](../../compiler/v04/block15.py)

## Full-vocabulary checks

Each of the 90 NPZ archives contains one last-row vector of 130,560 FP32 logits. The replay verifies every archive against its original receipt, compares the underlying FP32 words and recomputes each row's error against the pinned external FP64 oracle. That oracle supplies the greedy trajectory and scores for the Q8_0 precision gate. The gate requires the same top-1 ID and relative L2 error at most 0.001. The ordered top-5 count is reported separately. [Raw comparison code](../../tools/replay_block15.py) · [FP64 reference reader](../../examples/kl1_v04/check_logits.py)

| Arm | Request mode | FP64 gate passes | FP64 top-1 | FP64 ordered top-5 | Worst relative L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Q8_0 fuse | Greedy | 18/18 | 18/18 | 18/18 | 0.000006866 |
| Q8_0 tile | Greedy | 18/18 | 18/18 | 18/18 | 0.000006866 |
| S4 widened fuse | Fixed trajectory | 0/18 | 15/18 | 0/18 | 0.470639 |
| S4 packed fuse | Fixed trajectory | 0/18 | 15/18 | 0/18 | 0.470639 |
| S4 packed tile | Fixed trajectory | 0/18 | 15/18 | 0/18 | 0.470639 |

The S4 widened and packed fuse arms match on all **18 vectors and 2,350,080 FP32 words**. The Q8_0 fuse-to-tile and S4 packed fuse-to-tile comparisons each match on the same number of vectors and words. The S4 result establishes preservation of the widened S4 computation under storage packing and placement changes. Its FP64 errors rule out adoption under the tested Q8_0 quality contract. [Per-call identities and metrics](block15.json)

## Resident memory and request timing

The request interval starts before input transfer and ends after all six graphs finish, including logit readback, materialization and argmax. It excludes process startup, weight parsing and upload, post-request numerical comparison and archive writing. Time to first result measures the interval to the prefill's selected ID. Decode rates divide the 15 later calls by their summed application intervals in the three requests. For Q8_0 those calls each commit one real token. For S4 the rate describes forced graph execution.

| Arm | Weights uploaded (B) | Sampled HBM peak PD0 / PD1 (B) | Peak simultaneous HBM (B) | First result median (s) | Request median (s) | Decode calls/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 fuse | 2,674,565,120 | 1,951,531,008 / 751,697,920 | 2,703,228,928 | 3.366 | 6.948 | 1.396 |
| Q8_0 tile | 2,674,565,120 | 1,577,189,376 / 1,126,039,552 | 2,703,228,928 | 3.432 | 7.068 | 1.375 |
| S4 widened fuse | 2,674,565,120 | 1,951,531,008 / 751,697,920 | 2,703,228,928 | 3.366 | 6.947 | 1.396 |
| S4 packed fuse | 1,549,967,360 | 1,180,041,216 / 398,589,952 | 1,578,631,168 | 3.382 | 6.998 | 1.383 |
| S4 packed tile | 1,549,967,360 | 981,860,352 / 596,770,816 | 1,578,631,168 | 3.447 | 7.120 | 1.362 |

Packing saved **1,124,597,760 bytes** of weight upload (42.0%) and the same number of bytes at the simultaneous sampled HBM peak (41.6%). The upload counter interval was 1.189 s for widened S4 and 0.696 s for packed S4 with fuse placement. Median hot request time increased by 51.5 ms. Tiled placement shifted resident memory between domains, with the same combined peak for each precision. The simultaneous peak is the maximum of the per-sample PD sums. This is sampled driver accounting over each window.

## Physical placement and transfer

`fuse` combines eligible projections on the assigned domain. `tile` also splits eligible output columns across domains. Both modes ran with explicit host staging. Physical queue deltas are summed per domain over three requests and checked against provider launches. Guard regions matched before and after every window. Every process exited successfully, and both domains returned to zero live sessions and HBM allocation. [Placement implementation](../../compiler/v04/fanout.py)

| Placement | Physical tasks PD0 / PD1 | Host-staged bytes per prefill, per direction | Host-staged bytes per decode call, per direction | H2D / D2H bytes over three hot requests |
| --- | ---: | ---: | ---: | ---: |
| Fuse | 11,394 / 1,530 | 50,846,720 | 2,075,648 | 183,726,912 / 193,075,200 |
| Tile | 11,394 / 3,042 | 99,015,680 | 3,795,968 | 354,038,592 / 363,386,880 |

Tiling increased host-staged transfer volume from 183,674,880 to 353,986,560 bytes per direction over three requests. Median request time increased by 120.8 ms for Q8_0 and 121.3 ms for packed S4. The hot H2D/D2H totals include staging, aligned request inputs and full-logit reads. The provider counts each staged span once in `copy_bytes` and in both directional transfer counters. Weight uploads, guard traffic and image readback are recorded separately from the hot calls. The five arms ran in separate processes with three repeats each. The original Q8_0 fuse run used an earlier runner hash than its tile comparison, with the same model, native library and device image hashes. The timing describes this fixture and placement, with no service, concurrency or long-context measurement. [Counters, relative samples and pins](block15.json)

## Replay

Run the standard-library verifier from the repository root to reproduce the tables from recorded durations, byte counters, HBM samples, numeric distances and output digests.

```sh
python3 -B tools/replay_block15.py
```

With authorized access to original evidence and FP64 reference files, add both options. The evidence root contains `evidence/<tag>/receipt.json`, `evidence/<tag>/manifest.json` and `readback/<tag>/<case>/output/model-<repeat>-<step>.npz`. The FP64 directory contains the pinned `run.json` and `call-00.npz` through `call-05.npz`. This mode verifies the two physical queue snapshots and raw outputs, recalculates the gate and bitwise comparisons, and checks the resulting ledger against the published one.

```sh
python3 -B tools/replay_block15.py --evidence /path/to/evidence-root --reference /path/to/fp64
```

The ledger carries relative times and SHA-256 identities. Original receipts, models, device binaries, the FP64 reference and full logits remain with their respective authorized holders. Recorded replay uses the ledger digests and counters. Original replay checks the raw array bytes and the reported clocks and transfers against their traces.

## Where the compact Q8 time goes

A separate one-request run used the Q8 fuse placement and `--trace-ops` in place of replay. It completed the FP64 checks, with 3,798 and 510 device submissions on the two domains. The [trace](trace15.json) groups observations as [count, summed host nanoseconds] by symbol and N × K × T. The [replay](../../tools/replay_trace15.py) checks counts and reconstructs fractions.

The two interleaved projection kernels accounted for 95.39% of serialized operation time in prefill and 95.52–95.61% per decode step. Projections of 6,144 × 2,048 and 2,048 × 6,144 alone accounted for 69.87% and 63.36–63.42%, respectively. The forced waits remove parallelism. The fractions do not measure production critical-path time or device utilization. The packed S4 comparison also shows that halving the code storage leaves most of this path's execution cost intact. This experiment cannot separate instruction issue, unpack and reduction stalls.

### Rebuilding the S4 experiment

Build the projection suite twice with the `s4` variant and check both builds with [the review tool](../../tensor/kl1_projection_perf/review.py). Use the same kernel admission checks as for the original projections, including device-specific image and argument validation. The model runner takes the original interleaved Q8 plan with `--lane-weights interleave --resident --replay --fixed-input --s4-study packed` and a signed-four-bit review and image bundle. For the storage control, select `--s4-study widened` and the original interleaved Q8 images. Both require the single-last model profile and `--fanout fuse` or `--fanout tile`. A capture-complete event only indicates that the device calls and collection finished. The fixed trajectory retains historical counter names for compatibility. Never count those steps as committed generation. The [codec](../../compiler/v04/block15.py) also accepts tiled GGML Q4_0 blocks. That lossless importer has CPU coverage only.
