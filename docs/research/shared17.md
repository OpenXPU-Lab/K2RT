# Shared projection weights for KL1 prefill and decode

The full 42-layer Q8 model used one physical W8 code plane and one FP16 scale plane per projection block. Prefill and decode reused the same 284 blocks across both physical domains. The lowering removed 2,389,770,240 bytes of the old resident SIMD representation and retained 284,794,880 bytes of other original constants. Token tensors, KV state, attention, and output pitch follow the original graph.

The ordered FP32 arm uses the existing SIMD multiply/add order for prefill and reads the two shared weight planes separately. Decode uses Stream16. The three-digit arm uses two-token SDNN tiles in prefill, with independently encoded activation scales for each token and K1024 slice. The original single-row terminal projection and decode use the existing two-digit Stream16 arithmetic. Odd multirow prefill extents are rejected in three-digit mode.

| Window | Request mode | FP64 gate | Worst relative L2 | Prefill median | Request median | Sampled HBM peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ordered A pilot | 1 natural | 6/6 | 0.000744323 | 3.405 s | 4.157 s | 2,704,146,432 B |
| Ordered A repeat | 3 natural | 18/18 | 0.000744323 | 3.399 s | 4.149 s | 2,704,146,432 B |
| Stream16 one-row prefill | 1 fixed | 0/6 | 0.002100463 | 3.477 s | 4.227 s | 2,705,719,296 B |
| Stream16 four-row prefill | 1 fixed | 0/6 | 0.002100463 | 1.158 s | 1.884 s | 2,705,981,440 B |
| Three-digit two-row A | 3 natural | 18/18 | 0.000766281 | 2.362 s | 3.087 s | 2,706,112,512 B |
| Ordered B | 1 natural | 4/4 | 0.000892057 | 3.399 s | 3.850 s | 2,704,146,432 B |
| Three-digit two-row B | 1 natural | 4/4 | 0.000931806 | 2.370 s | 2.820 s | 2,706,112,512 B |

Every accepted output row contains 130,560 FP32 logits. Acceptance requires the independent CPU FP64 top-1 ID and relative L2 of at most 0.001. The ordered A pilot and repeat reproduced 6/6 and 18/18 original Stream16 control rows bit for bit. The three-digit A arm matched the CPU greedy IDs and ordered top five for all 18 rows. The one-row trial failed the natural gate at prefill. Its first retained archive matches the fixed-trajectory archive by SHA-256, and all six rows on both fixed paths exceeded the gate. Timing from the fixed windows covers teacher-forced replay with the recorded continuation.

The B holdout reorders the original token IDs and uses an independent CPU FP64 continuation. Both B routes matched the CPU greedy IDs and ordered top five on all four calls. The three-digit B route changed 522,226 of 522,240 FP32 words relative to ordered B. Its maximum relative L2 was 0.00126646 against ordered B and 0.000931806 against CPU FP64, the reference used for acceptance. The three-digit request took 25.6% less time than ordered in the three-request A comparison and 26.8% less in the single-request B observation.

The earlier two-representation Stream16 control had a 4.095 s resident request median over three runs, a 5,093,982,208 B sampled HBM peak, and 5,064,715,392 B of resident uploads. The ordered pilot used 2,674,945,152 B of uploads. The three-digit run used 2,676,856,448 B of uploads and issued 27,810 and 9,882 physical tasks across PD0 and PD1 for the three requests. Each request clock starts after loading and binding and includes all prefill and decode calls, synchronization, output download, status checks, and greedy selection. CPU-oracle validation is outside the request clock. Comparisons use independent windows on the same stack and apply to these inputs and arithmetic contracts. [Earlier control](../../examples/reuse13/stream16_greedy.json), [shared-weight observations](shared17.json).

## Replay the evidence

Run from the repository root.

```sh
python -IB tools/replay_shared17.py
python -IB tools/replay_shared17.py --raw ordered-a-pilot FP64_DIR NPZ_DIR
python -IB tools/replay_shared17.py --raw ordered-b B_FP64 B_ORDERED_NPZ --raw stream-three-b B_FP64 B_THREE_NPZ
```

The first command recomputes the recorded gate, task totals, rounded allocations, sampled peak, and request medians. Optional `--raw` arguments name a published window, its CPU reference directory, and its output directory. The raw check verifies original NPZ SHA-256 values and recomputes the Float64 comparisons across every vocabulary element. Supplying both B output directories also checks their per-word and relative L2 differences. The public evidence includes relative clocks, allocation sizes, and hashes. Raw captures, reference archives, and model weights are external assets. Metrics such as physical HBM samples and wall times come from the guarded device and host records.

## Rebuild and prepare the model

Build the ordered split-weight images with `tensor/kl1_projection_perf/shared17_build.sh` in the existing offline KL1 build environment. The host check `tensor/kl1_projection_perf/shared17_host.sh` compares the old and shared-layout workers bitwise. The dual build review is `python -B -m tensor.kl1_projection_perf.review A B review.json shared17 --build-logs A_LOG B_LOG`. Build the three-digit images with `tensor/kl1_multi17/build_three.sh` and admit the linked images with `python -B -m tensor.kl1_multi17.proof BUILD_DIR --three`. These steps need the authorized KL1 toolchain archive.

Use the reviewed images, original Q8 checkpoint, and CPU reference when preparing the public runner. The shared route requires fused placement and resident replay.

```sh
python -B -m examples.kl1_v04.run --stage model --profile single-last --workers full \
  --steps 6 --repeat 3 --assets "$ASSETS" --weights "$GGUF" --reference "$ORACLE" \
  --simd-v2 "$SIMD" --simd-v2-review-sha dc34c05574ddae74785673e43369c0ac0f7efa5e64b6db32ca5d9a015cf9bce2 \
  --simd-max-terms 536870912 --lane-weights interleave --resident --replay --fanout=fuse \
  --aux-images "$AUX" --tiled-score --row-gate=vector --row-norm=scalar \
  --paired-images "$STREAM16" --paired-all --stream16 --stream16-reuse --shared-projection-weights \
  --exact17-images "$ORDERED" --preflight
```

For the three-digit route, replace `--exact17-images "$ORDERED"` with `--multi17-images "$THREE" --multi17-variant three --row-profile17 docs/research/rows17-three.json`. The four-row diagnostic uses the admitted two-digit images, the [paired row profile](rows17-paired.json), and `--fixed-input`. The pinned secondary CPU fixture uses `--alternate --steps 4`. Its 28 input IDs are a different order of the same token set and its continuation is computed independently. For device execution, supply the reviewed `--native`, its `--native-sha256`, a matching `--grant`, and `--out` within a guarded SDK window. [Three-digit row profile](rows17-three.json).

## Where the request time went

The A repeat measurements include 28 input tokens and five decode steps after prefill. The execution interval excludes initial weight uploads, independent output verification and diagnostic readback. The following prefill values are per-field medians over three calls, in milliseconds.

| Arithmetic | Physical launches | Launch calls | Wait calls | Staged download | Staged upload |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordered | 748 | 1.744 | 3308.421 | 41.140 | 42.984 |
| Three digits | 7554 | 13.307 | 2254.334 | 40.426 | 42.064 |

The wait column measures host time inside completion calls, including outstanding device work. It does not isolate synchronization overhead or identify which compute unit was active. Both plans waited 255 times per step. The logical copy volume was 50,846,720 bytes during prefill and 2,075,648 bytes per decode step, staged through the host in both directions. Reusing weights did not remove those transfers. On this input most of the time saved appears in shorter waits despite higher submission time. Disentangling compute, memory stalls and dependency idle time needs device-side measurements. The [ledger](shared17.json) retains per-call counters.
