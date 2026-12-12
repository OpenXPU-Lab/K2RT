# K200 full-graph results and implementation reuse

## What improved

A single K200 ran a 42-layer, 2B-parameter Transformer, pretrained ResNet-50 and SD1.5. Each workload uses a different provider boundary. The Transformer uses the generic matrix compiler, CL kernels, XDNN and a single resource owner. The vision example submits an explicit sequence of vendor operations on a leased arena. The diffusion runner reuses the historical graph and weight layout with a K2RT scratch arena, fences, replica placement and Euler update. These runs do not demonstrate automatic import of arbitrary networks.

| Workload | Control | Candidate | Correctness and scope |
| --- | --- | --- | --- |
| 2B, resident request, 28 IDs in, 6 out | 747.06 ms | 628.33 ms | Same nine-product contract, complete last-row logits identical, LM12 vs LM11 |
| [ResNet-50](../../examples/vision13/README.md), JPEG bytes to ranked classes | 40.98–41.05 images/s | 54.72–56.09 images/s | Ordered full logits identical, 64 requests per arm, includes fill and drain. Median latency rose from about 24 to 26.6 ms |
| [SD1.5](sd15-full13.md), 512 × 512, 20 steps, two seeds | 46.82 s serial | 26.06 s parallel | Through last PNG, one qualification pair. Two independent requests. All 26 files per image match |
| [Paged attention](../../examples/paged13/README.md), D32, 16,384 tokens | 57.99 ms contiguous | 58.30 ms paged | Same output bytes. Standalone component, one shared KV pool. No long-context model throughput claim |

On PD1 the vision residual fusion took physical tasks from 200 to 168 per image and improved end-to-end throughput by about 2.3%. Logits changed and both top-five orders held. The explicit fusion option stays separate from the bitwise preprocessing comparison. The four-thread CPU control with unfused Torchvision weights delivered 11.02–11.37 images/s. Two photographs are a regression set, not an accuracy benchmark.

## Matrix and placement comparison

MiniCPM5-2B Q8_0 is the application fixture. Its model, FP64 reference, driver, XRE, XDNN, provider, Rust and command hashes are in the [measurement record](scale13.json). Each window has three natural greedy requests. Each timing column is the median of that window. First output includes host work up to selection. Decode counts the subsequent five IDs divided by their five application intervals. Wall covers the whole six-ID request using resident weights. File validation, initial packing, upload and offline scoring are excluded. Per-window process time includes all of those stages and three requests. One short prompt cannot establish general model accuracy or sustained serving performance.

| Window | Weight planes and placement | First output ms | Decode tok/s | Wall ms | Sampled HBM PD0 + PD1 GB |
| --- | --- | ---: | ---: | ---: | ---: |
| LM12 | 3, separate activation planes, automatic | 411.82 | 14.92 | 747.06 | 4.41 + 2.91 |
| LM11 | 3, joined, automatic | 294.32 | 14.98 | 628.33 | 4.41 + 2.91 |
| LM6 | 3, joined, one PD | 270.34 | 11.95 | 689.12 | 7.24 + 0 |
| LM5 | 3, joined, distribute sibling operations | 275.51 | 14.26 | 626.69 | 5.21 + 2.12 |
| LM4 | 3, joined, split host bridge | 300.50 | 14.85 | 637.08 | 4.41 + 2.91 |
| LM14 | 2 for very wide matrices, 3 elsewhere | 298.03 | 15.09 | 629.81 | 4.28 + 2.78 |
| LM10 | 2, joined, automatic sibling placement | 254.44 | 17.58 | 538.97 | 3.62 + 1.45 |
| LM13 | 2, joined, force cost-aware splits | 280.56 | 17.79 | 561.78 | 3.09 + 1.98 |

LM2→3 and LM7→8 provided forward and reverse controls. The respective control and joined wall medians were 747.44→634.84 and 744.83→634.71 ms. The first pair predates the final scratch-consumer checks. LM11 and LM12 were run with the same final matrix code. LM9's expansion policy lowered to the same command digests as LM5. The extra policy provided no independent gain on this input.

All ten three-plane windows reproduced the control's 130,560 FP32 words at each of 180 steps, with maximum relative L2 0.000552 against FP64. The FP64 prefill reference has 28 rows, of which only the final row is materialized and compared. The six-product and mixed variants change the precision contract. All 54 of those steps matched top one and ordered top five, but none matched every output bit. Maximum relative L2 reached 0.002604 with two planes and 0.000569 with mixed planes. The all-two-plane path passes the explicit 0.01 gate and fails the 0.001 gate. Its packed panels shrink from 6.748 to 4.498 GB. LM10 took 37.94 seconds for its complete worker lifecycle versus 25.55 for LM11. Cold-start users should include repacking in their decision.

### Where the time goes

* The existing unit-scale XDNN product accepts three adjacent 32-row panels as one 96-row matrix. [Row joining](../../compiler/v04/wide.py) preserves the FP32 product addresses and reduction order, and rejects a visible scratch maximum. The planner scores the rewritten graph before choosing a placement. The old implementation remains available.
* LM12→11 cuts prefill matrix calls from 760 to 256 and all physical tasks from 2,072 to 1,568. Weight operand bytes counted per API call fall from 18.64 GB to 6.75 GB. These counts are derived from typed rectangles. Physical HBM traffic and internal vendor tiling are unobserved.
* [Rectangle accounting](../../compiler/v04/matrix_usage.py) gives 84.14% useful plane products in prefill and just **9.375%** in decode. The decode submission has 32 physical rows for three active planes. Folding K adds unmatched products. This ratio measures useful integer products within submitted rectangles, not hardware occupancy. Reducing the width of the weight representation alone cannot remove row padding.
* The cost-aware dual path still stages 72.52 MB per prefill and 2.85 MB per decode through host buffers, with 255 waits per step. The sibling path uses 129 waits and 1.65 MB per decode. One PD needs only a tail wait but loses parallel matrix throughput. The schedule cost model estimates, rather than measures, overlap. LM5 and LM11 are close enough that a universal winner would be premature. No device P2P is attributed to these model numbers.
* Records separate launch, wait, bridge and application time. Wait includes outstanding device execution. Adding a separate estimate of device compute to it would double count. The host prepares rotary coefficients, handles weight conversion, transfers and selects greedy IDs. No CPU tensor-operator fallback was reported.

## Reproduce and compare

Run `python3 -IB tools/replay_scale13.py --self-test` to recompute counters, fractions, relative errors and timings from the public record. This cannot regenerate the reference tensors. For device execution the operator supplies the authorized [archive inputs and lease](../../examples/kl1_v04/README.md), catalog, interleaved SIMD review, encoder/stacked/wide/merge/vector and auxiliary images, model and oracle. Use [build_matrix.sh](../../backends/kl1/v04/build_matrix.sh) with the matching SDK and Rust owner. This provider uses XDNN with CL and must not be opened in SDNN-only mode. Run in a fresh, supervised exclusive window with counters, retirement and health checks. The following example assumes the matching directory layout of the archived test inputs.

```bash
python3 -B -m examples.kl1_v04.run --stage model --profile single-last --workers full \
  --steps 6 --repeat 3 --resident --reloads 1 --replay --matrix-terms 6 \
  --stacked-terms 9 --wide-terms 9 --tiled-score --row-gate vector --row-norm scalar \
  --vec simd --merge --join-rows --lane-weights interleave --simd-max-terms 536870912 \
  --simd-v2-review-sha dc34c05574ddae74785673e43369c0ac0f7efa5e64b6db32ca5d9a015cf9bce2 \
  --simd-v2 "$bundle/simd-v2" --matrix-images "$bundle/encoder" --aux-images "$bundle/aux" \
  --assets "$assets" --weights "$gguf" --reference "$fp64" --grant "$grant" \
  --native "$provider" --native-sha256 "$provider_sha" --out "$joined"
```

Omit `--join-rows` for the control and use a new output directory. Run `python3 -B -m examples.kl1_v04.check_logits "$fp64" "$control" "$joined"` on the saved outputs. The command checks the raw words and independently computes FP64 errors. A different experiment with `--rect all` needs explicit `--allow-changed-bits --limit 0.01` at comparison. The SDK, models, proprietary toolchain, archive inputs and device images are operator-supplied.

## Reuse before replacement

[Historical framework adapters](../../examples/reuse13/README.md) retain the W8A16 FC and gated MLP interface, including original batching semantics. [Math reuse](math-reuse13.md) covers the upstream Q4 packer and FlashAttention dependencies. [Communication](sse13-overlap.md) separates Direct ACKs from EDMA control traffic. The first Direct window lost continuity in a rolling log comparison. Its timing is excluded. The controller independently matched all twelve completed transfers before retiring the retained fixture. A fresh run used kernel sequence numbers. The installed driver and firmware stayed unchanged.
