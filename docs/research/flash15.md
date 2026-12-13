# Community FlashAttention in a two-block Transformer

The original four MIT FlashAttention images ran in both blocks of a
synthetic, four-token Transformer on K200. K2RT's device projections produce
Q, K and V. The device converts each projection to FP16 and supplies its
range to the original attention kernels. The attention results feed the
output projections, skip connections, feed-forward layers and ten-logit
classifier. The first block's output feeds the second block. Four 64-channel
heads use a physical 32-key block and causal prefixes 1, 2, 3 and 4.
[Build and run](../../examples/reuse13/flash15/README.md)

| Run order | Stage waits | One terminal wait | Reduction in submit-and-complete time |
| --- | ---: | ---: | ---: |
| Stage waits first | 3.408 ms | 2.882 ms | 15.43% |
| One wait first | 3.438 ms | 2.875 ms | 16.37% |
| Median across both orders | 3.423 ms | 2.879 ms | 15.90% |

Both schedules replay 55 launches with resident operands. The timed interval
covers native graph submission and completion. The runner observed zero
host or device transfers in that interval. The controller counted 330
dispatches on PD0 and zero on PD1 across the four comparison runs and two
causality controls. These timings measure synchronization in this graph.

All six device readback digests matched an independent CPU reconstruction
of all 40 classifier logits. The four base runs were bitwise identical.
Changing the first token changed the final row. Changing the final token
changed its own logits while preserving the first three rows bitwise.
The two attention outputs in each run also passed binary64 comparison.
The largest observed absolute attention error was `2.04635e-4`, with
relative L2 at most `4.33149e-5`. The device runner compared the intermediate
layout, range and projection bytes and checked allocation guards after every
run. An offline replay also checked all six retrieved raw logits files
byte for byte against the full CPU graph. The published result preserves
the six controller digests and device metrics.
[Device record](flash15.json)

The first attempt used the uncalibrated model. Its early-token control
stopped during the fifth replay at relative L2 `0.0248275` and maximum
absolute error `0.083984375`, above its `0.08` limit. PD0 had submitted
275 launches at that point. The final paired comparison had yet to run.
Offline, adding `1e-7` to that model's attention output changed 39 of 40
logits and reproduced a comparable error. The accepted run uses a fixed
calibrated requantization bias to give this fixture's INT8 rounding
boundaries a margin exceeding the unchanged attention tolerance. It
requires end-to-end bitwise equality. A separate provider build failed
before exercising the calibrated graph. The successful retry used the
backend source snapshot from the first attempt.

A follow-up replaced the four post-attention activation quantizers in
the uncalibrated graph with paired INT8 rows, using the same compact SDNN
projection image. [W8 and W4 device results and replay](../../examples/reuse13/flash15/RESIDUAL.md)

After these device runs, the example graph moved byte for byte to the
Flash15 example package and its callers and staging paths were updated.
Both evidence records retain the measured device image digests.
[Example graph](../../examples/reuse13/flash15/graph.py)

```sh
python3 -B -m examples.reuse13.flash15.replay docs/research/flash15.json
python3 -B -m examples.reuse13.flash15.replay "$run/report.json" --outputs "$run"
```
