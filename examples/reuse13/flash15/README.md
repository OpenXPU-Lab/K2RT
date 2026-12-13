# Two causal Transformer blocks with Community FlashAttention

This synthetic four-token classifier runs a complete two-block Transformer
with width 64, four attention heads of width 64, a width-128 feed-forward
network and a ten-logit head. Each block uses pre-normalization, Q/K/V and
output projections, the attention skip connection, a two-projection ReLU
feed-forward network and its skip connection.

The original four MIT FlashAttention images are unchanged. Each consumes
resident Q/K/V produced by the K2RT compact INT8 projection. A CL adapter
converts the projection rows to FP16 head-major storage and computes the
K/V peaks on the device. The original range kernel produces the Q peaks.
The physical key block has 32 rows, including 28 padding rows. The causal
prefixes are 1, 2, 3 and 4. A CL adapter supplies the original FP32 Flash
output to the resident output projections. The first block's residual is
the second block's input. The host reads the logits and intermediate checks
after each complete replay. [Upstream image identities and rebuild](../FLASH14.md)

The runner compares stage-by-stage waits with a single terminal wait in
ABBA order. Both schedules execute 55 launches on the same owner. The
runner requires all 40 logits to match in each base execution. An early-token perturbation must
change the final token's logits. A final-token perturbation must change
its own logits while preserving the first three rows bitwise. The runner
also checks the independent binary64 softmax for both layers, FP32/FP16
layout and maxima, ordered projections, the guard bytes and a full CPU
classifier reference.

The attention output's fixed per-channel requantization bias is calibrated
on the synthetic inputs. Every reference activation is over 0.002 away
from a half-away rounding boundary in activation units. The independent
attention tolerance is 0.0006 maximum absolute error. The subsequent INT8
codes remain stable at both error limits, so the runner requires bitwise
classification logits against the full CPU graph.

## Rebuild and replay

Build the two layout images in a disconnected KL1 build environment using
the pinned SDK archive at `/pkg/sdk.tgz`, the repository at `/src` and an
empty, writable directory at `/out`.

```sh
bash /src/examples/reuse13/flash15/build.sh
```

Build the upstream images and create the original Flash14 bundle. Add the
admitted `rows.bin` and `gather.bin` from the [Rows12 build](../../../tensor/kl1_rows12/README.md)
and `compact.bin` from the [compact INT8 build](../../../tensor/kl1_flow9/README.md). The device runner
pins all nine images and the upstream MIT notice.

```sh
python3 -B -m examples.reuse13.flash15.admit "$layout_build" "$images"
python3 -B -m unittest examples.reuse13.flash15.test_contract
```

Run the graph through the existing qualified mixed-engine provider in an
exclusive device window with current grants for the chosen owner. Use a
fresh destination for the six logits files and JSON report.

```sh
export K2RT_V04_RESIDENT_IMAGES=1 K2RT_V04_ENABLE_SDNN=1 K2RT_V04_MIXED_ENGINES=1
python3 -B -m examples.reuse13.flash15 --native "$provider" \
  --native-sha256 "$provider_sha256" --grants "$grants" --pd 0 \
  --images "$images" --out "$run"
python3 -B -m examples.reuse13.flash15.replay "$run/report.json" --outputs "$run"
```

## Deep paired projections

Two linear projections run on the same K200 owner with a resident FP32
boundary, using dimensions 2048→6144→2048. The first projection uses N
panels of 4096 and 2048. Both projections quantize each K=1024 slice
independently and add the FP32 slice outputs in order. Each synthetic
K32 weight block has two potentially nonzero positions. The compact SDNN
image still computes the full dense panels. [Paired activation path](RESIDUAL.md)

| Weights | One terminal wait | Two stage waits | Up / down with stage waits | Full relative L2 / max absolute error |
| --- | ---: | ---: | ---: | ---: |
| W8_0 | 5.264 ms | 5.308 ms | 1.613 / 3.695 ms | `9.189e-5` / `2.724e-4` |
| W4_0 | 5.231 ms | 5.276 ms | 1.612 / 3.664 ms | `1.072e-4` / `2.983e-4` |

Each weight mode uses two ABBA samples per schedule. Each run submits
12 up-projection and 23 down-projection launches, with zero transfers
inside the timed intervals. A stage-wait sample sums separate up and down
submission-and-completion intervals. Across the four runs in each mode,
the controller counted 140 PD0 dispatches and zero on PD1.

All 16 retrieved FP32 tensors matched the ordered slice reference byte
for byte. The up projection, down projection on the actual hidden
values, and full chain also satisfied the `0.001` relative-L2 gate
against Float64. Maximum absolute error is reported as a measurement.
[Device record](../../../docs/research/deep15.json)

```sh
python3 -B -m examples.reuse13.flash15.deep_replay docs/research/deep15.json
python3 -B -m unittest compiler.v04.test_paired_tiles15
```

With retained readbacks, add `--outputs 16 "$w8_run" --outputs 18 "$w4_run"`
to the replay command. Each directory contains `hidden-0.f32` through
`hidden-3.f32` and `output-0.f32` through `output-3.f32`. To run on the
device, use the same qualified mixed-engine provider and paired image
directory described above. [Device runner](deep_run.py)
