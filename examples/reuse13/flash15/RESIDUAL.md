# Paired INT8 activation rows for block-scaled projections

The paired path selects one power-of-two scale per FP32 input row.
The first signed INT8 row stores the rounded normalized activation.
The second stores its residual at 1/128 of the first row's scale.
The existing compact SDNN image evaluates both rows against the same W4
or W8 blocks and original K32 weight scales. The output adapter combines
adjacent FP32 rows and applies the activation scale before the next stage.

The host-known route calls the existing packed graph planner and keeps both
rows together when it splits an activation tile. The resident route accepts
a device FP32 view with an explicit row stride. Its CL layout kernel writes
the compact rows and per-token scale for one native projection. The outgoing
FP32 view remains on the same owner. The paired tile uses two physical rows
per token and fits up to 64 physical row-groups. Supported K is a multiple
of 32 up to 1,024. Physical N is a multiple of 128 up to 4,096. Wider
matrices may use multiple output panels. The per-row power-of-two exponent
must be between −80 and 64.

## Original Flash15 fixture

The comparison replaces only the four post-attention projection
quantizers in the original uncalibrated two-block model. A float64 dot
reference uses the same W4 or W8 block scales and unrounded FP32 input.
The W4 version derives its four output-projection weights by clamping the
original integer weights to the W4 range and keeping the block scales.
Other model weights use the original W8 representation.

On the early-token CPU fixture, adding `1e-7` to both layers'
attention outputs changed 39 of 40 logits with the original W8 A8 path
and 38 with the W4 A8 path. The paired path preserved all 40 in both cases.
The four projection relative L2 errors fell from approximately 0.0084–0.0102
to 0.000059–0.000082. The W8 paired classifier matched the unquantized
projection reference bitwise. W4 differed at 20 logits with a maximum
absolute error of 0.013671875. Perturbations of ±0.0006 can still affect
later layers' other quantizers.

## K200 results

Each weight mode ran on PD0 with the uncalibrated early-token input. The
single-row and paired routes alternated in ABBA order. An offline replay
checked the eight retrieved 40-logit outputs and matched all eight to the
controller digests. Both repetitions matched bitwise within each route.
[Sanitized device record](../../../docs/research/flash15-residual.json)

| Weights in the four output projections | A8 median | Paired median | Reduction by order | Paired error versus its CPU graph |
| --- | ---: | ---: | ---: | --- |
| W8 | 2.683 ms | 2.407 ms | 10.22% / 10.31% | Bitwise across 40 logits |
| W4 | 2.666 ms | 2.395 ms | 10.19% / 10.09% | Relative L2 0.01700, maximum absolute error 0.07227, 28 differing logits |

Each mode retired 228 launches on PD0 and zero on PD1. All four runs in
each comparison completed with one terminal wait and zero transfers in
the timed prepared-graph interval. The W8 A8 control reproduced the
original maximum error of 0.083984375 and relative L2 of 0.02482746
against its CPU graph. The W4 A8 control had maximum error 0.087890625
and relative L2 0.030525. Both paired routes met the original 0.03
relative-L2 and 0.08 maximum-error limits against their respective CPU
graphs. [Original failure and calibrated Flash15 results](../../../docs/research/flash15.md)

Across the four replaced device projections, relative L2 against float64
fell from 0.00935–0.0100 with A8 to `5.95e-5`–`8.10e-5` with paired
activations. Recorded input digests match across the two routes and
weight formats for both first-layer projections. The second layer takes
the result of the selected first-layer route, so those later projection
errors use each route's own input. Only the final logits were saved
for offline byte replay. Intermediate projection, layout and attention
checks ran in the device runner.

Against the CPU graph that keeps the four output projections unquantized,
the paired W8 output also matched bitwise. The paired W4 output differed
in 29 logits with maximum absolute error 0.07421875. This comparison
uses the same W4 weights in both runs and preserves the model's other
activation quantizers.

```sh
python3 -B -m examples.reuse13.flash15.residual_probe --mode 16 --input early
python3 -B -m examples.reuse13.flash15.residual_probe --mode 18 --input early
python3 -B -m unittest examples.reuse13.flash15.test_residual_contract
python3 -B -m examples.reuse13.flash15.residual_replay docs/research/flash15-residual.json
```

For an independent check of retained raw files, append
`--outputs 16 "$w8_run" --outputs 18 "$w4_run"` to the replay command.
Each directory contains four files named `logits-0.f32` through
`logits-3.f32`.

Use the same disconnected build environment and inputs as the Flash15
layout build. Produce the paired pack and merge images in a fresh output
directory, then admit both builds. Add the two images to the original
nine-image Flash15 bundle.

```sh
bash /src/examples/reuse13/flash15/build_residual.sh
python3 -B -m examples.reuse13.flash15.residual_admit "$paired_build" --out "$images"
```

The qualified device owner and live grants supply the existing mixed-engine
provider. The runner prepares both full graphs, then compares them in ABBA
order on the same token input. The A8 graph submits 55 launches. The paired
graph submits 59. Each times a single terminal wait. After timing, the
runner verifies the device-generated compact bytes, SDNN partial results,
the FP32 merge and the classifier output.

```sh
export K2RT_V04_RESIDENT_IMAGES=1 K2RT_V04_ENABLE_SDNN=1 K2RT_V04_MIXED_ENGINES=1
python3 -B -m examples.reuse13.flash15.residual_run --native "$provider" \
  --native-sha256 "$provider_sha256" --grants "$grants" --pd 0 \
  --images "$images" --mode 16 --input early --out "$run"
```
