# Stream16 paired K32 projection

The CL pack kernel reads each 1,024-element FP32 slice once. It uses
the paired INT8 encoder's per-slice power-of-two scale, and stores
one status record per slice. The SDNN kernel loads the full compact
activation once per cluster and shuffles it into L1D before processing
the output tiles.

Each pipeline stage owns the same engine as in the compact K32 image.
The weight path uses two 32 KiB slots. A pipeline work item handles
32 outputs in a cluster and 1,024 activation channels. The hardware
MAC performs the original INT8 or INT4 products in K32 order. EW applies
the original FP16 block scales and accumulates their FP32 products in
ascending K32 order. It then combines the paired activation rows and
adds each slice to the column tile's FP32 accumulator. RS and DMAOUT
write only the completed tile.

At K=6,144, the reshuffled activation uses 192 KiB per cluster. The
linked instruction replay checks the exercised GM and SRAM offsets,
engine locks and barriers for all eight roles and four clusters.
[Historical SDNN addressing observations](../../docs/research/hardware.md)

The device interface accepts one FP32 input row, K in whole
1,024-element slices up to 6,144, and a physical N in multiples of
128 up to 65,536. The admission command exercises K and N equal to
2,048 and 6,144 in W8_0 and W4_0 combinations. The output view has the
same FP32 element order as the sliced path. The owner must check every
pack status word before accepting the result.

## Offline build and replay

In the disconnected KL1 build environment, mount the repository at
`/src`, the pinned SDK archive at `/pkg/sdk.tgz` and a fresh writable
build directory at `/out`.

```sh
bash /src/tensor/kl1_stream16/build.sh
python3 -B -m tensor.kl1_stream16.proof "$build"
python3 -B -m unittest compiler.v04.test_stream16
```

The paired component runner compares the existing sliced graph and
stream16 in ABBA order and checks each result against the ordered slice
reference and direct Float64. The fixtures cover the full physical matrix
shapes with deterministic synthetic weights. Each K32 block has two
potentially nonzero code positions. Both paths execute dense SDNN
products. [Device runner](../../examples/reuse13/stream16_run.py)

## Reproduce the comparisons

Run this from the repository root with Python 3.10 or later. The replay
generates both CPU references and verifies every component output digest,
the four recorded timings, and the submission and wait counts.

```sh
python3 -B -m examples.reuse13.stream16_replay
```

The component runs cover W8_0 and W4_0 and K/N of 2,048 or 6,144 on
both domains. All four arms match the ordered paired FP32 oracle for
each case. The largest shape uses 40 submissions per sliced arm and
two per stream arm. Across both domains its sliced medians are
5.366–5.384 ms and its stream medians are 1.672–1.690 ms. Timed arms
include a single completion wait. Upload, readback and guard checks
are outside the component timing interval.

The expanded model's physical panel widths of 512, 3,840 and 4,096
also ran in W8_0 at K=2,048. The fused path was faster in both orders
on each domain, with case medians of 0.463–0.729 ms versus 1.027–1.296 ms.

Each MiniCPM5-2B Q8_0 request used one fixed 28-token prefill and five
single-token decode calls. Each call returned one complete 130,560-word
vocabulary row. Both scopes matched all 783,360 FP32 words against their
respective sliced paired controls. The Float64 top-1 and ordered top
five matched at all six calls in each scope. The controls ran in
separate windows with the same fixed inputs and provider binary.

| Scope | Replaced projections per decode | Median submit and wait, sliced → stream | Median application, sliced → stream | Worst Float64 relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Default | 210 | 423.912 → 259.942 ms | 427.375 → 260.835 ms | 0.000606 |
| All panels | 254 | 352.893 → 150.733 ms | 355.808 → 151.513 ms | 0.000744 |

Both scopes retain the 718-launch prefill and use two owners with
explicit host staging and 255 waits per call. The expanded run's
prefill took 3.366 s with stream16 and 3.367 s with sliced paired.
[Component and model ledger](../../examples/reuse13/stream16_evidence.json)

The first model bundle exited during a host import before either domain
issued a task. Its retry added the missing Python contract modules and
checked the imports from the staged files. The device image digests
were unchanged.

```sh
python3 -B -m examples.reuse13.stream16_replay \
  --model-readback all "$float64_reference" "$sliced_output" "$stream_output"
```

Each output directory contains the six `model-00-*.npz` archives. The
Float64 directory contains the pinned `run.json` and `call-*.npz` files.
Use `default` with the matching directories for the narrower scope.
With those files the replay compares every original FP32 word and
recomputes the FP64 errors and ranks. Without them it checks the
published model ledger's arithmetic and relationships between digests.
The public ledger contains counts, timings and digests.

To also check a component's four retained FP32 readbacks, pass
`--component-readback 0 16 2048 2048 "$component_output"`. The arguments
identify the domain, weight mode, K, N and output directory.

## Reuse one activation encoding

Add `--stream16-reuse` to the model runner with `--stream16` and
`--paired-images`. Consecutive projections on the same owner can read
one encoding if their input view and K32 group count match. Explicit
waits, copies and other operations end the reuse scope. Each executed
packer retains its own status until step completion. All products are
submitted in their original order.

The expanded plan with this flag removes 15 pack launches per owner
per decode call and keeps all 284 product launches. The status
readback is 75,776 bytes per decode call. The device run matched all
783,360 FP32 words against stream16 with reuse disabled. The median
decode submit and wait was 150.733 ms without reuse and 144.439 ms
with reuse. The respective application medians were 151.513 ms and
145.194 ms. The two runs used the same images and native provider.

```sh
python3 -B -m examples.kl1_v04.check_logits \
  "$float64_reference" "$stream_output" "$reuse_output"
```

The main replay accepts the same captures as
`--model-readback reuse "$float64_reference" "$stream_output" "$reuse_output"`.

## Select a measured route

The public selector registers `sliced`, `stream` and `reuse` as offers
for the same full fixed-trajectory request. It uses the recorded whole
request wall time after the model is resident, including all six model
calls, their waits and result materialization. Each recipe has one
measured request from a separate device window. The selection keys on
these observations and the dual-domain memory budget. Weight staging
and session startup are outside the objective.

```sh
python3 -B -m examples.reuse13.stream16_portfolio \
  --budget-bytes 4000000000 2000000000
```

The selection includes the recipe's flags and the six ordered command
digests. Use the corresponding image directory with `--paired-images`.
To verify the model runner's `--preflight` JSON, append
`--preflight "$plan_json"`. To verify a retained run journal, append
`--journal "$output/events.jsonl"`. Repeat `--recipe` to limit the
choices or select an individual control. The journal check compares
the runner's command, image and allocation digests and checks the
reported dispatch and owner retirement. The raw-readback replay
independently checks the numerical result. These fixed-input samples
cover one model, provider stack and measured device configuration.

## Independent greedy generation

The sliced and reuse recipes each ran three natural greedy requests after loading weights.
Each request used the same 28-token prompt, produced one token in
prefill, and generated five more through decode. All 2,350,080 FP32
logit words matched between sliced and reuse. The selected IDs matched
the Float64 trajectory at every call. All 18 ordered top-five results
also matched Float64 in each arm, with a maximum relative L2 of 0.000744.

| Metric | Sliced | Stream16 with reuse |
| --- | ---: | ---: |
| Decode application time for 15 committed tokens | 5.293 s | 2.181 s |
| Decode throughput | 2.834 tok/s | 6.876 tok/s |
| Request wall time for 18 committed tokens | 15.394 s | 12.287 s |
| Whole-request throughput | 1.169 tok/s | 1.465 tok/s |
| Median time to first token | 3.368 s | 3.368 s |

Decode throughput divides the committed decode count by the sum of
decode application intervals. Whole-request throughput includes the
prefill token and divides by the sum of request wall times, excluding
session setup and weight loading. The two arms ran in separate
windows with one process per arm. The measurements describe repeated
execution of this prompt on the tested provider stack.
[Independent greedy ledger](../../examples/reuse13/stream16_greedy.json)

```sh
python3 -B -m examples.reuse13.stream16_greedy
python3 -B -m examples.reuse13.stream16_greedy \
  --readback "$float64_reference" "$sliced_output" "$reuse_output"
```
