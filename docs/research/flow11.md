# Resident dataflow on a K200

Two complete matrix layers of a trained digit classifier now run with a device-side encoding between them. The same compiler handles two- and three-layer mixed-bit graphs, independent terminal readers and automatic distribution across two processing domains (PDs). Layer outputs remain on the producing PD. The measured program boundary starts with signed input codes and ends with the logical FP32 result. An external application still supplies those codes and interprets the scores.

[Run the example](../../examples/dataflow/README.md) · [Raw samples](flow11.json) · [Checks and comparison](../../tools/compare_flow11.py) · [Architecture](../architecture.md)

## Matched request measurements

All times below are microseconds. The host-edge arm runs both matrix programs on KL1 under the public v0.5.0-rc.1 Rust owner and native provider. Between them it downloads the physical FP32 product, calls an optimized C encoder and uploads the new codes. The resident arm uses the mixed-engine provider, a CL bridge, and exact shared-scale accumulation where the operand proof succeeds. This is a whole-system comparison. Individual effects need separate controls.

The harness, planner entry, host packing, input and output bytes, weights, shifts, request counts and XRE are matched. Each warm sample includes **input packing, upload, submission, device work, waits, readback, status checks and logical result assembly**. Setup, fixture loading, weight preparation, reference comparison, inspection of intermediate tensors and release are outside that interval. The two native stacks ran in separate processes on the same card. The host controls ran before the last proof optimization, so changes in machine load can affect the comparison.

| Graph | Host edge | Resident | Resident p95 | Resident process medians | H2D / D2H bytes |
| --- | ---: | ---: | ---: | --- | ---: |
| digits8 | 121.37 | 106.81 | 120.93 | 106.8 / 106.8 | 1,280 / 4,224 |
| digits32 | 155.17 | 183.60 | 190.36 | 184.1 / 182.4 | 2,048 / 16,512 |
| digits64 | 372.91 | 234.16 | 251.75 | 233.9 / 234.5 | 4,096 / 33,024 |
| mix-small | 201.75 | 109.70 | 133.71 | 98.2 / 110.0 | 1,280 / 8,320 |
| mix-three | 204.09 | 189.14 | 213.21 | 165.5 / 190.6 | 1,408 / 17,216 |
| mix-wide | 395.59 | 230.18 | 257.75 | 201.8 / 231.2 | 4,992 / 34,816 |
| dynamic-small | — | 113.46 | 147.72 | 110.7 / 118.1 | 1,280 / 5,440 |
| dynamic-three | — | 215.39 | 231.39 | 216.6 / 212.2 | 1,408 / 17,152 |
| dynamic-wide | — | 254.22 | 285.31 | 245.7 / 277.5 | 9,984 / 32,896 |

Run `python3 -IB tools/compare_flow11.py --table`. The inputs are windows `flow11past2` and `flow11past3` for the control, `flow11compilea` and `flow11compileb` for the resident arm. The resident processes visit the workload list in opposite order. Drop only the first request in each process, pool the remaining requests, take the median and nearest-rank p95. There are 30 warm samples per synthetic shape or digits8, 226 for digits32 and 114 for digits64 in each arm. The JSON output without `--table` also reports each process, the initial requests, setup and runtime counters. These are descriptive observations on one card. In particular, the two host-edge digits32 medians were 229.2 and 154.7 µs, and the two mix-three medians were 202.2 and 318.1 µs. The small pooled differences are not a stable ranking.

### Real application and placement

Optdigits uses 64 inputs, a 64-column hidden product, a fixed shift of four and ten output scores. Both full passes per process reproduced **all 17,970 logical FP32 scores per pass** on the 1,797 held-out examples. Host evaluation classified 1,623 correctly. Batches of 32 use 57 requests with 27 padded rows in the last batch. Batches of 64 use 29 requests with 59 padded rows in the last batch. The eight-row diagnostic covers only the first 16 examples. No training or dataset parsing is timed. [Dataset and training contract](../../examples/digits/README.md)

At 64 rows the compiler chose two 32-row streams. Each uploaded its input, issued SDNN → CL → SDNN, waited once and returned physical scores and an encoding status. The resident route reduced explicit transfers from 8,192 / 65,536 B to 4,096 / 33,024 B per request. Only 2,560 B of the latter are logical scores. Padding at the N128 device boundary remains expensive. The separate control needed four waits in total.

At 32 rows the main comparison regressed. The provider's mean wait time grew from about 40 to 93 µs despite a reduction in transfers. A later placement sweep in `flow11place` measured 131–133 µs for a single PD using automatic placement and 162–164 µs after forcing a row split. Waiting decreased with two PDs while uploads and downloads took longer. Equal-offset HBM gave about 140 µs. Separate HBM allocations gave 140 and 184 µs. The run-to-run variation rules out a claim that placement alone explains the regression.

### Compiler and execution costs

- Both control and resident arms kept weights on the device. An A8W8 to A8W4 graph with M2 and widths 1024 → 1024 → 4096 used 3,824,512 B of scheduled allocations in the resident arm, down from 4,139,776 B. The split dynamic graph used 7,673,088 B across both PDs because weights were replicated. These figures include storage guards and workspace padding. Process code, provider internals and device page rounding are outside the allocation totals.
- On mix-wide, warm H2D + D2H traffic fell from 50,944 to 39,808 B and mean provider wait from 232 to 110 µs. A separate ordered vs shared control in `flow11opt` measured 309 vs 220 µs after packing. Only columns with compatible coefficients and proved integer bounds qualify. [Proof and the nonuniform counterexample](reduce11.md)
- Preparation includes compilation of the request plan, exactness checks, owner open, placement, image binding and graph setup. It excludes converting raw fixture weights to packed form. Checking repeated coefficients per column before scanning the packed masses reduced mix-wide preparation from 175.84 / 176.56 ms to 44.40 / 44.09 ms. Every selected program, physical argument, allocation size and output stayed the same. The host-edge setup was about 9.5 ms. Short sessions may still lose overall.
- Dynamic-wide uses a distinct numerical contract with row-dependent exponents, A4W4 in the second product and a device SIMD restore. The first one-PD version took 789 µs after input packing. The parallel variant reduced the single-PD result to 339 µs and its two-PD result to 280 µs. It increased source reads for the M2/K1024 encoding from 8 to 64 KiB. The final mixed plan includes a signed maximum reduction, integer rounding and a split for the wide dynamic edge. Its pooled request time excluding input packing was 234 µs. These graphs have no v0.5 dynamic control.
- [Two independent consumers](fanout11.md) share one immutable activation and row descriptor per tile. This removed an encoding command per active PD without adding waits. [Transfer controls](transport.md) show why this planner prefers owner-local dependencies over small inter-PD messages.

## What still limits the result

For the captured A4W4 projection, logical weights and K32 scales occupy 4,718,592 B. Dividing by the measured dual-domain 64.332 µs gives **73.35 GB/s**, up from **38.04 GB/s** at 124.034 µs. This is approximately 25% of the separate 288 GB/s dual-read reference. The ratio includes unpack, MAC, per-block scaling, reduction, issue and synchronization. It cannot identify physical bus utilization. No controller counter in this experiment isolates those components. The full graphs add activation production, output padding, replication and host-visible completion. The [exact reduction study](reduce11.md) explains why a single scale cannot represent the captured weights in four bits.

The [FlashAttention and community comparison](dataflow.md) motivated reusing tiles and tracking dependencies. This release measures ordered execution across engines. Online softmax, paged KV state, independent-engine overlap, a full transformer and arbitrary framework graphs are outside these results.

## Exceptions and evidence

A development dynamic encoder could form an out-of-range C++ shift for a negative value discarded by ReLU. Linked replay with a positive subnormal and a large negative in one row exposed it. The earlier `f61c174b…` cases are marked development. The corrected `db7e76e7…` program passed the device boundary case, independent linked replay and both final runs. The source pin stopped an intervening launch while the program was being rebuilt. An earlier deployment missed a Python dependency, leading to a failed worker with zero launches after one successful worker. That incomplete window does not contribute to the performance table.

A separate attempted fast path grouped reads during the fixed encoder's status scan. The first candidate submission exceeded the [SSE code-size bound](cl-limit.md) on PD0. XRE reported error 802. No timing or numerical result for the grouped-read kernel was obtained. The controller stopped the window and the program was retired. A normal reboot after idle and service checks restored the card and both pre-existing listeners. No firmware or driver changes were made.

The provider now checks the aligned image size before registration. The timing table above predates that additional bind-time check. With the release provider, windows `flow11return` and `flow11replay` reran the accepted programs on the recovered card. The same nine logical results, plans and transfer contracts passed. The two additional synchronization controls and nine graph runs account for 988 PD0 and 238 PD1 tasks. Both domains had zero outstanding HBM pages at the end. The public evidence separates the two boots.

All figures describe one K200, XRE 4.33.0 and the selected admitted images. The public archives contain hashes and measured observations. The restricted SDK, linked binaries, grants, raw machine records and private model inputs stay outside the repository.
