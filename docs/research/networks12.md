# Whole-graph performance on one K200

The largest end-to-end gains came from executing more independent work per projection and overlapping whole graphs. Equal-work comparisons isolate how much each change contributed. [Raw timing, counters and hashes](networks12.json) · [Replay](../../tools/replay_networks12.py) · [Local reproduction](../../examples/networks12/README.md)

## Same workload, two execution lanes

Each lane holds one complete graph with its own constants, scratch, input, outputs and status. The comparison keeps the two allocations and their interleaving fixed. **Paired** issues both graphs on the same stream per domain. **Twin** issues them on two explicit streams per domain. Both use both domains. Only the final waits precede readback. Memory below is the allocated fast workspace per domain, including guards. It excludes provider allocations such as code.

| Trained graph | Images per lane | Useful / physical per run | Paired images/s | Twin images/s | Change | Twin wave p50 / p95 µs | Workspace B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vision CNN | 2 | 1,797 / 1,800 | 7,861 | 9,660 | +22.9% | 825 / 835 | 207,360 |
| One encoder block | 4 | 1,797 / 1,808 | 15,836 | 16,979 | +7.2% | 930 / 980 | 232,576 |
| Two encoder blocks | 4 | 1,797 / 1,808 | 9,551 | 10,326 | +8.1% | 1,537 / 1,560 | 282,240 |

Figures pool two opposite policy orders, `stack12lane` and `stack12rln`, native provider `a1f3f8f2…`. Throughput divides all useful images by summed wall time. Percentiles pool complete wave durations with the first wave included. Each vision wave covers eight images, each encoder wave sixteen. The final incomplete wave repeats the last input. The device computes these extra rows and the harness checks them. They receive no throughput credit. For the two-block case each twin run issued 9,492 kernels and waited 452 times, compared with 226 waits for paired.

A single graph per domain at the same batch per lane delivered 7,651 / 15,586 / 9,410 images/s respectively, with half the fast memory, and p50 wave times of 520 / 512 / 847 µs. **Choose according to queue depth and delay budget.** Two streams are useful for throughput but increase time to the first result relative to a single smaller wave.

The measured boundary starts with logical FP32 input rows in host memory, after deterministic image preprocessing. It includes row packing and interleaving, uploads, native graph submission, device work, fences, output and status downloads, status checks, finite checks and logical result assembly. Independent CPU evaluation, data loading, guard reads, calibration and session creation are separate. In the forward twin run, graph preparation took approximately 5.2 / 7.0 / 11.9 ms and opening and staging took 10.0 / 10.7 / 15.0 ms. These measurements describe small image networks. No language generation or large-context performance follows from them.

## Numerical and placement controls

The [three networks](../../examples/networks12/README.md) were trained separately on the official training split. All 1,797 test images use 10 classifier logits. Each matrix consumes signed A8 codes and GGML Q8_0 with the input scale folded into the FP16 block coefficient. FP32 residuals and row status travel through device buffers. Attention uses online tiled normalization and an approximate exponential. A dense binary64 softmax and independently reconstructed quantized projections form the CPU reference. Device and reference **final logits** were byte-identical for every accepted graph run. This does not promise bitwise identity of every attention intermediate or equality to the unquantized models.

| Graph | Device and quantized CPU correct | Unquantized CPU correct |
|---|---:|---:|
| Vision | 1745 | 1748 |
| One encoder block | 1653 | 1650 |
| Two encoder blocks | 1726 | 1728 |

The 17 windows contain 217 accepted cases, including 118 full test passes, 229,151 useful inputs with repetition, 229,620 physical inputs and 2,210,864 launches. Each device result and metric file was retrieved and rehashed. Records preserve the provider, source and image identities per window. Three native builds were used during development. The matched comparisons below use one build each. The v0.6 source did not run these same full graphs. There is no version-to-version speedup claim.

* **Residency and synchronization.** In the two-block, batch-one control, interleaving two domains with terminal fences delivered 2,585 images/s. Serial domain completion delivered 1,403 and per-command fences 1,024. The top-level intermediate graph never left its domain. Host transfers cover inputs and result/status only. These independent graphs require no peer copies.
* **Storage.** In that same control, reusing nonoverlapping temporaries reduced fast workspace from 266,048 to 91,840 B per domain. Throughput changed from 2,583 to 2,585 images/s. Matching offsets in an ordinary HBM allocation delivered 2,516 images/s. Cropping at the device reduced total readback from 10,496 to 2,432 B per wave at 2,572 versus 2,585 images/s. These results pool `stack12a/b`, 256 useful images per case per order. Only the transfer padding is removed. The SDNN panel still computes physical columns.
* **Attention.** The matched `stack12sweep/back` comparison changed one lowering choice at a time. At four sequences per domain the two-block graph delivered 8,769 images/s using grouped attention, 9,431 distributing rows across clusters and 9,333 directly encoding signed A8 in local memory. The last variant removes the FP32 edge and two launches per graph, but writes more status and assigns two rows to one worker. Its readback grew from 9,600 to 15,744 B per wave. At batch one the corresponding rates were 2,598 / 2,583 / 2,636. A shorter kernel list alone does not predict the best plan.
* **Measured selection.** `stack12cal` evaluated complete waves over 512 inputs. `stack12auto` selected among these plans using their observed times and physical footprints, then ran the full test split. At 1 MiB per domain the selector chose twin, yielding 9,632 / 16,905 / 10,340 images/s. At 150,000 B it selected a single lane per domain, yielding 7,684 / 15,211 / 9,422. These controls exercise the policy on the same machine. Calibration and evaluation inputs overlap.

## Independent-engine experiment

[Instrumented study](../../backends/kl1/v04/study_pair.c) · [Harness](../../examples/networks12/overlap.py) · [Per-round data](overlap12.json) · [Recompute](../../tools/replay_overlap12.py)

A signed 8-bit matrix product with M=8, K=256 and a 32×128 FP32 residual, RMS, ReLU and A8 encoding run on disjoint allocations. SDNN and CL kernels both perform device transfers. For each mode and domain, twelve samples alternate forward and reverse order. Each sample covers 32 repetitions from first submission through explicit completion. The following numbers are medians in microseconds per repetition. Registration, stream creation, validation reads and destruction are outside this interval.

| PD | N | SDNN alone | CL alone | Same stream | Separate streams |
|---|---:|---:|---:|---:|---:|
| 0 | 128 | 8.16 | 160.12 | 168.74 | 161.03 |
| 0 | 1024 | 20.81 | 160.53 | 181.09 | 161.02 |
| 0 | 4096 | 60.78 | 160.23 | 220.84 | 161.21 |
| 1 | 128 | 8.06 | 160.09 | 168.68 | 161.07 |
| 1 | 1024 | 20.57 | 160.95 | 180.46 | 161.03 |
| 1 | 4096 | 60.40 | 160.99 | 220.26 | 161.14 |

The joint critical interval approaches the longer isolated time, with matching queue totals and checked outputs. This supports overlap of independent work involving both engines. It cannot resolve individual DMA, SIMD or MAC duty cycles. No simultaneous utilization percentage is inferred. The study provider is a separate build. The paired and twin graph measurements use the regular provider.

## What remains expensive

The twin two-block wave sends 65,536 B and returns 19,200 B including status. The host spent 64.4% of the measured interval in waits, 13.9% in launches and 7.5% in upload and download calls. Wait time includes outstanding device work. These host intervals cannot be subtracted as independent hardware stalls. Padded N128 projections, row math, full status traffic and duplicated constants still consume resources. A useful next measurement would pair narrower panels and device status reduction with the same full-output check. [Mixed Q4/Q8 results](residual12.md) · [Transfer completion](latency12.md)
