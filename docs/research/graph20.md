# KL1 resident projections and placement

The [frozen research inputs](hpc-dense.md) are from 9116266. We independently checked the linked images and compared the resulting plans on a two-domain K200. Public replay checks the [per-request observations](graph20.json), the [original control](shared17.json) and the measured implementation choices. Raw model data, SDK libraries, linked binaries and machine logs stay outside this repository.

## Whole-graph comparison

One resident owner runs the same Q8_0 42-layer workload with 28 input IDs, a complete 130,560-way output and natural greedy continuation. A generates six IDs (five steps after prefill). B uses a permutation of the same prompt IDs with an independent FP64 continuation, four IDs total. Each row uses three requests per input, median wall time in ms. A and B have different lengths. Compare within a column. The controls were rerun on the same stack. Each arm runs in its own process, so these are short, blocked measurements without a claim of significance for small differences.

| Route | A prefill | A decode, 5 steps | A request | B request | A decode tok/s |
|---|---:|---:|---:|---:|---:|
| ctrl · T2 and Stream16 | 2371.28 | 750.21 | 3120.92 | 2817.85 | 6.67 |
| m28 · change multirow only | 533.58 | 725.16 | 1258.90 | — | 6.90 |
| m1 · change single rows and output | 2363.29 | 632.94 | 3002.29 | — | 7.90 |
| auto · both products | 537.88 | 648.61 | 1186.70 | 903.35 | 7.71 |
| bridge · auto and batched panel return | 495.78 | 642.96 | 1139.04 | 880.89 | 7.78 |
| local · keep narrow panels local | 496.59 | 622.00 | 1116.29 | 868.71 | 8.04 |
| fast · auto and parallel encoding | 537.38 | 360.68 | 898.26 | 740.68 | 13.86 |
| stream · bridge and parallel encoding | 495.35 | 358.41 | 853.99 | 694.27 | 13.95 |
| quick · local and parallel encoding | 493.47 | 335.59 | 829.27 | 694.21 | 14.90 |

Resident wall time includes input preparation, transfers, launches, waits, device status validation, logits retrieval and greedy choice. It excludes initial compilation, binding, weight upload, separate oracle checks and diagnostics. TTFT on A fell from 2371.31 to 493.50 ms. B's last two schedules differ by less than 0.1 ms. B is a second short input on the same graph. It does not establish long-context, batch scaling or live serving speed.

Every measured call passed FP64 top-1, ordered top-five and relative L2 ≤ 0.001 (worst A 0.0007663, B 0.0009319). All 246 full FP32 output vectors matched the corresponding three-digit W17 control or its same-session replay bit for bit. The contract retains FP16 K32 scales, three signed activation digits in multirow projections and two for single rows, with the original ordered FP32 reductions. No operator CPU fallback. This graph still uses the original contiguous attention. [Paged attention](attention20.md) has its own ABI and numerical tests.

## Integration and costs

* The compiler registry compares a 28-row pack, SDNN scale-add and CL finish against seven **estimated** four-row T2 windows. The actual whole-graph control is measured separately. The calibrated contiguous (N,K) set is (512,2048), (2048,2048), (6144,2048) and (2048,6144). The M1 product uses the same resident W8 and scale planes. A wide 65,280-column shard uses a grouped 65,024 and a 256-column residual with one activation pack. The isolated single-product control in [M1 costs](hpc-m1-grouped.json) differs from the graph's original 16-panel head.
* [Framework lowering](../../compiler/platform/projection20.py) takes typed prepared panels. It checks the optional exact encoder, counts actual encodings after reuse, and can recompile for the guarded data and image budget. The lower-level CLI checks its chosen plan and fails closed on overflow. Budget units are logical bytes per domain. Leave room for page rounding and SDK allocations. A sampled aggregate HBM peak increased from 2.706 to 2.732 GB. The final projection payload including guards uses 2,389,835,264 B shared by both phases. Initial uploads include workspace initialization. No second prefill weight representation is allocated.
* The narrow-panel path uses an admitted one-term strided copy and no additions. It replaces many small host-staged returns. Reassigning narrow work also allows 42 activation reuses per decode step. Wide operations and the wide output still span both domains. Logical host-staged copy volume per prefill/step dropped from 50,846,720/2,075,648 to 38,804,480/1,645,568 B, counted once per transfer. No Direct P2P speedup is claimed.
* Launches per prefill/step went from 7554/1002 to 1310/932, waits from 255 to 129. On A the final median decode step spends about 61.01 ms inside completion calls, 2.16 ms in launch calls and 2.67 ms in the transfer calls. Completion includes outstanding device work. Separating memory, arithmetic and idle time requires device counters. The isolated encoder gain translated into a larger decode improvement than the grouped product alone.
* [Whole-graph selection](../../compiler/platform/resident20.py) ranks admitted command prefixes with the same stack, precision, semantic identity and footprint. Replay prices B exclusively from A's ready timestamps. Under logical limits of (3 GiB,1 GiB), (1970 MB,770 MB) and (1952 MB,752 MB) it selects quick, stream and ctrl respectively among the seven shared arms. This is a retrospective planning check. Placement flags remain explicit in the device runner. No automatic discovery of unmeasured schedules is claimed.

## Reproduce

From the checkout, use the [host dependencies](../../requirements-host.txt).

~~~sh
python3 -B -m unittest compiler.v04.test_policy20 compiler.v04.test_encode20 compiler.platform.test_resident20
python3 -IB tools/replay_graph20.py
python3 -B -m examples.hpc.attention20_replay docs/research/attention20.json
~~~

With original FP64 and captured tensor directories, repeat `--raw ARM REFERENCE OUTPUT` for control and candidate in the same replay command. The public ledger alone cannot regenerate private logits.

For device preflight start with [the W17 three-digit command](shared17.md). Keep its reviewed T2 and Stream16 catalogs. Build each new image with a separate empty output mount and the approved XTDK package as specified by its script. Validate both builds and image pins before use. Assemble the following paths relative to `$GRAPH20`.

| Path | Source under tensor/ |
|---|---|
| m28/pack.bin | kl1_hpc_dense/build_pack28.sh |
| m28/product.bin | kl1_hpc_dense/build_scaleadd.sh |
| m28/finish.bin | kl1_hpc_dense/build.sh |
| m1/product.bin | kl1_hpc_m1_grouped/build_gather.sh |
| encode/pack.bin | kl1_hpc_exact/build.sh |

Append the following options to the three-digit preflight for quick. `$ENCODER` is the independent matrix catalog with review.json and final-a/sum.bin and sum.elf. It is distinct from the single-row encoder.

~~~sh
--graph20-mode auto --graph20-images "$GRAPH20" --graph20-fast-pack \
--graph20-panel-gather "$ENCODER" --min-peer-bytes 2097152
~~~

Omit the threshold for stream. Omit both panel options for fast. Drop the fast-pack flag to test local, bridge or auto with original encodings. Without panel or encoder changes, substitute control, m28 or m1 for auto to isolate each product. Use a fresh grant, independent controller locks, health checks and post-run queue/owner verification for actual execution. The host tests do not authorize device work.
