# Reusing one encoded activation for two projections

Three matched K200 comparisons reduced warm request latency by **17–22%** when two terminal projections reused one encoded activation on each processing domain (PD). The two projections still ran separately, with independent per-row FP32 restoration wherever the terminal edge used dynamic scaling. Across 12 worker processes, 288 fresh requests completed with 2,400 physical launches. The worker compared both complete results against the same references on every request. [Measurements](fanout11.json)

## Matched comparisons

The workers used the same packed weights, two input arrays and FP32 reference tensors in duplicate, reuse, reuse, duplicate order. The experiment's second reader selected every other output column in reverse order from the original terminal weight matrix. It retained its own output width and buffer. Each process alternated the two inputs for 12 repetitions. One device graph call per request uploaded the activation, dispatched both projections, waited once per active PD and downloaded both results and the status records. The separate packing clock covers the host conversion of signed input codes into the physical activation layout. [Runner](../../examples/dataflow/run.py)

Each cell lists duplicate / reuse. Initial latency is the median first request across the two processes for each arm. Warm latency excludes the first repetition's two inputs from each process and takes the median across both remaining sets. All latencies are per logical request. [Recomputation](../../tools/replay_fanout11.py)

| Workload | Logical rows, input K, terminal widths | Active PDs | Initial request µs | Warm request µs | Warm pack + request µs | Launches/request |
|---|---|---:|---:|---:|---:|---:|
| `mix-small` | 8 rows, K64, N129 + N65 | 1 | 158.21 / 144.14 | 144.16 / 118.98 | 149.84 / 124.25 | 5 / 4 |
| `dynamic-three` | 4 rows, K128, N1024 + N512 | 1 | 343.35 / 288.26 | 322.74 / 260.51 | 329.71 / 266.67 | 8 / 7 |
| `dynamic-wide` | 2 rows, K1024, N4096 + N2048 | 2 | 492.94 / 402.24 | 457.55 / 357.09 | 476.49 / 375.51 | 14 / 12 |

Reuse removed one encoding launch per active row tile while preserving every matrix and restore launch. The first two cases ran one tile on one PD. The wide case placed one row on each PD. Terminal physical widths were 256 + 128, 1024 + 512 and 4096 + 2048, respectively. D2H traffic per request fell from 12,544 to 12,416 bytes, 25,856 to 25,344 bytes and 49,408 to 49,280 bytes as status records were removed. H2D traffic and wait counts were unchanged. The wide case retained two FP32 restore launches per PD, one for each reader. The measured per-process setup times were 8.68 / 8.58 ms, 27.13 / 27.33 ms and 246.84 / 246.36 ms in the same order. [Measurements](fanout11.json)

The archive reconciles the controller's full-output hashes with independent CPU calculations of the primary projection and the reindexed peer weights for each input. The public JSON retains those hashes, observed command shapes, per-PD queue deltas, transfer counters and the original sample pairs. [Recomputation](../../tools/replay_fanout11.py)

## Reproduce

```sh
python -IB tools/replay_fanout11.py --self-test --table
python -B -m examples.dataflow.fixtures ./fixtures --bundle mix-small --bundle dynamic-three --bundle dynamic-wide
```

For a board replay, use the fixture's `spec.json` with the admitted images and the exclusive device lease required by the dataflow runner. The reuse arm uses `--fanout`. The duplicate arm adds `--duplicate`. Both arms use `--execution resident --strategy auto --pd both --memory auto --samples 12` with the same image options. [Runner](../../examples/dataflow/run.py) [Fixture generator](../../examples/dataflow/fixtures.py)
