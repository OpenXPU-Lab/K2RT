# Compact multirow projections and split encoding on K200

The combined route had the lowest median resident request time on both measured inputs. It kept the same 254 shared weight blocks and cut the observed HBM peak by 16,384,000 bytes. The isolated improvements did not multiply across the graph.

## Same-window controls

We reran the [W20 quick plan](graph20.md) from f6648bc and checked its command hashes against the earlier capture. Each arm ran three natural greedy requests in a separate owner process. A and B each have 28 prompt IDs on the same 42-layer Q8_0 workload. B permutes A's IDs and has an independently generated FP64 reference. A has five decode steps after prefill and B has three. Each request includes the first output from prefill. Startup and the initial weight upload are excluded. Time columns are independent medians in ms.

| Input | Route | Prefill | First token | Decode | Request | Decode tokens/s |
|---|---|---:|---:|---:|---:|---:|
| A | quick | 496.17 | 496.21 | 341.28 | 837.66 | 14.65 |
| A | compact | 448.79 | 448.82 | 335.48 | 784.46 | 14.90 |
| A | split | 496.16 | 496.20 | 307.99 | 804.36 | 16.23 |
| A | auto | 451.75 | 451.78 | 308.82 | **760.80** | 16.19 |
| B | quick | 496.29 | 496.31 | 204.49 | 700.76 | 14.67 |
| B | compact | 451.46 | 451.49 | 204.31 | 655.89 | 14.68 |
| B | split | 495.41 | 495.46 | 184.10 | 680.44 | 16.30 |
| B | auto | 448.72 | 448.77 | 181.91 | **630.80** | 16.49 |

Execution order was A control, B control, A compact/split/auto, B auto/split/compact. These short blocked runs establish the scope of the result. Sub-millisecond differences in decode do not establish superiority. No long-context, continuous batching, other-model or framework service speed is inferred.

All 120 full FP32 vocabulary vectors (130,560 entries each) matched their controls bit for bit. Against FP64 the maximum relative L2 was 0.000767 or less on A and 0.000932 or less on B. All ordered top fives matched. Bit identity is relative to the device control on these inputs. The [compact contract](hpc-compact-contract.md) records the signed-zero boundary. Three-digit ordered multirow accumulation and two-digit single-row encoding remain separate contracts. The grouped head retains its Stream16 tail. The contiguous KV graph is unchanged. [Paged attention](attention20.md) has a separate numerical and layout contract.

## What changed

* The compact path replaces 252 multirow regions with pack, scaleadd product and finish. It keeps the existing W8 and FP16 K32 scales. Smaller partials offset the extra coefficient storage. Peak HBM summed over both domains fell from 2,732,064,768 to 2,715,680,768 bytes.
* The [split encoder](hpc-m1-split.md) replaces one exact launch with ordered peak and SIMD pack at K=2048 or 6144. Peak scratch uses 3,072 and 1,024 bytes on the two domains. Each decode step reuses 42 encodings and runs 169 and 43 split pairs. Prefill launches rise from 1,310 to 1,312 and decode from 932 to 1,144. Waits remain at 129 per step.
* On A, median decode launch API time across 15 steps rose from 2.01 to 2.34 ms. Wait time including device work fell from 61.87 to 54.87 ms. Host staging remains at 1,645,568 payload bytes per decode step. Median upload and download calls took 1.73 and 1.31 ms in auto. These host intervals cannot isolate individual kernel execution or prove utilization. There is no CPU operator fallback. The host still handles staging, control, validation and greedy selection.

## Selection and reproduction

[Policy21](../../compiler/v04/policy21.py) compares compatible implementations per shape, domain, operation and available space using the two component ledgers. The compiler checks the full guarded arena and code footprint before opening the device. A separate history replay ranks admitted command prefixes using A times only. With 3 GiB and 1 GiB logical budgets it selected B auto (637.49 ms predicted to last ready, 630.78 ms observed). At the compact-only allocation of 2,004,437,376 and 707,335,232 bytes it selected B compact. Logical budgets exclude physical page rounding. This second comparison is offline. [Typed framework lowering](../../compiler/platform/README.md) supports explicit W21 selection. The W20 whole-plan budget search remains separate.

~~~sh
python3 -B -m compiler.v04.policy21 --verify --evidence docs/research
python3 -IB tools/replay_graph21.py
~~~

The replay checks [published observations](graph21.json), control identities, choices, linked images, launch counts, resident limits and trajectory comparisons. For a private capture, append one or more `--raw ARM REFERENCE OUTPUT` triples with IDs such as `actrl` and `aauto`. Each reference directory contains run.json and FP64 calls. Each output directory contains the corresponding model archives. SDK, device binaries, prompts, weights and raw captures are excluded.

For authorized hardware execution start from [quick preflight](graph20.md). Run `tensor/kl1_hpc_dense_compact/build_chain.sh` and `tensor/kl1_hpc_simd/build.sh` with separate empty build outputs. After double-build and image verification place pack.bin, product.bin and finish.bin under `$GRAPH20/compact`, peak.bin and simd.bin under `$GRAPH20/split`. Append `--graph21 auto` to quick. Use `--graph21 compact` or `--graph21 split` for isolation. Omit the flag for quick. Retain all fresh owner, health and queue checks.
