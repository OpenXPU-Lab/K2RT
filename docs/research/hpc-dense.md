# M28 signed-digit GEMM on KL1

The [three-stage adapter](../../tensor/kl1_hpc_dense/plan.py) is restricted to two measured geometries. It uses the same W8 and FP16 scale planes as the prior Stream16/T4 products. Each K32 block retains its own original scale. The result is byte-compatible with seven three-digit T4 projections on the tested inputs, including untouched pitch gaps. The lower-level primitives also describe M8, M16 and M32 layouts. Those shapes require separate calibration.

## Resident performance

The [ledger](hpc-dense.json) separates two comparisons on a K200. A executes seven T4 projections. B uses a wider SDNN product and a CL finish. In the complete comparison A uses seven [nearest-even CL encoders](hpc-exact.md), while B uses one M28 encoder. The two arms share a physical W/S pair and the output view. Both end with one wait. Prepacked runs omit the encoders on both sides. Packed runs include encoding the original FP32 activation. Host allocation, initial upload, poisoning and verification are outside the timed interval. Queueing and the terminal wait are included.

| Input | M × K × N | Pitch | A µs | B µs | PD0 ratio | PD1 ratio | Useful GFLOP/s B |
|---|---|---:|---:|---:|---:|---:|---:|
| Prepacked Q | 28 × 2048 × 2048 | 2048 | 2588.77 | 1398.87 | 1.851× | 1.851× | 167.9 |
| Prepacked FFN down | 28 × 6144 × 2048 | 2176 | 7508.61 | 4113.85 | 1.825× | 1.830× | 171.3 |
| Full Q | 28 × 2048 × 2048 | 2048 | 3090.53 | 1500.93 | 2.059× | 2.059× | 156.5 |
| Full FFN down | 28 × 6144 × 2048 | 2176 | 8229.34 | 4464.14 | 1.843× | 1.840× | 157.8 |

Times are PD0 medians. The last column counts 2MNK equivalent floating-point operations per measured host interval. It does not count physical INT8 MACs on the padded matrix. The confirmations were fresh windows acting on the same 28 recorded prefill rows and original layer-zero MiniCPM5-2B weights. They reverse the first screening order and include 24 paired observations per domain, twelve per order. See [the paired statistic](hpc-four.md) for the bootstrap method. All eight per-domain confidence intervals lie above 1. The six screening pairs per process are retained separately. The complete comparison had 14 versus 3 launches and 1,768 attributable tasks in confirmation. All 208 confirmation outputs matched the independent FP32 result. Verification included the 14 control activation and metadata planes and 3 candidate intermediate planes in each process. Worst row relative L2 against the original Q8_0 dot products in FP64 was 2.56e−6 for Q and 4.42e−6 for down.

This control uses the original one-launch native RNE encoder. Replacing it with a partitioned peak pass is an independent comparison. The measured down pitch is 2176, so it does not calibrate the W17 graph pitch of 2048. These are component results. No throughput claim for a model or simultaneous dual-PD execution follows.

## Why seven passes reduce to one

One K1024 stripe of 128 physical activation rows can be reused across output tiles. The first 112 rows represent 28 tokens with three signed digits and a zero row per token. The remaining rows are padding. While K32 scales are applied in order, the wider MAC produces four groups per pipeline unit and streams each W/S block once. The CL finish reads only the live digits, combines the positional values in their original order and adds stripes with each token's own exponent. A failed slice suppresses that token. Treat any nonzero error record as a request failure. The intermediate product is in global memory, which introduces a capacity and transfer cost.

| Logical quantity | Q | FFN down |
|---|---:|---:|
| W+S read, seven T4 products | 31,195,136 B | 93,585,408 B |
| W+S read, one M28 product | 4,456,448 B | 13,369,344 B |
| K32 MAC commands, A → B | 28,672 → 4,096 | 86,016 → 12,288 |
| Packed A and trailing span | 270,336 B | 794,624 B |
| Token and slice metadata | 3,584 B | 10,752 B |
| Complete partial write, including padding | 2,097,152 B | 6,291,456 B |
| Live partial reads | 1,376,256 B | 4,128,768 B |
| Pitched output span | 229,376 B | 243,200 B |
| Sampled joint active PD allocation, full run | 8,257,536 B | 22,937,600 B |

Logical bytes count explicit views or requests. The last line is the largest observed HBM allocation in a process containing both arms, guard regions and owner state. The sampler can miss short peaks. Neither row is a measure of physical bus bandwidth. Reducing MAC command count sevenfold increases the rows per command. The partial write alone is two or six MiB, which is why an on-chip reduction or a narrower final store merits separate tests.

## Build and use

Use [the kernel README](../../tensor/kl1_hpc_dense/README.md) for the product, finish and independent EW coefficient checks. Build pack28 separately with tensor/kl1_hpc_dense/build_pack28.sh and a fresh output directory. Verify the linked images with pack28_proof and proof. The tested kernels use these digest pairs.

| Image | Code SHA-256 | ELF SHA-256 |
|---|---|---|
| pack.bin | 976628c9ddb10df86ed1a4fb22de0558f282c189534dcebc28fe9b3f5aadd377 | 783453e315d7437f330d7d5ae10f51c1d71a8a4159da5e75a3166e8e44e44e34 |
| product.bin | d348646847382233c525ea7c1a0f63dd14bb50e9ba15116a712f779bc221c790 | 70f5bf4e0463d3bae54e2c0d767b7e96b5b8536fc631b2c3f4aab3fc4fa3d54e |
| finish.bin | 4a7fd865f842ecc433623c6a2333896a58b957d27510667fc56668dcebea9002 | aa033a46f102731bc15dd6f014152f840a5060b23e6ad225ba8a386bacc1cee0 |

The consumer must supply seven disjoint views on one domain. Use plan.spans for the required X, A, metadata, W, S, partial and Y byte extents in that order. All views require 64-byte alignment and one 4 GiB aperture within the supported 36-bit range. plan.lower returns three ordered launches for CL, SDNN and CL. Append a terminal wait before consuming results. Read and validate metadata even if the output is zero.

~~~sh
python3 -B -m unittest tensor.kl1_hpc_dense.test_contract tensor.kl1_hpc_dense.test_pack28 tensor.kl1_hpc_dense.test_plan
python3 -B -m tools.hpc.replay docs/research/hpc-dense.json
~~~

The ledger retains 480 trials across twelve paired processes and 498 protected files including diagnostic captures. Raw payloads and provider receipts remain in the private experiment archive under the window IDs. The [paired product benchmark](../../tensor/kl1_hpc_dense/bench.py) and [complete benchmark](../../tensor/kl1_hpc_dense/bench_packed.py) require a verified hardware grant.
