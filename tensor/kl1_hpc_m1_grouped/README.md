# Grouped single-row W8 product

`compiler.v04.group20` binds this SDNN product to existing Stream16 activation records and canonical `[N32][K32]` W8 and FP16 scale planes. The kernel loads four N32 groups per cluster. A two-dimensional DMA gathers the W8 chunks, and four contiguous reads load the corresponding FP16 scales. Each output retains the Stream16 K32 and K1024 FP32 accumulation order. The kernel uses the same activation, scale, status, and weight buffers as an ordinary Stream16 product.

| Route | N × K | SDNN launches |
| --- | --- | ---: |
| Matrix | 512 × 2048, 2048 × 2048, 6144 × 2048, 2048 × 6144 | 1 |
| Output shard | 65280 × 2048 | 2 |

Both routes use mode 16 and shift 0. The output shard uses the grouped image for 65,024 columns and Stream16 for the final 256. The two launches reference adjacent canonical W8, scale and output views. Activation codes and status records are shared. The caller schedules encoding and waits. All buffer arguments require 64-byte alignment, exact spans and disjoint storage.

The Apache-2.0 source is `gather_product.xpu`. `build_gather.sh` runs two independent builds with the project's KL1 kernel builder and compares ELF, BIN, IR and normalized disassembly. The admitted launch is `k2rt_hpc_m1_grouped_gather_product` on 4 clusters × 8 cores. `compiler.v04.group20.catalog(dir)` binds the pinned `product.bin` at PC 0. Image, ELF and source digests are declared in `contract.py`.

The [public timing ledger](../../docs/research/hpc-m1-grouped.json) contains 24 measured pairs per case, 12 in each order, over two device domains. `control` and `candidate` durations within `hot_pairs` are integer nanoseconds. `control_median_ns` and `candidate_median_ns` are medians across those pairs, and `paired_ratio_median` is the median of the individual control-to-candidate ratios. Gate and Up are separate cases for the same geometry. All 624 output readbacks matched the FP32 references bitwise. Both arms used one common W8 and scale representation, no transfers during timing and one wait. Timing starts with encoded activations in device memory. Each output shard was timed on its own domain.

```sh
python -B -m tensor.kl1_hpc_m1_grouped.costs docs/research/hpc-m1-grouped.json
python -B -m unittest compiler.v04.test_group20
```
