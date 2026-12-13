# Compact M28 slice accumulation on KL1

The compact three-launch projection ran 1.136–1.180× faster than the 9116266 M28 scale-add projection in paired tests. Both graphs start with the same resident FP32 activations and original Q8_0 weights and scales, write the same output address and use one terminal wait. Each projection ran on each domain in a separate case. [Per-trial ledger](hpc-compact-ledger.json)

| Projection | N × K | PD0 control → compact, µs | PD1 control → compact, µs | Median paired ratio by domain |
| --- | --- | ---: | ---: | ---: |
| KV | 512 × 2048 | 437.15 → 370.42 | 436.47 → 369.59 | 1.179–1.180× |
| Q | 2048 × 2048 | 1044.36 → 911.54 | 1044.72 → 910.97 | 1.146–1.147× |
| Gate | 6144 × 2048 | 2672.98 → 2275.96 | 2668.12 → 2272.31 | 1.174–1.175× |
| Up | 6144 × 2048 | 2673.49 → 2275.28 | 2668.78 → 2273.17 | 1.174–1.175× |
| Down | 2048 × 6144 | 3014.38 → 2649.90 | 3009.68 → 2647.61 | 1.136–1.137× |

The screen ran six pairs per projection on PD0. Confirmation ran 24 fresh pairs for each domain and projection, with 12 pairs in each order. The smallest order-specific median ratio was 1.136 and the smallest order-stratified 95% bootstrap lower bound was 1.1359. Preparation, transfers, poisoning and readbacks occur outside the timed interval. The results describe resident projection latency. Whole-model timing has a separate acceptance path.

## Arithmetic and storage contract

The pack preserves the original K1024 activation exponents, three INT8 digits, padding and every 64-byte row/slice status. It appends one 8192-byte factor table for each K1024 slice. The SDNN path uses the original ordered K32 scale-add sequence over unchanged Q8_0 blocks. In each slice it scales the three digits by their respective powers of two and adds them in the original order. The CL finish adds slice results from low to high K. The finish writes `+0` for a row if any slice status marks it invalid or if an exponent is outside `[-80, 64]`.

The original product writes 128 FP32 rows per K1024 slice and the finish reads 84 active digit rows. The compact product writes and the finish reads 28 rows per slice. For Q at N2048 and K2048, each arm uses the same 4,456,448 bytes of weights and scales. The product's logical partial write falls from 2,097,152 to 458,752 bytes. The finish's logical partial read falls from 1,376,256 to 458,752 bytes. The compact encoder writes 16,384 additional factor bytes and each of the four clusters loads the tables. The ledger records sampled HBM allocation separately from these logical spans.

All real outputs and both intermediate formats matched their corresponding ordered references byte for byte. The largest relative L2 across all tested valid rows was 4.62e-6 and the largest absolute error was 7.38e-6 against direct FP64 on the original Q8_0 blocks. This reference starts from those blocks, after model quantization. In the separate signed-zero fixture, both arms produced the same output words including zero signs and kept `+0` on the invalid row. Relative to the IEEE FP32 host reference, 864 final words per arm changed from `−0` to `+0`. The original intermediate had 8192 sign changes and the compact intermediate had 1797. Five compact changes were in the invalid token's final slice outside the designated negative-scale columns. These sign changes limit the intermediate word-equivalence claim to the ordinary verified fixtures.

## Integration and replay

The [lowering adapter](../../tensor/kl1_hpc_dense_compact/chain.py) takes `(M, N, K/32, pitch)` and exact, disjoint buffers owned by one domain. Complete-chain calibration covers `(28,512,64,512)`, `(28,2048,64,2048)`, `(28,6144,64,6144)` and `(28,2048,192,2048)`. The N128, pitch256 fixture covers the two pre-encoded graph stages. Keep the activation, metadata, weights, scales, partials and output live through completion. Submit the ordered pack, product and finish and wait once before reusing storage.

| Image | Raw SHA-256 |
| --- | --- |
| CL pack | `98fe4557faa3609d7cdb60789fe0e4de25720c557f8a3bc49878cf56c07d3981` |
| SDNN product | `7185657a3375796964d60357ea308fb8b3fc6a916024aca68e8970ea0434bb88` |
| CL finish | `68b5501f0b4293bda10a52d1b55b66e57d7b35631794776e18cf73173b87313d` |

The [build entry point](../../tensor/kl1_hpc_dense_compact/build_chain.sh) builds the three source images independently twice using the KL1 SDK and checks the binaries and listings. The public ledger covers 23 cases, 616 trials, 1842 physical launches and 782 retained readbacks. It contains relative timings, identities, queue deltas, numerical summaries and retained output hashes. The private audit used original captured tensors and receipts to rebuild the ordered and FP64 references and compare all readbacks. Public replay verifies the fixed ledger inventory and recomputes its paired statistics using the Python standard library.

```sh
python3 -B -m tools.hpc.compact docs/research/hpc-compact-ledger.json
python3 -B -m unittest tools.hpc.compact_test
```
