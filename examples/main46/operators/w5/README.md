# Lossless Q5_K expansion for GDN M1

The [BF16 fix](../gdn46/SMALL.md) changes the shared d46ba binding. Rebuild the graph with the current manifest. The earlier diagnostic in evidence.json used the previous image. The [optional SIMD8 fold](../simd46b/) preserves all existing tensor layouts.

[Images](images.csv) · [C pack and inverse](pack.h) · [Host reference](w5oracle.py) · [Offline coverage](public-receipt.json) · [K200 L10 diagnostic](evidence.json)

Use this representation only when the owner has room for the additional resident bytes. W is a transpose of the original five-bit digits in signed byte storage. Values remain 0 through 31. Header bytes stay unchanged, including the half factors and packed scale and minimum fields. No weight is requantized.

| K × N | GGUF B | W + header B | Increase | Q B | Aux B | P B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 12288 | 17,301,504 | 26,738,688 | 9 MiB | 65,536 | 320 | 3,145,728 |
| 4096 × 2048 | 5,767,168 | 8,912,896 | 3 MiB | 131,072 | 576 | 1,048,576 |

The 14 QKVZ and 16 Out tensors together add 174 MiB **if** all replace their original representation. Keeping the original copies would instead add 493 MiB. One double-Q5 layer uses 35,913,728 B of resident weights including BF16 controls, 40,387,712 B across all endpoint views and 21,056 B of padded projection code. Reuse scratch across serial invocations. All counts exclude the GDN middle and allocator overhead.

## Operators

1. [encode.xpu](encode.xpu) consumes F32. It generates GGML signed peak Q8_K digits with a separate binary32 reciprocal for the gain. One K32 vector repeats in each of 32 physical rows. Aux contains K/256 little-endian F32 gains, then K/32 I32 sums and zero padding to 64 bytes.
2. [partial.xpu](partial.xpu) specializes the [Dense07 W8 K32 schedule](../../../main45/operators/dense/w8k32/), derived from the community Q6 on-chip implementation under [MIT](LICENSE.upstream). SDNN reads W[N/32,K/32,32,32] in tile, group, K, N order. Each P[N/32,K/32,32] value represents one exact signed integer dot product in F32.
3. [fold.xpu](fold.xpu) decodes header[N,K/256,16] and accumulates scale times P and minimum times activation sums as separate I32 totals per K256 block. Convert each total once to F32. Subtract the two terms after applying their respective half factors times gain. Accumulate in block order. This preserves the fifth bit and avoids premature rounding of scaled dots larger than 2^24.

[w5.py](w5.py) emits four front launches including the [BF16 control branch](../gdn46/beta.xpu) and three back launches. Register the four unique IMAGES once per PD. Two commands can use the same symbol with different K and N. The owner retains allocation, version and publication control. All views must be disjoint, on the same PD and 256-byte aligned. Validate physical apertures, finite scales, activation range and original tensor identity before use. The adapters introduce no transfers, allocations or fences.

## Build and verify

Use the mounts in [the GDN build instructions](../gdn46/README.md) with this directory at /candidate. Run `bash /candidate/build_kernels.sh` for two builds of each new kernel. Reuse d46ba from the GDN projection package. Verify all four identities against images.csv.

```sh
g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared pack.cpp -o libw5.so
python3 -B test_pack.py ./libw5.so
```

The test uses known nibbles, high bits, invalid spans, an inverse round trip and a full-size analytic product for each shape. With K2RT compiler.v04, the mainline gdn_middle module and ../gdn46 on PYTHONPATH, run `python3 -B test_pairs.py`. Assemble `compose.step(Pair("Q5_K", "Q5_K"), gdn_middle, views, caps, pd)` using [pair.py](pair.py). Append one owner wait after the 11 launches. Keep old and next history/state separate until publication succeeds. The mixed combinations have command assembly tests only in this package.

For numerical replay, pack each original Q5_K tensor and require byte identity after inverse. Call `w5oracle.project(x, w, header, k, n)` on the front input and on the actual post-gate device output for the back. Compare q, aux, p and y byte for byte. The CPU oracle uses only the Python standard library. Check BA independently as described in the GDN guide. No model assets, driver or SDK are distributed.

The host study covered 30 matrices, 90 cases, 45,613,056 P words and 614,400 output words. The K200 diagnostic covered three consecutive captured L10 inputs with device history and state, 33 launches and three waits. All 3,145,728 P words and 6,144 final words matched ordered references. Relative L2 versus original GGML was at most 1.585e-6. Graph durations include the tail wait and exclude diagnostic transfers. This validation covers one layer. It provides no full-model throughput estimate.

## Layer selection and command plans

[plan.py](plan.py) consumes a trusted inventory entry in the format of [geometry.json](geometry.json). Check the shapes and GGUF types before mapping the original tensors to packed weights. [Pair](pair.py) selects the front and back independently. The Q4_K Out option uses the existing W8 path with an unchanged header and unsigned codes 0 through 15. Its reversible packer is limited to K4096 by N2048 and costs an additional 4 MiB per Out matrix. All nine captured Out inputs on layers 2, 34 and 38 reproduced the prior ordered W13 output with this layout in CPU replay. The original compact W13 path remains available.

For IQ4_XS the [view adapter](iq_views.py) refers to the existing mainline chain-pool provider and [the four image identities](iq_images.csv). Supply its packed W, S and D planes and its exact activation contract. Keep its own ELF and symbol binding even when the probe loader bytes match the W8 MAC. Use 64-byte status rows with the first word equal to one and the other 15 zero. Check every row in every role returned by status_roles before publishing a successful step. An encoder rejection invalidates the entire tentative step.

```python
import plan
import gdn_middle
p = plan.layer(entry, gdn_middle)
# arenas contains caller-owned weights, state and scratch Views sized from p.bytes.
v = p.views(arenas, parity)
commands = p.commands(v, caps, pd)
```

The owner can also supply direct views for X and Y. The weight and state arenas belong to one layer. Only reuse scratch after its last consumer. Pin and bind the actual layer weights, immutable middle constants and images before submission. Never exchange history or state on a failed step. A command list already includes one wait. The PD parameter selects one placement for the complete step. No inter-PD split or peer transfer is implicit.

Run `python3 -B test_plan.py` with the existing Native17 modules and public middle adapter. It lowers 30 layers for either PD and both state directions, checks arguments in all 600-byte records through a mock prepare boundary and verifies replay-cache reuse. [Per-layer results](plans.json) contain byte budgets and launches. With one execution per layer, there are 331 launches and 30 waits for this diagnostic configuration. The 30-layer result measures command coverage only.
