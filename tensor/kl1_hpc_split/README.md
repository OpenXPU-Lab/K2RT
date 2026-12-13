# Split-KV FP32 paged attention for KL1

The operator keeps the paged13 input and output layout. It fits short query batches with long visible KV prefixes. Within one physical domain, each CL worker processes a consecutive range of logical KV pages. A second CL launch merges the partial maxima, denominators and weighted values on the same owner stream. Queries whose visible prefixes are short may take longer with the additional launch and scratch operations.

## ABI

Both entries launch 4 clusters × 16 cores at PC 0. Device pointers are 64-bit arguments. Scalar arguments are unsigned 32-bit. The physical layout and limits for Q, K, V, metadata and Y follow [paged13](../kl1_paged13/README.md). `shift` ranges from 0 to 4, so each query-head gets `2**shift` page ranges. A split starts at logical page `floor(ceil(visible/16)*split/2**shift)` and excludes the start of the next split. The tail reads exactly the visible token bytes. All allocations are owner-local, disjoint, 64-byte aligned and within individual 4 GiB apertures in 36-bit GM.

| Entry | Pointers, in order | Scalars, in order |
| --- | --- | --- |
| `k2rt_hpc_split` | Q, K, V, metadata, scratch | queries, heads, kv_heads, context, pool_pages, paged, shift |
| `k2rt_hpc_merge` | scratch, Y | queries, heads, shift |

Scratch is `queries*4*(2**shift)*192` bytes ordered by query, physical head slot and split index. Each 192-byte record contains 32 FP32 weighted sums at offset 0, FP32 maximum at 128, FP32 denominator at 132, U32 status at 136, then 52 zero bytes. Status 0 means empty, 1 means live and 2 means invalid. Only live states can have nonzero FP32 fields. The merge consumes matching scratch produced by the preceding split launch. The two launches share an explicit stream and finish with one terminal wait. The implementation uses fenced GM↔LM DMA and owner-local GM scratch.

The split retains paged13's FP32 dot order, exponential approximation, and logical token order within each split. The merge takes the maximum over live states, rescales each partial contribution to that maximum, then adds them in increasing split order and normalizes once. Both arms use the same independent binary64 reference with FP32 result rounding, absolute tolerance `3e-5`, relative L2 ≤ `0.001` per nonzero query-head, and exact positive-zero and canonical-NaN outputs where required. Ordering of FP32 additions can differ between the arms. The runner compares candidate scratch and result byte for byte to the reviewed machine-code replay and checks guard and input bytes.

## Rebuild and run

Use the K2RT disconnected KL1 build environment with separate empty output from any prior build. Mount K2RT at `/src`, the pinned SDK at `/pkg/sdk.tgz` and the build directory at `/out`.

```sh
bash /src/tensor/kl1_hpc_split/build.sh
python3 -B -m tensor.kl1_hpc_split.proof "$build" --case smoke \
  --case poison --case bad-page --shift 2 --out "$proof"
```

The proof checks both linked copies, every decoded word, branch and arithmetic helper bounds, stack range, DMA aperture, fence presence and exact GM transfer schedule. It replays per-worker writes and compares full output and partial-state semantics. It also requires zero device transfers in invalid launch replays. Long fixtures replay the same instruction interpreter, so generating their proof can take several minutes. Use `--case k4096`, `--case k16384`, `--case tail4099` or `--case tail16381` for longer resident data. `--case optdigits --network "$bundle"` reuses the FP32 Q/K/V of the trained `transformer2` graph from `examples/networks12`; the bundle needs `spec.json` and `diag.bin`. `--image` and `--block` choose one of its eight fixed diagnostic images and one of its two transformer blocks. Use the same input selection for proof and device run.

The isolated, controller-owned card window supplies the verified provider and owner grants. The baseline image is the original paged13 build (`3da608fe…`). Start with diagnostic cases without warm pairs. For timing, `--warm-pairs 4` adds four alternating resident pairs in one new process. `--first BA` reverses the starting order. A has one launch, B two. Each arm waits once. Both arms reuse the same physical read-only buffers, and both retain separate guarded output buffers.

```sh
python3 -B -m tensor.kl1_hpc_split.run --native "$provider" \
  --native-sha256 "$provider_sha256" --grants "$grants" --build "$build" \
  --baseline "$paged13_bin" --proof "$proof" --proof-sha256 "$proof_sha256" \
  --out "$new_directory" --pd 0 --case smoke --shift 2
```

The timed host interval covers prepared graph submission and completion. Allocation, input preparation, uploads, output and guard readback, and reference computation are outside it. Each arm receives a fresh output sentinel, and the candidate scratch receives its own sentinel before every timed run. Long fixtures use deterministic generated inputs. The shorter Optdigits case checks the contract on stored trained-network projections. Use `python3 -B -m tensor.kl1_hpc_split.replay "$directory/report.json"` to check retained output bytes and recalculate timings from the pairs. The upstream [Flash-Decoding method](https://pytorch.org/blog/flash-decoding/) explains parallel KV ranges. The [FlashInfer merge documentation](https://docs.flashinfer.ai/tutorials/recursive_attention.html) describes the same reduction structure, and its repository carries an [Apache-2.0 license plus component notices](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE). This kernel uses existing Apache-2.0 K2RT paged13 arithmetic.
