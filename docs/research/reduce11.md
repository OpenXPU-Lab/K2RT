# Exact compact K32 reductions

The compact A4W4 tree reduced resident latency for a captured `1 × 4096 × 2048` projection from **243.881 to 124.555 µs** on one processing domain (PD) and from **124.034 to 64.332 µs** with two PDs. An independent dense reconstruction matched both activation results, covering 8,192 complete FP32 output words. A separate native accumulation image reached **93.499 µs** on a synthetic projection of the same dimensions whose scale was constant across K32 groups within each column. Four device windows completed 2,784 physical launches and checked 129,440 logical FP32 output words. [Measurements](reduce11.json)

## Physical shapes and performance

Every row uses the same activation codes and signed weight codes in all four processes. The order was ordered, candidate, candidate, ordered. Each process used two different complete activation arrays and checked both results against the ordered reference. The smoke windows used three samples per activation and two dispatches per sample. The study windows used six samples per activation and eight dispatches per sample. A single terminal wait per active PD covered each sample. Queue counters confirmed all physical launches, and storage checks covered input bytes and output guards. [Measurements](reduce11.json)

Each timing cell lists ordered / candidate. Initial is the first timed sample of each process divided by its dispatch count. Warm excludes the first sample in each activation block and takes the median of the remaining pooled samples, then divides by the dispatch count. Both report wall-clock resident execution in microseconds per logical calculation. Setup in milliseconds includes graph compilation, operand proof, native binding and upload. Setup excludes source decoding and the earlier packing of activations and weights. Each timed region includes graph submission and terminal waits. Activation updates, downloads and storage checks occur outside it. [Recomputation](../../tools/replay_reduce11.py)

| Route | Logical M × N × K | Physical active launches, M × N per PD | Initial µs | Warm µs | Setup ms |
|---|---:|---|---:|---:|---:|
| Tree, captured Q4 | 1 × 4096 × 2048 | 1 × 4096 on one PD | 248.786 / 121.689 | 243.881 / 124.555 | 12.690 / 313.336 |
| Tree, captured Q4 | 1 × 4096 × 2048 | 1 × 2048 on each of two PDs | 121.952 / 62.136 | 124.034 / 64.332 | 14.215 / 261.577 |
| Tree, short A4W4 | 1 × 113 × 96 | 1 × 128 on one PD | 8.386 / 8.103 | 8.353 / 8.076 | 3.351 / 6.683 |
| Tree, row and column tails | 7 × 263 × 160 | 7 × 384 on one PD | 11.821 / 11.210 | 10.307 / 10.297 | 3.414 / 7.526 |
| Shared scale, short A4W4 | 1 × 113 × 96 | 1 × 128 on one PD | 26.285 / 25.917 | 31.023 / 31.220 | 3.228 / 6.367 |
| Shared scale, wide A4W4 | 1 × 4096 × 2048 | 1 × 4096 on one PD | 230.423 / 94.543 | 229.410 / 93.499 | 12.862 / 273.877 |
| Shared scale, A8W4 | 3 × 263 × 160 | 3 × 384 on one PD | 10.034 / 8.012 | 9.197 / 7.881 | 3.353 / 8.064 |
| Shared scale, A8W8 | 4 × 259 × 224 | 4 × 384 on one PD | 11.588 / 9.145 | 10.707 / 8.105 | 3.418 / 9.856 |

The captured Q4 results are from separate one-PD and two-PD comparisons. The wide synthetic shared-scale comparison uses different weights. For the measured one-PD captured Q4 setup cost and warm saving, the arithmetic crossover is about 2,520 logical calculations per prepared session. The public selector includes a scalar implementation and an optional NumPy implementation for large proofs. The device samples retain the timing of their original setup code, identified by the compiler fingerprint in each window. [Measurements](reduce11.json)

Repeated preparation can reuse a previously proved weight and scale pair. The host planner benchmark measures cold and warm proof caches independently from device execution. [Planner measurements and replay](reduce11-planner.md)

## Exactness and admission

The **tree** reuses the compact FP16 image and all four operand layouts. It changes the order of FP32 additions after each K32 dot product has been multiplied by its own FP16 scale. For each physical column, the verifier decodes the actual packed scales into units of `2^-24`. It takes the largest power of two dividing every nonzero scale unit in the column as the common quantum. The sum of the weighted absolute code masses times the largest possible activation magnitude bounds every partial sum on that grid. Both evaluation orders are exact when that bound is at most `2^24`. Captured Q4 bounds were 13,439,552 on one PD and 13,439,552 and 13,072,800 on the two stripes. A test whose ordering changes the result exercises proof rejection. [Selector](../../compiler/v04/reduce11.py) [Arithmetic tests](../../tensor/kl1_reduce11/test_reduce.py)

The **shared-scale** image requires a single positive normal FP16 coefficient in each physical column across K32 groups. Columns introduced by N padding can use a unit coefficient for their all-zero weights. The shared image also checks exact representability of the unscaled accumulation. It initializes an L1E accumulator and updates it with native MAC operations from each K32 operand before one final per-column scale multiply. Weight and activation codes retain their original layout. The shared scale buffer uses `2 × N` bytes. At physical N4096 and K2048 this is 8,192 bytes instead of 524,288 bytes. The linked-image proof checks instruction identities, engine ownership, fences and per-shape buffer extents against two independent builds. [Shared kernel](../../tensor/kl1_reduce11/shared.xpu) [Linked-image proof](../../tensor/kl1_reduce11/proof.py)

Physical launches require `1 ≤ M ≤ 32`, `128 ≤ N ≤ 4096` in multiples of 128 and `M × (K/32) ≤ 64`. A8W8 allows up to 32 K groups. A8W4 and A4W4 allow up to 64. Tree and shared-scale launches require at least two groups. A physical `1 × 4096 × 2048` A4W4 launch uses 4,544 bytes for compact activations, 4,194,304 bytes for packed weights and 16,384 bytes for FP32 output. Device workspace placement is measured separately in the JSON. [Measurements](reduce11.json)

On the captured Q4 weight, no column has a uniform scale. None of the 128 physical N32 tiles has a pair of K32 groups with equal scales across its 32 columns. An exact rescaling investigation used the greatest common divisor of each column's scaled integer weights to find its smallest possible codes. The resulting codes ranged from −7,168 to 6,272, outside both W4 and W8. All columns passed the W16 storage check. That check establishes a possible encoding; W16 performance and execution require their own evidence.

## Reproduce the comparison

```sh
python -IB tools/replay_reduce11.py --self-test --table
python -B -m unittest tensor.kl1_reduce11.test_reduce
```

The public replay verifies both candidate images, physical and logical shapes, extents, per-PD queue counts, waits, full-output fingerprints and absence of transfer or allocation counters inside each timing interval. It uses recorded samples and requires no board. The shared source is built twice by `tensor/kl1_reduce11/build.sh` with the original SDK mounted at `/pkg/sdk.tgz` and separate build directories under `/out`. [Recomputation](../../tools/replay_reduce11.py) [Build entry](../../tensor/kl1_reduce11/build.sh)

`PackedSession` defaults to `reduction="ordered"`. The `auto` policy applies the exact tree to calibrated resident A4W4 shapes when the actual operands pass the bound. Explicit `tree` and `shared` policies reject ineligible operands. The shared policy also requires its pinned image. [Compiler entry](../../compiler/v04/packed_graph.py) [Runtime entry](../../runtime/packed.py)
