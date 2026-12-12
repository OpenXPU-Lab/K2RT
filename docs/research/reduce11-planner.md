# Caching the exact Q4 reduction proof

The host caches successful compact Q4 reduction proofs by the SHA-256 of the packed weights and FP16 scales, the physical width, K32 group count, signed mode and shared-MAC policy. Geometry and byte extents are checked before every lookup. A proof bounds all legal activation codes for those weight bytes, so it can cover a different admissible row count or different input codes. Each cached result contains the integer bound and, for a proven shared-MAC route, the `2 × N`-byte shared scale plane. The 64-entry LRU holds no packed weight matrices or original scale planes. A proof that fails the condition is recomputed if requested again. [Selector](../../compiler/v04/reduce11.py)

For each physical column, the proof derives a common power-of-two quantum from the binary16 scale words and bounds the absolute integer magnitude of any partial sum. A4W4 can use the exact tree when that bound is at most `2^24`. The benchmark verifies that both calls return the same decision and bound. Its controls check that equal operands in new buffers hit the cache, modified weights and scales miss it, and malformed or unsafe operands fail admission. [Arithmetic and cache tests](../../tensor/kl1_reduce11/test_reduce.py)

## Host measurements

Each sample pair makes two calls to `choose` on the same already-packed operands. The first starts with an empty proof cache. The second uses the cached certificate. Both clocks include extent checking and hashing. Modules are loaded before measurement and the first pair is discarded. The medians below are milliseconds per planner call for physical M1, N4096 and K2048, over six measured scalar pairs or eleven measured NumPy pairs. [Raw sample pairs and operand fingerprints](reduce11-planner.json)

| Packed operands | Proof backend | Cache miss | Cache hit | Ratio |
|---|---|---:|---:|---:|
| Captured Q4 | Scalar | 431.234 | 3.015 | 143.0× |
| Captured Q4 | NumPy | 21.575 | 3.056 | 7.06× |
| Deterministic synthetic Q4 | Scalar | 422.975 | 3.069 | 137.8× |
| Deterministic synthetic Q4 | NumPy | 21.451 | 3.042 | 7.05× |

Both backends returned the bound 13,439,552 for the captured weight and 276,384 for the synthetic weight. These measurements time host proof planning. The linked-image and device dispatch measurements have separate denominators. [Device reduction evidence](reduce11.md) · [Row transform and gather contracts](../../tensor/kl1_rows12/README.md)

## Reproduce

```sh
python -IB tools/bench_reduce11_plan.py --self-test --verify-recorded
python -IB tools/bench_reduce11_plan.py --backend scalar --samples 6
python -IB tools/bench_reduce11_plan.py --backend numpy --samples 11
```

The benchmark generates its default packed weights with SHAKE-256 and its distinct binary16 scales from tile, group and lane indices. The scalar path uses Python's standard library. NumPy is optional. For the captured observation, the JSON provides the packed operand hashes, compiler fingerprint and raw nanosecond pairs. If you have that captured fixture, use `--packed-weights` and `--packed-scales` with the recorded shape to repeat its timings. [Benchmark source](../../tools/bench_reduce11_plan.py)
