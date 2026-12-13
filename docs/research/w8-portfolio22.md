# Single-domain XDNN W8A16 in the Portfolio

The legacy implementation retains the lead for both 128-token single requests. K2RT can now compare the complete measured service paths in the existing [Registry](../../compiler/portfolio.py). Separately, an execution owner can bind the W8 session ABI alongside other providers in a serial program. The recorded service ran with fixed arms. It never invoked the new Python mixed-program executor.

## Application evidence

The [receipt](w8-serve22.json) covers two independent physical domains on one KL1 board. Each domain ran legacy, K2RT, K2RT, legacy in that order with a fresh vLLM CPU 0.25.1 service per arm, OpenBMB/MiniCPM5-2B FP16, context limit 512, and a 2688 MiB arena for the K2RT arm. Both use XDNN for projections and fused gated computation. Attention, KV management and sampling remain on the host. The ordinary linear host correction is explicit CPU arithmetic. Host control work includes submission and waiting. The worker logs had no reported unexpected fallback or close error in these completed runs. They cannot establish instruction-by-instruction placement.

The table gives committed tokens divided by the complete client wall interval per request group in tok/s. Both repeats are shown in chronological order within an arm. Service startup is separate. These rates include first-token latency and do not measure steady-state decode alone.

| Domain | Workload | Legacy | K2RT |
| --- | --- | --- | --- |
| PD1 | English | 30.31 / 30.43 | 29.50 / 29.51 |
| PD1 | Chinese | 30.16 / 29.96 | 29.52 / 29.17 |
| PD0 | English | 30.20 / 30.08 | 29.13 / 29.47 |
| PD0 | Chinese | 29.82 / 29.86 | 29.15 / 29.22 |
| PD1 | controlled-eight | 151.23 / 150.37 | 145.74 / 148.23 |
| PD0 | controlled-eight | 147.66 / 150.30 | 147.93 / 147.47 |

Each arm returned 15 complete SSE responses for seven groups, 120 across the two windows. Sampled per-domain HBM peaks reached 2,681,995,264 B (PD1) and 2,682,388,480 B (PD0) for legacy and 2,885,681,152 B for K2RT. The 2688 MiB reservation alone is insufficient as a budget for that stack. Each completed arm issued 410,148 (legacy) or 410,134 (K2RT) physical tasks on its selected domain and zero on the other. The counts cover the whole service run, including setup.

The indexed token checks accepted warm, single-en, single-zh, ordered-mixed and controlled-eight on each domain. The eight concurrent requests in `eight` had output permutations. In `ordered-same` even the legacy repeats could differ as a multiset. Both groups remain timing-only. No equivalence claim extends across all batches. An earlier PD0 startup encountered a monitor configured for PD1. The complete PD0 window was rerun with positive and negative device checks reversed. Interrupted attempts are outside these comparisons.

## Reproduce the choice offline

Run from the repository root in the host verification environment.

```sh
python3 -B -m compiler.platform.w8_evidence22 docs/research/w8-serve22.json \
  --physical-pd 1 --group single-en --budget-bytes 0 3221225472
python3 -B -m compiler.platform.w8_evidence22 docs/research/w8-serve22.json \
  --physical-pd 0 --group ordered-same --budget-bytes 3221225472 0
```

The first decision retains legacy. The second has a null decision. [Replay](../../compiler/platform/w8_evidence22.py) checks the pinned aggregate, ordered comparisons, task placement, per-domain capacity and both AB/BA directions. A candidate can compete only with indexed agreement and consistent timing direction. This is a small comparison for this exact workload. The public package omits model weights, SDK, private worker logs and raw requests. Replay verifies the archived decision. Fresh execution needs independent deployment evidence. No request time is assigned to an individual matrix operation.

## Operator contract and integration

1. The [owner](../../compiler/platform/w8_binding22.py) opens one verified native session on its own thread, uploads immutable signed INT8 [N,K] rows and FP32 absmax[N], and lends its bindings to the graph. The dedicated process must already have an independently verified SDK and loaded libraries, a regular stderr evidence file and a fixed correction mode. The caller closes the lease after all consumers finish, including on exceptions. A retained handle after a failed close requires owner recovery. The planner never frees it.
2. [Projection](../../compiler/platform/mixed22.py) pins ordered weight and scale digests, FP16 row-major host input [M,K], batch membership, full-matrix scaling and correction policy. Linear returns [M,N]. Gated takes [2N,K] and [K,N] and returns [M,K]. The single-domain ABI performs its own transfers. External layout, placement or residency changes require explicit offers. A future N partition needs complete disjoint column coverage, identical activation grouping and a common full-matrix scale. The partition descriptor cannot authorize sharding.
3. Register measured operations or contiguous regions with `MixedGraph.register` and a preloaded lease with `register_w8`. Scope costs to the exact stack, operation, logical boundary, resident set and implementation. Use disjoint execution, conversion, communication and synchronization intervals. Include overlapping work only once in a measured composite region. The solver sums setup and per-request upper-median costs along feasible paths. Each per-domain peak includes the fixed live set plus additional working memory. Different precision semantics need separate validation before sharing a boundary.
4. `compile` finds a candidate. Before execution the owner must check every receipt, live binding, capacity and stack against its own admission records. [Execution audit](w8-audit22.md) rejects unknown placement, missing observations and unexpected CPU fallback. Synchronous callbacks pass results along the selected chain. [Mixed tests](../../compiler/platform/test_mixed22.py) use synthetic costs and doubles. They exercise routing, movement, ownership and failure handling only. Existing native and attention providers retain their own execution and calibration requirements.

Separate single-domain FC pilots compared the legacy ABI and the K2RT adapter on each PD for (M,N,K) = (3,128,64) synthetic and (1,2560,2048) captured input. Both outputs per case matched bitwise. An initial output permission failure was isolated before rerunning the synthetic PD1 pair. These pilots supply no dispatch prices. The full captured multirow fixture, paired replica and shard evidence, and a mixed whole-graph hardware run are outstanding. There is no new automatic deployment default.
