# MAIN46 ordered HC rows source increment

This increment supplies only the multirow HC40/shared-expert changes. Use the published MAIN46 unified HC and QSA bundles, and the prefill128 public increment to select the wide-QSA graph. Those bundles' HC40 operators, QSA kernels, weights, image builders, and provider ABI headers are external inputs.

## Build

On a fresh, already configured llama source stage with MAIN46 wide routed and GDN patches, apply the existing HC40 + wide-QSA graph and then the multirow graph:

```sh
python3 -IB assemble.py graph STAGED_LLAMA_SOURCE PUBLISHED_UNIFIED_HC \
  PUBLISHED_PREFILL128 PUBLISHED_UNIFIED_QSA/direct
```

`PUBLISHED_PREFILL128` is the directory containing the prefill128 `graph.py` from its public increment. The assembler verifies that it shares the same physical-panel QSA sources as the published unified QSA bundle. It preserves its opt-in 32-query/128-cell route. For an already assembled eight-row or wide graph, use the graph build command directly; it applies the multirow overlay once.

```sh
bash build_graph.sh ASSEMBLED_WIDE_ROWS_GRAPH CONFIGURED_BUILD FORMAL_HC_POST_SO NEW_GRAPH --prepared
bash build_owner.sh PUBLIC_K2RT CLEAN_UNIFIED_STAGE NEW_PROVIDER
```

Use `--prepared` after `assemble.py graph`. If starting from a unified graph with HC40 and QSA already present but without HC rows, omit `--prepared` and the build script applies just that last overlay. The Provider command uses existing unified source and assets and emits a separate Provider. Begin with a fresh source stage.

## Runtime contract

Only `K2RT46_HC_ROWS=1` together with existing HC40 opt-in enables the change. Each eligible operator executes all 2–4096 logical rows on its layer's physical domain, in groups of 8 with an explicit short-tail path. Groups retain the reviewed sequence of six launches per row, upload the contiguous input once and wait once after the ordered launches. Each group returns contiguous Y and, for HC, its injection panel. Graph output uses a 256-byte injection-row stride. M1 and the original CPU post operation are untouched. No data or program slots are added; existing HC arenas grow by 329,728 bytes per domain.

Use the same wide QSA, routed/GDN and existing HC40 M1 identities in both arms. Only toggle HC rows. Count the cold128 request separately from warmup. At L39, a crop to zero means neither final HC/shared operation runs and there is no same-graph L39 Top8 callback. When a tail exists, the same-graph Top8 callback must occur once between FFN HC and shared and match their row count. The physical queue deltas reconcile with original QSA, GDN and M1 accounting plus the additional multirow counters. Generated-answer quality remains a separate result.

`python3 -IB test_counter.py` exercises full, shortened and zero-row L39 output blocks and three rejection cases. `test_owner.cpp` is a CPU mock using the staged Provider17 headers, the existing HC/shared C++ wrappers and this increment's command source. `test_ggml.cpp` tests the produced graph header against GGML CPU4 with a mock provider. Its local driver should place the generated `hc-shared46.h`, `test_ggml.cpp` and a copy of `test_ggml_stub.h` named `moe-main41.h` in the same disposable compilation directory.

The source increment contains no captured activations, materialized weight planes, device images, SDK files, platform identities, or authorization state.
