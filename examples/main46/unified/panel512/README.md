# QSA direct 512-cell retained tiles

Production cache tensors are host GGML KV views. The graph's cache count gates route eligibility, including graph reuse, for a single sequence and stream. The callback still derives actual selections from the ordered dense causal mask or ranked CPU TopK pool and explicit tail. The selected physical page is indexed modulo the real cache extent only after selector validation. Repeated physical selections use different occurrence tags and remain visible separately. The physical panel ABI remains eight query rows by 32 key slots.

With K2RT46_QSA_DIRECT_512 enabled the callback accepts up to 512 logical selected occurrences per row and sorted union per eight query rows. A larger sequence count uses the existing graph fallback. A runtime violation of the selected occurrence/union bound aborts through the existing callback guard. The two physical dimensions, cache limits, model mask and TopK policy are unchanged.

The control and candidate use the same source, assets, precision and 512 routing limit. The candidate uses one synchronous session invocation per eight-row tile. It carries at most sixteen panels through that invocation. The owner validates bitwise Q identity and all config words before the first launch. It uploads all inputs on the first panel and only K, V and mask thereafter in the same owner invocation. Scope ends before the next tile. Host reads the actual K/V for each panel and initializes unused cells to zero. There is no cross-graph memory or KV visibility assumption. All output poison, full Y, scores and probability reads, finite checks, row mass and masked probability checks remain in force. Scores and Y are needed for FP64 stable panel merge. Probability would require an equally strong device-side witness before readback elimination.

Each panel executes three launches and three waits in both arms. The device allocation remains 427776 bytes. The candidate avoids 131840 upload bytes per retained panel and uses at most 6844416 bytes of additional host tile storage. A full 32-row 512-visible callback has 64 panels with 60 retained, for 7910400 bytes saved as recorded by the ledger. Expected reductions refer to counted payload bytes, with no implied latency gain.

## Offline build

- Run the normal unified HC40/GDN/wide QSA overlays first. Then run `python -IB stage.py graph LLAMA/src`. Build the resulting graph with the same formal HC_POST CPU DSO as the matched arms.
- Apply `provider_overlay.stage(files, command, finalize)` after native combined owner and QSA staging, using the existing provider finalizer to reseal. Alternatively run `python -IB stage.py owner OWNER_SRC` before compiling the disposable owner as usual. Require native export `k2rt46_qsa_tile_v1`.
- `test.sh` takes the prefill128 direct directory and verified unified owner source root.

## In the main controller

Use paired cold 512, batch/ubatch 32, no prefix reuse, identical graph and provider identities, identical prompt/seed and HC settings. Keep the existing three waits. Clear inherited tile flags and apply `provider_overlay.environment(False)` for control and `provider_overlay.environment(True)` for candidate. This helper assembles flags only. Retain the existing device window authorization, fresh queue/identity, health and retirement. Hold HC rows disabled for the supplied owner. Test selector-heavy prompts separately if needed, since the dense schedule is fixture-specific. After prefill, any sequence above 512 falls back under the graph gate.

`account.py LOG [--stream] [--dense-ladder]` checks recorded panels and payload. For the owner close path call `reconcile(base, log, delta, layers, stream)` with the existing joint/HC closure account as base. It binds paired tile/direct records in observation order, subtracts QSA from all sixteen queue and transfer accounting, then calls the independent joint audit. The optional dense ladder applies to full 32-row dense groups only. Terminal graph-tail groups and strict answer quality remain part of the existing request receipt.


