# vLLM 0.30 scheduler metadata and K2RT KL1 plans

`Bridge.bind_input_batch` consumes a vLLM `SchedulerOutput` and its worker-owned `InputBatch`. It reads the scheduled request's row from the CPU token and computed-count arrays and the single KV group's `BlockTable`. It checks the computed and scheduled token counts, previous committed history, newly allocated block IDs and the live block-table row. It authenticates the selected K2RT command stream against the offline manifest. The result associates upstream page-slot IDs with K2RT's dense logical positions and gives the existing and appended KV byte counts across 42 layers.

The bridge accepts the single-request frozen MiniCPM5 plan with 16-token pages and one KV group. The vLLM block table establishes the logical token ordering. K2RT retains a contiguous FP32 KV allocation on the owner PDs. At a page boundary, the mapping records the new physical scheduler ID and the unchanged K2RT suffix position.

`WorkerSequence` connects validated batches to `Native.Sequence.append`. It constructs the native sequence from an externally pinned manifest and checks the step digest, native step index and committed prefix before submission. Each requested new page maps to a 16,384-byte range in each of the 84 K/V cache reservations. The complete range must stay inside its reservation and past the committed prefix. For an explicitly prepared provider, `Native.Sequence.upload` writes the bounded zero ranges before append. A failed execution attempt blocks the sequence. The default dry run returns the ranges with zero uploads or submissions.

The pinned archive replay compiles the original vLLM 0.30 `SchedulerOutput`, `NewRequestData`, `CachedRequestData`, `KVCacheBlocks`, `KVCacheBlock`, `BlockTable`, `MultiGroupBlockTable`, `InputBatch` and `Scheduler._make_cached_request_data` definitions in isolation. It calls the original CPU block-row methods on a NumPy-backed table. This mode exercises the scheduler-to-worker metadata boundary with frozen model token IDs. Full vLLM engine startup, native extensions, GPU slot mapping, server integration and platform plugin registration remain outside the verified path. Physical submission stayed on hold.

From the offline CPU environment, run:

```sh
PYTHONPATH=/src python3 -B -m frameworks.v03.replay_vllm \
  /vllm-0.30.0.tar.gz /graph/plan.json /reference/run.json /out/vllm.json \
  --decoder /runtime/libk2rt-v03-native.so \
  --host-receipt /replay/result.json
```

The native C plan decoder revalidates each command stream against the runtime with Rust resource ownership. The optional same-source run receipt confirms plan identity, launch and transfer counts and selected tokens independently. The archive replay checks six metadata rows, the 168 prefill and 84 page-boundary zero ranges, stale and out-of-range requests, and reclamation of the three upstream block-row entries. Native preflight uses the recorded committed prefix as a fixture at decode. The failure-path test injects an error before the C upload boundary. The replay performs zero native uploads or submissions.
