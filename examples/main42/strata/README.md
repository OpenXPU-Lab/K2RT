# Local Strata streaming with a Qwen4 llama-server

Run the actual Strata frontend and one llama-server on the same Linux host. Strata renders the chat template from the selected model and talks to the llama-server native completion stream through a resident-process adapter. Both listeners default to loopback ports 18142 and 18140. Each run has its own directory and process groups. The short suite captures one English and one Chinese request. The multi-turn suite uses the real first reply in the next prompt in each language.

## One startup for several suites

Stage `local41.py`, `measure41.py`, `combined42.py`, `prepare_cpu.py`, `stream_bridge.py`, and `bridge_protocol.py` from this directory together. The original engine, weights, Strata checkout, provider and controller arguments still apply. Keep `--suite serve` for a foreground service with manual requests. Switch to `--suite combined` for consecutive automatic measurements on the same server processes.

```bash
# required_args represents the existing engine, profile, Strata and weight arguments.
python3 -B local41.py --arm cpu --run run --suite combined \
  --context 768 --combined-timeout 1050 --suite-timeout 480 \
  --combined-suites steady multi sustain ladder --sustain-limits 128 256 \
  --ladder-targets 128 512 --reuse-prefix "${required_args[@]}"

python3 -B combined42.py --replay run --output combined-replay.json
python3 -B measure41.py --replay run/suites/steady run/suites/multi --output short-replay.json
python3 -B measure41.py cpu-run/suites/steady hybrid-run/suites/steady --output paired-steady.json
python3 -B test_combined42.py -v
```

Without `--combined-suites`, the launcher runs steady, multi and sustain in that order. An optional ladder defaults to 128 and 512 rendered tokens in combined mode. For a faster repeat, select any unique ordered subset, such as `--combined-suites steady multi sustain --sustain-limits 128`. Selecting one suite with the original `--suite` option still starts an isolated service.

The total resident budget starts before service preparation and includes both service startups and the workloads. Each suite is limited by the earlier of its own deadline and the total deadline. These budgets do not reserve controller and process teardown time. Allow room for those steps in the externally approved window. An in-flight deadline stops new requests and starts controlled shutdown. The next workload runs on the same slot with all engine settings and any native prefix reuse unchanged. Each request records its own cache counts. Pair CPU and hybrid results only when both have the same ordered suite selection and settings.

`run/measurements.json` indexes the results. Each `run/suites/<suite>` has its own requests, SSE, bridge trace, resource samples and summaries. The child logs are copied from exact byte ranges in the shared service logs and bound by SHA-256. Retain the entire run tree for replay, including the original logs, process retirement receipt and every child. The root engine log remains the source for full-process route and owner-close evidence. Log intervals describe observed runtime output and do not turn the child suites into separate owner sessions.

Quality failures such as early EOS or a missing answer marker keep their measured values and mark the suite `quality_not_met`. A length or cache workload mismatch is `workload_not_met`. Either can leave the process exit successful so the controller can still validate retirement and device queues. An expired measurement budget marks the active or remaining suites accordingly without claiming a completed measurement. A service or evidence error aborts the sequence and exits unsuccessfully. Neither the launcher exit code nor replay proves device health. The external supervisor owns the device health, locks and queue closure. Its normal exit check can continue using `run/closed.json`, `run/service/llama-server.log` and `run/measurements.json`. For release acceptance, also check the combined receipt's `accepted` and per-suite status.

## Source and dependencies

- Linux x86-64 with Python 3.10 or newer. The reference Linux build used Ubuntu 22.04, GCC 11, and a four-thread run with context 256. Use an environment with Jinja2, MarkupSafe and regex installed, or supply compatible offline wheels in a directory with a matching `SHA256SUMS`.
- Obtain the Strata checkout at commit `a88dd186889428aff77f9c1d2ad24974d06e2957`. Pass its root as `--upstream`. The package imports the frontend and tokenizer tools directly from that checkout. [Strata source](https://github.com/Niko1221/Strata/tree/a88dd186889428aff77f9c1d2ad24974d06e2957)
- Use llama.cpp commit `0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4` (b13326) for the original SSE patch. The hybrid arm also requires a corresponding K2RT41-enabled source tree and a provider implementing the existing v1 ABI. Use the same rebuilt engine and file profile for both arms. [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4)
- Supply the two verified Qwen4Exp GGUF inputs, the trunk and BF16 PLE. Obtain the files and their SHA-256 identities through your model distribution. The launcher verifies the file names and sizes against a receipt, with optional complete SHA-256 verification at launch.

## Build and freeze the engine

Set `LLAMA_SRC` to a dedicated source checkout and run from this package directory. The patch checks the exact upstream server source. It preserves all individual sampled IDs, including IDs that arrive before a UTF-8 character becomes displayable, and returns the full sampled ID list in the final native SSE event.

```bash
server_src="$LLAMA_SRC/tools/server/server-context.cpp"
python3 -B apply_server_patch.py "$server_src" "$server_src.patched"
mv "$server_src.patched" "$server_src"

cmake -S "$LLAMA_SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF
cmake --build "$BUILD" --parallel 2 --target llama-server
python3 -B pin41.py build --engine "$BUILD/bin" --output engine.json
```

The exact engine file paths and hashes are recorded in each run. If you have a separately rebuilt SSE HTTP library, place only `libllama-server-impl.so` in the overlay directory and pass `--overlay "$SSE_OVERLAY"` to both `pin41.py build` and `local41.py`. Keep the HTTP library ABI compatible with the selected graph build.

The low-memory reference graph also disables eager model mmap prefetch in `llama_model_base::load_tensors` in `src/llama-model.cpp`. It passes `false` in `ml.init_mappings(false, use_mlock ? &pimpl->mlock_mmaps : nullptr)`. Preserve this in a low-memory reference build. The launcher requests mmap and lazy loading. The active file cache, memory pressure and available host capacity still affect startup and request time.

## Start and compare

The build profile pins the actual libraries. Create a local model receipt against independently obtained SHA-256 values. The command reads both complete model files and can prime their file cache.

```bash
python3 -B pin41.py weights --model "$MODEL" --model-sha "$MODEL_SHA256" \
  --ple "$PLE" --ple-sha "$PLE_SHA256" --output weights.json

base=(
  --engine "$BUILD/bin" --profile engine.json --upstream "$STRATA_SRC"
  --model "$MODEL" --ple "$PLE" --weights-receipt weights.json
  --threads 4 --context 256 --suite multi
)
python3 -B local41.py --arm cpu --run cpu-a "${base[@]}" --check-only
python3 -B local41.py --arm cpu --run cpu-a "${base[@]}"
```

The hybrid arm uses an external device controller's approved window. Its config file starts with the absolute path to the same model used by `--model`. Native dependency directories can be passed with repeated `--native-lib-dir` options.

```bash
python3 -B local41.py --arm hybrid --run hybrid-b "${base[@]}" \
  --controller-window "$WINDOW" --provider "$PROVIDER" \
  --provider-config "$PROVIDER_CONFIG" --layers "$LAYERS" \
  --native-lib-dir "$NATIVE_LIB_DIR" --native-lib-dir "$XRE_LIB_DIR"
```

Use `--api-port` and `--engine-port` to select distinct unprivileged loopback ports. `--suite serve` runs the services in the foreground without automatic requests. The optional `--cache-map` can be specified in both arms. Only the hybrid arm accepts `--rowwise`, which sets `K2RT41_ROWWISE=1` for a graph built to support it, and `--trace`, which sets the diagnostic `K2RT41_TRACE=1`.

```bash
python3 -B measure41.py --replay cpu-a --output cpu-replay.json
python3 -B measure41.py cpu-a hybrid-b hybrid-c cpu-d --output paired.json
```

Replay checks raw SSE against the timestamped events and native sampled IDs. Compare identical launch settings and requests. Decode ratios additionally require identical sampled IDs. Native TPOT divides decode duration by the number of sampled-token intervals, including the interval to EOS when present. TTFT ends at the first visible non-whitespace content. Process resource and device-ABI evidence remain in each run. The external controller supplies entity-level device queue and release evidence.

## MAIN42 service workloads

Replace `local41.py` and `measure41.py` together. The original `paired` and `steady` workloads and historical replay format are supported.

```bash
# One independent English and Chinese request per completion cap.
python3 -B local41.py --arm cpu --run cpu-sustain "${base[@]}" \
  --context 512 --suite sustain --sustain-limits 128 256 --suite-timeout 900

# Two requests per rung. Use the same --reuse-prefix setting for compared arms.
python3 -B local41.py --arm cpu --run cpu-ladder "${base[@]}" \
  --context 8448 --suite ladder --ladder-targets 128 512 2048 4096 8192 \
  --ladder-max-new 12 --reuse-prefix --suite-timeout 1800
```

Sustain prompts naturally request long answers with EOS enabled. A request passes when the native ledger records the selected number of content tokens and terminates at the requested limit. Early EOS is kept as a failed acceptance with its real length and timing. A deadline or request error stops the sequence, preserves the partial evidence, and marks later requests as unstarted. The suite deadline starts after both services become ready. Startup and shutdown use their own time limits.

Each ladder rung has a short answer drawn from two values in the first and last lines of the same document. The launcher constructs both prompts at the exact requested length with the installed Strata tokenizer and template. The on-wire token count must confirm that length. A reuse run verifies a positive native hit within the actual shared prefix on the second request. With reuse disabled, both requests must report zero hits. The first request at a new rung can reuse at most the common tokens with the preceding prompt. The default 8192-token rung requires context above 8192 to fit the short reply and Strata's eight-token margin. Select individual rungs when the controller's wall budget is tight.

The extra measurements include content-token interval P50 (median) and P95 (nearest rank) derived from native bridge sample reception times. EOS is excluded because the MAIN41 bridge does not record its individual reception timestamp. The original engine TPOT and wall throughput remain in the summary with their own counts. Per-request process observations record RSS, swap, minor and major page fault deltas, and Linux process storage I/O byte deltas. Reported request peaks are sampled at 250 ms plus both boundaries. The underlying process counters are retained in `resources-before.json`, `resources-after.json` and the suite-level `resources.jsonl`. These measurements include the service processes and exclude unrelated host activity. The original HTTP SSE, bridge trace, request, resource snapshots, and suite plan are used by replay.

`--cpu-timing` retains the original setting. `--profile42` enables the MAIN42 graph profile and `--route-hist` adds its routed expert histogram. The histogram requires `--profile42`. `--embed-advice` enables MAIN42 token-embedding row advice. The hybrid-only `--layer-types` binds a subset of the configured layers to their exact newly supported types, e.g. `--layers 3,7,37 --layer-types 3:iq2_s,37:iq3_xxs`. Use these flags with a matching MAIN42 engine and provider. Omit the flags for an original MAIN41 run.

## Licenses

The package code follows the K2RT Apache-2.0 license. The SSE patch contains small source anchors from llama.cpp and preserves the ggml authors' MIT notice. Strata remains an external MIT-licensed dependency. This package includes the two upstream license notices and contains no upstream checkout, binary libraries, wheels or model files. [K2RT license](LICENSE) · [llama.cpp MIT notice](licenses/llama.cpp-MIT.txt) · [Strata MIT notice](licenses/Strata-MIT.txt)
