# Local Strata streaming with a Qwen4 llama-server

Run the actual Strata frontend and one llama-server on the same Linux host. Strata renders the chat template from the selected model and talks to the llama-server native completion stream through a resident-process adapter. Both listeners default to loopback ports 18142 and 18140. Each run has its own directory and process groups. The short suite captures one English and one Chinese request. The multi-turn suite uses the real first reply in the next prompt in each language.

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

## Licenses

The package code follows the K2RT Apache-2.0 license. The SSE patch contains small source anchors from llama.cpp and preserves the ggml authors' MIT notice. Strata remains an external MIT-licensed dependency. This package includes the two upstream license notices and contains no upstream checkout, binary libraries, wheels or model files. [K2RT license](LICENSE) · [llama.cpp MIT notice](licenses/llama.cpp-MIT.txt) · [Strata MIT notice](licenses/Strata-MIT.txt)
