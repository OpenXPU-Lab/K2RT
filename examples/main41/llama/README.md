# Rebuild the MAIN41 rowwise Qwen4 graph

Use a local llama.cpp Git checkout at b13326, commit `0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4`. The Linux x86-64 build uses Python 3.10+, Git, CMake, Ninja and a C/C++ compiler. The reference target uses glibc 2.35 and supports AVX2, F16C, FMA, BMI2 and SSE4.2.

```bash
python3 -IB check.py --source "$LLAMA_SRC"
bash build.sh "$LLAMA_SRC" "$NEW_BUILD_ROOT" --sse
```

`check.py` reads the original Git blobs and replays the locked patch in a temporary tree. It checks the source lock, the original patch bytes, the upstream SHA-256 for every changed file and the final SHA-256 for all five changed files and four added headers. Pass `--sse-patcher ../strata/apply_server_patch.py` to check the additional server patch offline. For a workspace with a nested export, use `../strata/export/apply_server_patch.py`.

`build.sh` exports a clean tree from the pinned commit into a new build directory and runs the same verification before compiling. Its `--sse` option applies the sibling Strata SSE patch after the graph patch. The SSE patch only touches `tools/server/server-context.cpp` and retains the full sampled-ID ledger in native completion streams. Use it for both Strata comparison arms. For a graph-only build, omit `--sse`. Build both patches together for a shared engine directory.

The build records verified sources in `source-verified.json`. Engine files are in `build/bin`, and their hashes are in `engine-sha256.txt`. A clean rebuild uses the upstream link settings. The archived research build inherited a static vendor-hash link from an earlier experiment, so source verification and the new engine hashes are the reproducibility checks for this package.

Hybrid operation uses an external provider implementing `abi41.h`. Set `K2RT41_LIB`, `K2RT41_CONFIG`, and `K2RT41_LAYERS` to load it. `K2RT41_ROWWISE=1` opts selected IQ3_S layers into rowwise prefill. `K2RT41_CACHE` can point to a verified local mmap overlay map. The CPU comparison uses the same rebuilt engine and SSE patch with the provider variables unset.
