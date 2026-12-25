# Resident Strata adapter

Stage `local41.py`, `measure41.py`, `combined42.py`, `prepare_cpu.py`,
`stream_bridge.py` and `bridge_protocol.py` together. Include `pin41.py` for
profile or weight preparation. The same files support package imports and
standalone scripts under isolated Python. See the [upstream licenses](licenses/).

The owner supplies the compatible engine, model, separate PLE, profile and
authorization. New receipts bind the actual staged scripts, including
`combined42.py` for every suite. Keep earlier source and engine receipts
with their original builds. The historical main41 launcher is unchanged.
The existing hybrid provider and explicit layer controls still apply.
The adapter never adds layers based on metadata alone.

Use `validate_weight_receipt(path, model, ple, True)` in
`runtime.strata.local41` with resolved paths for a fresh full-file check.
Pass that result directly to the GGML frontend's `strata_inputs` for
directory inspection. A stored JSON summary or a size-only check cannot
establish fresh verification. Keep the prediction tail out of trunk routes.

Offline checks from the repository root use
`python -BS -m unittest runtime.strata.test_weights runtime.strata.test_native17 runtime.moe.test_strata`
These checks run with host fixtures.

## Optional original Qwen4 plan

In a full checkout with the GGML frontend, add `--qwen4-native17` to
the owner's original arguments on both CPU and hybrid arms. This
implies `--verify-weights` and reads both entire files even with
`--check-only`. The latter exits before binding ports or launching
processes. This mode requires the direct core and separate PLE. It
excludes cache maps and extension layer types. Keep the original
hybrid selection
`--layers 7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39`.
The CPU control has no provider or layer selection. The flag leaves
`--rowwise` under caller control. Pair comparison requires the same
inspection report on both arms. No new provider can be authorized by
passing this check. In particular, the fused projection directory
requires the corresponding Strata engine and cannot be assumed to
work with a loader expecting split projections.

The standalone files retain the original arguments without this
option. The optional full checkout path also needs
`frameworks.ggml.model.strata_inputs` and `compiler.gguf.index`.


The explicit hybrid check validates all 17 image and constant files next to
the provider config, and includes the shared asset verifier, manifest and provider hashes in its
report. Follow the [source and asset rebuild steps](../../native/kl1/iq/resident/REBUILD.md).

Write the absolute GGUF path in the first line of the Native17 provider
config, terminated by LF or EOF. The Linux owner uses the path bytes up to
LF. The explicit preflight rejects CR and NUL before reading the weights.
With `--qwen4-native17 --check-only`, inspect `engine_environment` for the
effective library path, hybrid layers, diagnostic flags and
`K2RT41_ROWWISE`. The latter is absent for the M1 control and equals
`"1"` when requested. These are launch settings. Verify actual row hits
separately during authorized execution.

## Distribution

The adapter follows the [K2RT license](../../LICENSE) and [NOTICE](../../NOTICE).
Keep the [ggml MIT notice](licenses/llama.cpp-MIT.txt)
with the SSE patch and the [Strata MIT notice](licenses/Strata-MIT.txt)
with Strata. The engine checkout, Strata, wheels and model files come from
the authorized owner and have independent terms.
