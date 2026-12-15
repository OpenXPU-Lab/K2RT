# MAIN43 resident IQ3_S owner

This additive example uses the MAIN41 native provider17 build and the MAIN42 graph bridge. It retains the same 17 IQ3_S layers and original 6/11 PD placement. Other tensors remain with the CPU graph. The two plugins share the MAIN41 public ABI.

- **slim** keeps packed IQ3_S weights resident and maintains eight decoded expert slots per layer. A row uses 52 minus twice the number of valid hits, with four waits.
- **full** converts each expert at startup to lossless W/S/D and uploads it directly to its final view. Each row uses 36 launches and four waits. The PD1 allocation order includes workspace placement before the tenth weight bank to preserve the tested 4 GiB aperture boundary.

## Host CI

From the repository root, on Linux with Python 3.10+, a C++17 compiler, and standard GNU tools:

    sh examples/main43/native/tests/run.sh

This stages the public provider headers, checks both generated plans against their tested SHA-256 values, syntax-checks both owner variants, and runs the dispatch mock with UBSan at O0 and O3. It requires no model, XRE libraries, or device.

## Build

Build the provider with the existing examples/main41/native/provider17/build.sh. Use the pinned MAIN41 image and constant inputs documented in examples/main41/native/README.md. Generate the plans and stage the assets into a new directory:

    python3 -IB examples/main43/native/plan43.py --out "$PLAN_ROOT" --main41-assets "$MAIN41_ASSETS"
    sh examples/main43/native/build.sh slim "$PLAN_ROOT" "$PROVIDER_ROOT"
    sh examples/main43/native/build.sh full "$PLAN_ROOT" "$PROVIDER_ROOT"

The build writes libk2rt43-slim.so and libk2rt43-full.so under the staged provider lib directory and validates the provider SONAME and symbol version. Source and plan identity are reproducible. The ELF hash depends on the compiler and linked provider.

Place a local config file beside the staged assets. Its first line is the absolute GGUF path for the pinned model used by the original 17-layer plan. Use the existing MAIN42 graph bridge with the original 17-layer allowlist, absolute K2RT41_CONFIG pointing to that file, and absolute K2RT41_LIB pointing to the chosen plugin. Startup verifies the raw tensor hashes before the owner becomes ready. The library checks actual allocation apertures, queue state and report totals. Host checks do not replace device admission and live verification.

The GGML-LICENSE file covers the GGML codebook material used by src/wsd43.cpp.
