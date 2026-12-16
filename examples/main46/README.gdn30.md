# MAIN46 GDN30 and Native17 capacity extension

This source-only overlay applies to public K2RT revision 2dcc4b0. It contains the 30-layer Native17 operator, the repaired GDN image table, optional state reuse and sampling, CPU replay, and an independently buildable 64-program Provider17 variant. The graph keeps GGML's per-sequence R/S cache as the source of truth. This overlay contains no model tensors, linked images, binaries, SDK sources, device access configuration or capture payloads.

## Offline reproduction

Run from the patched public tree. The operator tests do not need a model, SDK or device.

```sh
bash examples/main46/native/check_gdn.sh .
bash examples/main46/native/weights/build.sh . NEW_PACK_BUILD
python3 -IB examples/main46/native/weights/pack_stream.py MODEL.gguf NEW_PACK_BUILD/gdn46pack-a.so NEW_PACKED \
  --expected examples/main46/native/weights/expected.json
```

For the established KL1 compiler workflow, mount this public tree at /src and provide the approved SDK archive and the two pinned head loaders. Then run:

```sh
bash /src/examples/main46/operators/gdn30/build_images.sh /src SDK_ARCHIVE HEAD_LOADERS NEW_GDN_IMAGES
bash examples/main46/native/build_gdn.sh . NATIVE17_SO ADMITTED_M4_IMAGES BASE_ASSETS NEW_GDN_IMAGES/admitted NEW_PACKED NEW_NATIVE
K2RT46_BUILD_CAPTURE=1 bash examples/main46/graph/build_gdn.sh MATCHING_LLAMA_CHECKOUT NEW_GRAPH
```

The graph build requires the same pinned checkout as MAIN46. Replace 1 with 0 or omit K2RT46_BUILD_CAPTURE for a build without the sampling hook. The native stage binds the existing Q6 head quantizer and projection handles for GDN rather than registering them again. BASE_ASSETS supplies the original MAIN46 model-independent pinned images/constants; no data path is inferred. Put the absolute path of the approved model into a local config file inside NEW_NATIVE/assets. Supply that config and the libk2rt46-gdn.so path to the existing MAIN46 launcher.

K2RT46_GDN_CACHE_UPLOAD=1 enables byte-checked M1 state reuse. It compares the authoritative GGML R/S words against the last successful private snapshot for the same layer and owner generation. A hit saves 2,195,456 H2D bytes per layer, with the same launches, waits, and final D2H. Leave unset for the original state upload path.

## Precision diagnostics

With an isolated request process, set K2RT46_GDN_CAPTURE to a new empty private directory and create arm after warmup. Capture selects the first single-row graph beginning at L0. K2RT46_GDN_CAPTURE_LAYERS accepts 3 or 30 and defaults to 30. Raw outputs remain local. The evaluator takes the original model, matching GGML headers, and pinned CPU libraries explicitly. Generate an external JSON map from every capture basename to SHA-256 before replay.

```sh
python3 -IB examples/main46/eval/eval.py CAPTURE NEW_RESULT --capture-pins PINS.json \
  --model MODEL.gguf --ggml-headers GGML_HEADERS --cpu-libs CPU_LIBS
```

The CPU reference consumes the captured R/S words, and compares Y and both next states against independently computed GGML CPU4 outputs. It keeps the existing gates. out_probe_apply.py optionally instruments a new staged Provider build for L8/L17. After warmup, set K2RT46_GDN_OUT_PROBE to its dedicated armed directory and keep the existing boundary capture active for the same request. Extra downloads are included in the Provider's transfer ledger. inspect_out.py compares the captured Out mid and actual packed Q8 digits. out-boundary.json documents the two original rounding-boundary residuals; inferred digits and physical code reads are distinct evidence.

## Provider64

The optional provider64/build.sh stages the existing private-ABI wrapper from public sources and applies the reviewed patch. It requires the approved combined XRE headers, stock XRE ELF and stock Rust owner DSO, supplied locally. The resident program limit is 64 per domain using two code allocation contexts on the original PD and stream. Data slots remain 32; graph preparation uses a separate registry. provider64/test.sh uses a local CPU mock and the archived 32-slot baseline to verify boundary behavior and identical versioned exports. The extension must qualify on the real XRE before any deployment that exceeds the prior registration cap.

The source overlay reproduced all 18 pinned loaders (16 cold rebuilt, two shared head loaders checked), linked the complete GDN provider, and passed the 30-layer mock with both parities, state-cache regression and capture smoke checks. The independent precision ledger in eval covers prior device component evidence. A new whole-model correctness or timing result requires its own real execution evidence.
