# Rebuilding the 17-layer Strata path

This guide covers the 17 original IQ3_S layers, the two-domain Q6_K
head, and the CPU graph for the other 23 routed layers. The grouped
callback packs four hits within at most eight rows. The M1 route remains
available. The M32 and Native96 research paths and the additional mixed
layers are outside this build. The model uses fused GDN projections.
Use the pinned graph revision below. A generic split-projection loader
cannot consume those tensors.

## Build inputs

| Role | Required input |
| --- | --- |
| Engine | Local llama.cpp Git objects at `0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4`. Obtain the matching engine graph overlays. The build exports the committed tree. |
| Strata | Checkout at `a88dd186889428aff77f9c1d2ad24974d06e2957`, including `terminal/serve` and `terminal/tools`. Retain matching offline Jinja2, MarkupSafe and regex wheels with SHA256SUMS. The original Jammy wheels use CPython 3.10. |
| Launch and replay | `runtime/strata`, `frameworks/ggml/model/strata_inputs.py`, `compiler/gguf/{__init__,index}.py` and the adjacent [loader](loaders.py) and [asset manifest](assets.sha256). Run from this tree with its paths intact. |
| Model | Complete immutable Qwen4-35B-A3B GSQ-RCO IQ3_XXS trunk and separate ngram BF16 PLE at distribution revision `5ad37d0645bfce69cab202c1077fad1243e25bed`. Expected lengths are 15,537,914,144 and 40,960,917,696 bytes. Keep the original file receipt and the source header records. Header prefixes cannot supply weights. |
| Q414 link | Keep `backends/kl1/v04/{abi17.py,provider.h}` and `include/{k2rt.h,k2rt_buffer.h}`. The owner supplies the approved Q414, Rust and XRE libraries and independent identities. |
| Provider | This directory, `../host/wsd43.h`, `../../stream_batch.h`, `../../native_weight.h`, `include/k2rt41_op.h` and one checked PIC weight archive. Keep the model plan and Q6 owner constants with this source. |
| Base assets | The authenticated 17-file padded loader and constant set checked by [loaders.py](loaders.py). |

Retain the repository and upstream licenses and original evidence with
these inputs. The current profile uses the direct trunk with a separate
PLE. It does not use a cache map, an extension plan or an old deployment
grant. File names alone cannot identify the approved images or provider.

### Shared archive inputs

The [shared build](../../build.sh) is the single packer build. Retain
the [archive sources and notices](../../packers/README.md) listed in
[the manifest](../../packers/SHA256SUMS), relative to native/kl1.
They include the WSD source in iq/host, the original NativeWeight
implementation and both host tests. The standard archive build needs
no checkout of historical experiments. The engine, Q414 and loader
builds still have the separate inputs listed here.

Keep this closure while rebuilding the archive. Do not compile another
WSD object into the plugin. The historical private build had a different
native_weight source revision. Matching owner sources and images alone
does not qualify a replacement binary.

## Reuse a retained asset set

The portable asset tool needs only Python 3.10+, [loaders.py](loaders.py)
and the adjacent [assets.sha256](assets.sha256). Run
`python3 -IB loaders.py --check DIR` to verify the 17 installed files
without a compiler, checkout, model or device. The pinned set totals
272,128 bytes. The optional `--bundle BASE EXTRA M4 NEW_DIR` command
takes six padded base images and four constants from BASE, two padded
Q6 images and Fold43E from EXTRA, and four padded row images from M4.
If one authorized directory contains all 17 inputs, pass the same directory
for BASE, EXTRA and M4. No other entries are copied. The output must be
new. Record its verification result before creating the machine-local
model.path. Keep the original six ELFs separately for provenance.

These files cover the resident owner's images and constants only.
For a retained deployment, the owner must also verify the exact plugin,
its Q414, Rust and XRE dependencies, the eight engine files, the Strata
checkout and wheels, the model pair and the matching launch inputs.
A verified asset directory does not qualify a rebuilt DSO.

## Link only with a retained Q414 library

This standalone Bash recipe builds the resident plugin and stages its
17 runtime files. Use an offline Linux x86-64 host with AVX2, GCC/G++ 11,
binutils, UBSan, OpenSSL 3 and Python 3.10+. Use LF files. Preserve the
repository layout for these public inputs:

* `native/kl1` with the shared archive inputs above and the resident sources
* `backends/kl1/v04/abi17.py` and the original 16-argument `provider.h` beside it
* `include/k2rt.h`, `include/k2rt_buffer.h` and `include/k2rt41_op.h`

No examples, Git checkout, SDK headers, model files or engine are needed
for this step. Set `D` to a new absolute directory outside the source tree
on an executable filesystem. Set `ASSETS` to the retained asset directory.
Set `Q414_SO` to the absolute library path. Verify its digest and those of
the adjacent `libk2rt.so` and `libxpurt.so.1` against the independent owner
receipt before linking. Mount all inputs read-only.

```bash
set -euo pipefail
umask 077
export LC_ALL=C
unset LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT
mkdir -- "$D"
A=$PWD/native/kl1/iq/resident
Q414_SO=$(realpath "$Q414_SO")
LIB=$(dirname "$Q414_SO")
python3 -IB backends/kl1/v04/abi17.py --headers "$D/q414-source"
python3 -IB "$A/loaders.py" --check "$ASSETS"
compile_iq_weights() { g++-11 -march=haswell -fno-fast-math -ffp-contract=off "$@"; }
export -f compile_iq_weights
CXX=compile_iq_weights bash native/kl1/build.sh "$PWD" "$D/weight"
W=$D/weight/libk2rt-native-weight.a
CC=gcc-11 CXX=g++-11 bash "$A/build.sh" "$D/q414-source" "$W" "$D/link" "$Q414_SO" "$ASSETS"
python3 -IB "$A/loaders.py" --bundle "$ASSETS" "$ASSETS" "$D/link/assets" "$D/assets46"
LD_LIBRARY_PATH="$LIB" ldd -r "$D/link/libk2rt46.so" >"$D/deps.log" 2>&1
cat "$D/deps.log"
if grep -E 'not found|undefined symbol' "$D/deps.log"; then exit 1; fi
for name in "$(basename "$Q414_SO")" libk2rt.so libxpurt.so.1; do
    grep -F "$name => $LIB/$name " "$D/deps.log"
done
```

The header tool uses the shared 17-argument conversion and adds the
aperture probe declaration only for this resident interface. It checks
all three output digests before creating the directory. The link script
independently checks the original three pins, Q414 versions and exports.
Missing, altered or linked input headers and existing output directories
are rejected. Keep image provenance and owner approval separate from
this link result.

## Prepare the runtime directory

Use the compatible engine bin directory, the approved Strata source, offline
wheels and the matching model pair. The link recipe above stages the provider
and its checked asset set. Set `CONFIG` to the `model.path` file next to
those assets. Point `PROVIDER` at the linked plugin and `Q414_LIB` at the
directory containing its Q414 dependencies.

```sh
S=$PWD/runtime/strata
realpath "$MODEL" > "$CONFIG"
python3 -IB "$S/pin41.py" build --engine "$BIN" --output "$D/engine.json"
python3 -IB "$S/pin41.py" weights --model "$MODEL" --ple "$PLE" --output "$D/weights.json" \
    --model-sha "$MODEL_SHA" --ple-sha "$PLE_SHA"
```

## Owner preflight and acceptance

Use the same full model identity on the CPU control and candidate.
XRE_LIB_DIR contains the matching XRE runtime dependencies. Record the
independent build and image checks separately. `--check-only` reads the
entire model pair, but exits before opening a port, loading a provider
or creating an execution session.

```bash
common=(--engine "$BIN" --upstream "$STRATA" --wheels "$WHEELS" --profile "$D/engine.json"
        --model "$MODEL" --ple "$PLE" --weights-receipt "$D/weights.json" --qwen4-native17
        --suite serve --engine-port 23062 --api-port 23063 --threads 4 --context 4096
        --startup-timeout 360)
hybrid=(--arm hybrid --provider "$PROVIDER" --provider-config "$CONFIG"
        --native-lib-dir "$Q414_LIB" --native-lib-dir "$XRE_LIB_DIR"
        --layers 7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39)
python3 -IB "$S/local41.py" "${common[@]}" --arm cpu --run "$D/cpu" --check-only
python3 -IB "$S/local41.py" "${common[@]}" "${hybrid[@]}" --rowwise --run "$D/rows" --check-only
```

Only the original controller can authorize execution. The controller
provides its fresh window, process supervision and health and retirement
checks. Its hybrid command uses the second argument vector without
`--check-only`, with `--controller-window "$WINDOW"` and a new run path.
Omit `--rowwise` for the M1 control. A window string alone grants nothing.
Keep measured arms separate from diagnostics. Verify the model and PLE,
all eight slots, original accumulation order, output quality, complete
request ledger and actual selected path before comparing any timings.
Use the original strict judge
and retain failures. Staging and source checks alone do not demonstrate
a working model or any performance change.
