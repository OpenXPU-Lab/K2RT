# MAIN42 opt-in pure MoE layers

Apply these files under `examples/main41/native/` in the K2RT repository. The MAIN41 build, resident backend, public C ABI, layout, cache parser, and provider17 sources remain available at their existing paths. The extension adds a second shared library with the same three `k2rt41_*_v1` entry points. A matching application graph must explicitly select the supported layer format.

L3 and L28 use Q8_K with IQ2_S ID18-R, MAC17 and Fold20 by default. `K2RT42_IQ2_FOLD=21` selects Fold21 and requires the owner to prove every immutable loaded half-bank against the same pinned ROM and MAC. L37 uses the IQ3_XXS tile98 candidate and its own fold and ROM. The published metadata qualifies its source and CPU mock, not an actual device run. Mixed-format layers and adaptive substitution are outside this interface.

Original weights keep the same slots and allocation sizes. Repacking at model load pairs Gate and Up for each 128-expert half. Each active call submits 52 commands and waits once in the same owner. X and H must belong to the admitted finite Q8_K input domain. Wire accounting includes separately read 576 B of encoder status and a checked 8,192 B output. The original 17 IQ3_S layers retain 52 commands and four waits. Extra pure layers are disabled unless selected in a new plan and by the graph.

## Build, using independently admitted inputs

`device42/tensor/` carries the seven extension kernel sources. `device42/build_images.sh` uses the repository `tools/kl1/build_kernel.sh` and `tensor/kl1_rows12/common.h`. Run it in the matching cross-build container with the repository mounted at `/src`. The SDK argument must be the authorized archive accepted by that existing helper. Build twice into different new directories and compare the linked ELF and raw image bytes. The asset preparer verifies the actual ELF and raw images, the pinned loader padding, and the two ROMs derived from independently supplied compact GGML tables. The checked IQ2_S compact table holds four 2-bit selectors per byte and the columns expand to 8, 25 or 43. The IQ3_XXS input is its existing 1,152-byte grid/sign table.

```sh
cd examples/main41/native
bash device42/build_images.sh "$SDK" "$LINKED_A"
bash device42/build_images.sh "$SDK" "$LINKED_B"
python3 -IB device42/prepare_images.py --linked "$LINKED_A" \
  --iq2-grid "$IQ2_S_COMPACT" --xxs-grid "$IQ3_XXS_TABLE" --out "$EXTRA_ASSETS"
python3 -IB stage_main42.py --devices "$DEVICE_MAP" --devices-sha256 "$DEVICE_MAP_SHA256" \
  --main41-assets "$MAIN41_ASSETS" --extra-assets "$EXTRA_ASSETS" --out "$NEW_PLAN" --layers 3
sh build_main42.sh "$NEW_PLAN" "$PRIVATE_PROVIDER_ROOT"
```

`$MAIN41_ASSETS` is the admitted baseline package described in the existing README, including the original combine kernel. The newly built `libk2rt42.so` links to `libk2rt-v04-native17.so` with `K2RT_Q414_1.0`. `provider17/build.sh` remains the external ABI preparation entry point. Keep model and deployment paths private. The config is the existing absolute model-path file, with the generated `assets/` contents beside it. Use the original three Native flags and owner lifetime rules. When using the MAIN42 graph overlay, add layer `3` to `K2RT41_LAYERS` and set `K2RT42_LAYER_TYPES=3:iq2_s` for a single-layer test. Use `--layers 3 28 37` and explicit corresponding graph types only after numerical admission for every selected lane.

## Offline verification

`sh tests/run_main42.sh` stages public provider headers and runs the source-only metadata, dynamic bank resolution and owner failure tests with mock provider functions. No SDK, model data or device is required. To use an already verified provider header source tree, pass the absolute tree to the test script. Inspect `deployment/pure-layers42.json` for the path-free model/slot contract and all kernel, padding and ROM identities. `manifest42.json` records the files in the extension overlay.

The overlay ships source and pinned metadata. It contains no device images, host binaries, runtime configuration, model tensors, or private SDK.

## Optional 17-layer Q8_K recovery build

The recovery build keeps the original 17 selected IQ3_S layers and uses the same original data and ELF images. With `--layers` and no additions, the stage needs only MAIN41 assets. This produces a separate library alongside the 20-layer library and the original MAIN41 build.

```sh
python3 -IB stage_main42.py --devices "$DEVICE_MAP" --devices-sha256 "$DEVICE_MAP_SHA256" \
  --main41-assets "$MAIN41_ASSETS" --out "$RECOVERY_PLAN" --layers
K2RT42_Q8_RECOVERY=1 sh build_main42.sh "$RECOVERY_PLAN" "$PRIVATE_PROVIDER_ROOT"
```

The output is `libk2rt42-recovery.so`. Set `K2RT41_LIB` to that path and retain only the original 17-layer graph list. Clear `K2RT42_LAYER_TYPES` for this configuration. The recovery applies only to an otherwise rejected, nonzero X or H value below `2^-40`. It requires the original legal signed peak to be unchanged in each K256 block and proves that every affected value produces Q8_K zero with the same rounded scale. The device still receives data in its original admitted range. Negative zero already present is preserved. H is uploaded again only on a successful proof, adding exactly 16,384 B. Each affected block's device readback verifies the zero codes and original scale. `K42 q8_domain` reports affected words, actual added upload bytes and any rejected H rows.

`tests/run_main42.sh` covers both layouts and the recovery proof. `python3 -IB verify_main42.py` checks the overlay source seal. Pass `--repo` to also pin the existing repository files used by the build.
