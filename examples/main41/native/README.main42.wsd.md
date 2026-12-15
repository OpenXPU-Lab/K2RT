# MAIN42 decoded expert-weight reuse

Apply this additive increment after the MAIN42 native overlay under `examples/main41/native/`. `build_wsd42.sh` uses its WSD dispatch header consistently when compiling the resident backend and the reused shared adapter. Keep the existing `build.sh` and `build_main42.sh` entry points for their respective profiles.

Generate an original-layer-only plan by passing `--layers` with no additions to `stage_main42.py`. Use the original 17-layer graph list and the pinned MAIN41 assets. The C++ build rejects any plan with additional expert layers.

```sh
python3 -IB stage_main42.py --devices "$DEVICE_MAP" --devices-sha256 "$DEVICE_MAP_SHA256" \
  --main41-assets "$MAIN41_ASSETS" --out "$WSD_PLAN" --layers
sh build_wsd42.sh "$WSD_PLAN" "$PRIVATE_PROVIDER_ROOT"
sh tests/run_wsd42.sh
```

Set `K2RT41_LIB` to the resulting `libk2rt42-wsd.so`. The same resident owner keeps separate eight-slot decoded GU/Down storage for each original IQ3_S layer. The existing workspace pools cover all sections. The validated layout uses workspace offsets below 103,995,136 B on PD0 and 175,757,056 B on PD1. Only the previous successful row of each layer is considered for reuse. Both source weight views, the physical domain, layer, session and storage identity must match. Misses use free slots after all hits have been reserved. The Q8_K zero-equivalence recovery is retained. The route order, output, four waits and validation gates are the same as the recovery profile.

Each completed callback has `52 - 2*hits` launches. `K42 wsd layer=<n> pd=<p> hits=<h>` follows the corresponding `K41 layer=` row, including cold rows. With zero hits the row launches 52 commands, and with eight hits it launches 36. A failure invalidates cached identity before reuse and the resident session retains its ordinary retirement contract. The public mock exercises cold, reordered, partial and full hits, both raw expert views, distinct device and owner identity, and submission/preflight failures. Interpret any performance claim using the separate end-to-end device receipts for the actual workload.
