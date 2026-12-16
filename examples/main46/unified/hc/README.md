# MAIN46 clean HC40 and QSA build

This source-only increment continues public K2RT revision 2dcc4b0b81e06ef73515fd890df7592ecd3594da after wide, overlap and `gdn_stage.py`. It expects an isolated stage with `src`, `assets`, and `provider`. The build does not start an engine, change running configuration, or request a device.

| Input | Contents |
| --- | --- |
| `K2RT_ROOT` | Public MAIN46 checkout with unified weight packers |
| `STAGE` | Public wide/overlap/GDN source, assets and Provider17 headers |
| `NATIVE17_SO` | Reviewed 64-program runtime, SHA-256 `edc16912366dc53564c9985c5790c8a74406953ba0404718d1c6f630f2c1a3fa` |
| `MODEL_GGUF` | Caller-supplied read-only model matching the fixed source index |
| `HC_LOADERS`, `SHARED_LOADERS` | Admitted HC/shared image-build outputs, including padded `.bin` and original `.elf` files |
| `QSA_SOURCE`, `QSA_LOADERS` | Source-only QSA increment with seal `05b6cf58daaaa21a59047f7766771fa022d2539cfc03f0c3ab2cb5acb068098f`, plus the two admitted loaders |

Build the HC and shared loaders locally using the approved toolchain archive. Each script cold-builds twice and verifies the original ELF, raw code and padded loader hashes before publishing the `loaders` subdirectory.

```sh
bash operators/hc/build_images.sh K2RT_ROOT SDK_ARCHIVE NEW_HC
bash operators/shared/build_images.sh K2RT_ROOT SDK_ARCHIVE NEW_SHARED
```

For QSA, run the public `examples/main46/operators/qsa/build_images.sh COMMUNITY_CHECKOUT XTDK_ARCHIVE NEW_QSA`. Copy its padded `matmul.loader.bin` and `softmax.loader.bin` to `QSA_LOADERS/matmul.bin` and `QSA_LOADERS/softmax.bin`, respectively. The QSA stage checks both loader hashes.

```sh
bash build_unified.sh K2RT_ROOT STAGE NATIVE17_SO MODEL_GGUF \
  NEW_HC/loaders NEW_SHARED/loaders QSA_SOURCE QSA_LOADERS
```

Provide the matching local runtime dependencies in the library search path before build verification. The script uses the unified C++ Q8_0 packer to stream 320 model ranges and verify all 520 result planes before exposing the weight directory. It generates the C++ placement include for the 22/18 split, adds HC and QSA after GDN, links two byte-identical Provider DSOs, and emits `unified.sha256` and both stage receipts. The linked Provider is `STAGE/libk2rt41.so`.

`owner-hc46.inc` holds two owner-local arenas. HC and shared reuse scratch within one domain while the owner worker is exclusive. HC40 binds six images per domain. The joint build enforces the 56-program policy, leaving eight resident slots. QSA's subsequent two PD0 bindings use the same counters. Control leaves HC40 off. Candidate selection requires the existing explicit runtime flags.

For the unified graph, apply the public MAIN46 wide and GDN graph patches to the matching llama checkout and configure it using the existing MAIN46 CPU build. Then run:

```sh
bash build_unified_graph.sh STAGED_LLAMA_SOURCE CONFIGURED_BUILD QSA_SOURCE \
  FORMAL_HC_POST_SO NEW_GRAPH
```

The graph wrapper applies HC40, the QSA selector with explicit physical-panel dimensions, and the reviewed eight-row QSA ceiling. It links the graph DSO and verifies formal HC_POST SHA-256 `9cb31d07d42f07dc6028134aff39b5cc75bcad8b3fc54fcbfe9c6c518cb45126`. CPU POST, M>1 HC/shared CPU execution and the existing L39 crop remain in the graph. Grouped routed and GDN retain their original runtime gates.

The increment contains source, fixed range metadata and hashes. Model tensors, compiled images, SDK contents, machine IDs, historical window configuration and live runtime binaries are external inputs.
