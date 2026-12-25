# K2RT native Common Q4 adapter

[Build the joint Dense and KV owner](STACK.md). Use one Rust library, one Dense DSO and the original projection bindings. The older standalone commands below remain available for compatibility.

## Device views and model ownership (MAIN56)

The original 1.0 interface below remains available. Version 1.1 adds `plan_device`, `open_device`, `run_device` and a scoped workspace borrow. Version 1.2 adds root leases, checked offsets, guards and retirement backed by the Rust pool. Request the exact table size for the desired minor version. Keep each token and all its borrowers on the owning thread. The storage stays live through the last fence.

The separate [model table](k2rt_model_q4.h) owns an attached Common object after successful transfer. The caller keeps the backing allocation. Repacking changes the generation and invalidates previous views. [Group submission](group56/roots56/public/) borrows the same workspace, performs generation and overlap checks, and preserves graph order. See the [frontend build](../../frameworks/ggml/kl1/README.md) and hardware review for tested combinations and exclusions. These entry points do not authorize device use.

`k2rt_dense_q4.h` exposes a C11 ABI for one synchronous K200 PD0 context. The callers supply row-major F32 activations and canonical first-dimension Q4_0 blocks with the underlying projection name. Weights are output-channel-major and each 32-element block occupies 18 bytes, starting with a little-endian binary16 scale. Output is row-major F32 with `N` columns. The adapter has been built for Linux x86-64.

## C API

Build with the original K2RT headers, and resolve `k2rt_dense_q4_get_api` from `libk2rt_dense_q4.so`. Request major 1, minor 0, and `sizeof(k2rt_dense_q4_api_v1)`. The returned table is 88 bytes on x86-64. The K2RT status constants and `k2rt_request` are in `k2rt.h`.

1. Run `plan(shape, max_rows, &plan)`. The packed requirement is calculated by the loaded Common library and depends on its settings. Keep these settings fixed from planning to close. A context for several resident weights needs capacity for each aligned guarded weight lease in addition to the shared guarded input and output leases.
2. Run `open(config, &ctx)` on a caller-owned thread whose XRE current device is already PD0. Supply its verified PCI identity and XRE model. The adapter checks actual XRE current ordinal, PCI and model before allocation. The v1 model is K200 (`XPUATTR_MODEL == 0`). The already-authorized outer fixture is responsible for exclusive window admission. The library also uses the existing K2RT HBM admission socket keyed by caller BDF, effective UID and network namespace. The caller should allow the library to acquire that socket.
3. `load` packs into a guarded lease from the Rust pool. `stage` accepts an exact byte count and F32 input. `run` uses Common's synchronous F32 path and `read` validates the output before returning. Additional `run` calls can use the same staged input. Handles stay on the opening process and thread. Call `unload` to retire a weight or `close` to retire the context. Leases are reused only after the arena completes its fences. A failed `open` may produce a context that still requires `close`.
4. Preserve a failure receipt if a checked transfer, guard or fence fails. Backend state with a failed completion proof stays owned until `close` can prove completion. Common's own fatal assertions propagate to the process supervisor. The control stream is used to identify and fence pool ownership. The graph uses the original Common default stream.

The arena owns input, output and the primary packed weight storage, including any EVO resident tail included in the library's advertised weight size. Common retains private scratch, kernel resources and optional internal representations. `weight_internal_representation_count` counts weights whose public alternate pointer differs from the primary pointer. `workspace_hbm` and `workspace_l3` are the Common workspace counters. `arena_backings` counts successful K2RT pool backing allocations. `arena_fences` counts arena fences, and `submissions` counts successful adapter graph calls. The outer runner collects hardware launch and wait counts.

## Build and bench

```sh
bash build.sh K2RT_ROOT KUNLUN_INSTALL XRE_ROOT OUT
bash test.sh K2RT_ROOT KUNLUN_INSTALL XRE_ROOT OUT
```

The build uses Rust and C++17 in offline mode, with `libxpuapi.so` available in `LD_LIBRARY_PATH`, and checks the C11 header, library relocations and ABI. `test.sh` uses the Rust output, native arena and synthetic CPU replacements for XRE and Common. To test a separately built EVO library, use a separate installation and output directory. Source and mock travel independently of vendor libraries and model files.

```sh
native55 --plan K N M TENSOR
native55 PD BDF MODEL K N M TRIALS TENSOR WEIGHT.q4 INPUT.f32 NEW_Y.f32 timing
native55 PD BDF MODEL K N M TRIALS TENSOR WEIGHT.q4 INPUT.f32 NEW_Y.f32 diagnostic
```

Use canonical actual loaded paths for `DENSE54_LIBRARY_REALPATH`, `DENSE54_XRE_REALPATH`, `DENSE54_XDNN_REALPATH`, `DENSE55_K2RT_REALPATH`, and `DENSE55_NATIVE_REALPATH`. Set `LD_LIBRARY_PATH` so the correct Common `libkunlunk200.so.0` SONAME is found. If a caller uses the independently built EVO ELF named `libkunlunk200.so`, a private `.so.0` symlink can identify it to the loader. Preserve the original K200 W8/V7 environment required by the selected library, and keep `KUNLUN_HPC54_AUTO` disabled. Setting `KUNLUN_HPC55_EVO=2048x6144x512:stage` makes the loaded EVO library plan and own the corresponding resident representation. For diagnostic EVO route receipts, set `KUNLUN_HPC55_TRACE=1` without `LD_PRELOAD`. The `diagnostic` mode also accepts the existing loaded dense54 observer when `DENSE54_AUDIT_REALPATH` identifies it. Keep diagnostics off for timing.

Success emits one stdout JSON record and an exclusively created `NEW_Y.f32`. Loader and trace messages go to stderr. `plan` contains byte counts and `stats` contains the C struct counters obtained before close. The bench stages twice, checks the canaries on all three full readbacks, and compares the cold, hot and transfer outputs bit for bit. Output is poisoned during staging. `setup_ns`, `load_ns`, `stage_ns` and `read_ns` are separate elapsed scopes. `cold_ns`, `first_hot_ns` and each `hot_ns` element measure synchronous graph calls with resident input and weights. `transfer_graph_ns` measures guarded restaging, one synchronous graph and guarded readback together. `close_ns` covers teardown. Loader initialization before `main` and fixture file I/O are outside these scopes. The single-process repeats share input, weight and context. Cross-library and cross-arm full-word validation use the emitted file.
