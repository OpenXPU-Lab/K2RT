# Build and use the joint KL1 owner

Use the repository's own Rust build and its independently recorded SHA256. Supply the reviewed Common prefix, XRE prefix, XDNN library directory and a separate flat directory of 384 sealed files. The host build neither downloads nor rebuilds those dependencies. See [image policy](IMAGES.md). Install the XRE headers and preserve the shared-library links, including `libxpurt.so.1` and the Common SONAME `libkunlunk200.so.0`.

```sh
bash runtime/dense_q4/build.sh --stack "$PWD" "$COMMON_PREFIX" "$XRE_PREFIX" \
  "$XDNN_LIB_DIR" "$RUST_SO" "$RUST_SHA256" "$IMAGES_384" "$NEW_OUTPUT"
```

The KV directory forwards the same arguments after `--stack` to this command. Use only one entrance. The existing four-argument Dense build remains available for standalone compatibility. Choose an empty, nonexistent output path outside the input SDK and image directories. The existing linker checker requires deployment paths without whitespace or colons.

- The default builds the short geometry (S256/512) with the complete Stack 1.3 table. Add `--long` for extended geometry. Both pass the existing `--capture` **compile** option because only 1.3 includes `run_io`. Ordinary execution sets both `request.execution.program.mask` and `request.execution.capture_mask` to zero. The request masks select grouped or captured execution at runtime.
- For exact legacy table ceilings select `--plain` (1.0) or `--groups` (1.1). These two builds have no `run_io`. The original low-level recipe retains its original argument defaults. The report's `mode` records a build capability, and `stack_abi` gives the highest negotiated table version.
- The implementation delegates compilation to the existing [KL1 recipe](../kv_cache/kl1/build.sh). It checks the Rust identity, SDK and real Common alias, image directory, full generated source manifest, paired ELF artifacts, link-time resolution and exports. The output root holds `libk2rt.so`, `libk2rt_dense_q4.so`, `exports.txt`, `ldd.log` and a compact `build.json`. A failed build must not be salvaged as a usable deployment. Do not publish raw linker logs containing local paths.
- `source_manifest` covers the rendered directory. `external_sources` binds the separately compiled arena, public K2RT headers and the admission header, including their local quoted dependencies. The wrapper verifies these repository inputs before and after compilation. The field does not describe system headers or replace the SDK and final binary checks. Earlier build reports remain unchanged.
- Seven tables share the Dense DSO. Obtain Dense 1.2, Model 1.0, Flash, KV, GQA, Block and Stack from that same loaded instance. Keep the application's admission guard, selected PD0, original thread, runtime mutex, registered weight generations and one workspace through completion. The versioned table calls check compatibility. The original GGML group bridge additionally requires the separate GROUP56 ABI. Do not substitute this library for it or co-load two Dense providers.
- `ldd -r` records the dynamic linker's resolution during this build. The caller must still verify the mapped Rust, Common, XRE and XDNN files and selected image directory in the actual authorized process. The report binds only build evidence and never grants deployment, model quality, speed or price.

## One weight lifetime and one KV session

1. Use exactly one backing per projection. For registered model storage attach once through Model, upload once, obtain state and bind `k2rt_gqa_weight_v1{token, nullptr, state.generation}`. For a Dense-owned weight use the GQA `loaded` callback to obtain the alternative binding. Keep the original allocation alive. Do not call load on an already registered token's bytes.
2. Pass these bindings into the existing GQA or Block layer descriptions and use the Stack table with the same Dense owner. Open validates model roles and the post-upload generations. The session pins handles until close. The Stack QKV path requires adjacent RoPE and online weights. A NeoX model token, a changed representation or incompatible Down scale order cannot be borrowed into this path.
3. The owner takes KV's private storage from the original guarded pool. Allocate and validate the activation and scratch leases with Dense 1.2. Never reuse a private KV interval as a graph root. `commit` and a successful host output transfer are distinct. Do not replay a submitted request to recover a failed read.
4. Close the sequence before detaching a used model token or unloading its Dense-owned counterpart. Retire external root leases, check the fence, then close Dense. Retain any handles returned on a partial error for the original cleanup protocol.

## Release identity

New `build.json` receipts mark `linkage_schema=k2rt.kl1.stack.linkage.v1`.
`build_stack.linkage_digest(report)` hashes a sorted, compact ASCII JSON
object with one trailing LF. It binds the schema, Dense ELF name and digest,
exports digest, Stack ABI and the four checked SONAME-to-SHA256 mappings for
Rust, Common, XRE and XDNN. The build checks the actual inputs before and
after compilation. The pinned recipe still rejects duplicate mappings,
unexpected real paths, unresolved imports and mismatched binaries. Preserve
the private `ldd.log` with the build for audit. Its loader addresses and
paths can change after relocation and stay outside the release digest.

Receipts without this marker used the original log digest. Keep the exact
original receipt and bundle together. A matching dependency digest alone
cannot authorize a new build or replace the installed-object checks.

## Host checks

```sh
python3 -IB runtime/dense_q4/test_build_stack.py
python3 -IB runtime/dense_q4/test_images.py
python3 -IB runtime/kv_cache/kl1/test_sources.py
```

These commands test source generation, argument selection, audit inputs and negative controls with small local data. They do not link SDK libraries or run on an accelerator.

In the existing host CI with an offline Rust library, run the C11 table test via these commands. Each invocation covers both widths with substitute Common and XRE calls and the actual generated owner.

```sh
bash runtime/kv_cache/kl1/test.sh "$PWD" "$RUST_LIB_DIR" "$NEW_10"
bash runtime/kv_cache/kl1/test.sh "$PWD" "$RUST_LIB_DIR" "$NEW_11" --groups
bash runtime/kv_cache/kl1/test.sh "$PWD" "$RUST_LIB_DIR" "$NEW_13" --capture
```

The C client requests exact and ranged minors 0 through 4 at every byte capacity up to 1.3. It checks the prefix callbacks, version negotiation, short buffers, reserved fields and untouched guards. The default production build corresponds to the last command. Only a caller supplying a nonzero approved mask selects grouped or captured projection execution.

