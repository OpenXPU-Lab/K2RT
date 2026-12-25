# KL1 operator inventory

The runtime describes existing implementations. The compiler selects an implementation, and the original owner validates resources and submits work. Importing [operators.py](operators.py) opens no SDK library. The records never authorize a device call, expose an address or assign a price.

```python
from runtime.kl1.operators import inventory, supports

rows = {r["impl_id"]: r for r in inventory()}
attention = rows["kl1.flash.row58.short"]
assert supports(attention, (128, 16, 2, 17, 512))
assert not supports(attention, (128, 16, 2, 17, 768))
```

Use the compiler Registry for actual nominations. The same projection or short attention call can fit two distinct binaries. Require an explicit implementation or an unambiguous installed artifact and all its dependencies. Also verify the exact hardware, scope, layout, dtype, owner, admission and numerical contract. A successfully nominated operation still needs approval. A failure after submission cannot fall back to another implementation.

## W8A16 and vision application libraries

From the K2RT source root, use these independent Linux builders with separate
output directories. Neither builder needs an examples checkout.

```sh
bash runtime/kl1/w8a16/build.sh "$W8_OUT" "$VENDOR" "$RUST_CORE"
bash runtime/kl1/vision/build.sh "$SDK" "$RUST_CORE" "$VISION_OUT"
```

Keep each library with its matching headers and loader path. The offline
rebuild used XRE `9eb81f80` and Rust `7699ebe6` in both cases. With GCC 11
each pair of clean builds gave identical files. These SHA-256 prefixes
identify the comparison only. Check the complete digests before loading.

| Application | XDNN | Library | Arena |
| --- | --- | --- | --- |
| W8A16 | `a6c7917f` | `b01e11d0` | Rust pool |
| ResNet-50 | `a4b161ca` | `056b53af` | `1624f18a` |

The GGML Stack uses a separate XDNN build. Successful linking and the
host arena checks do not establish device execution or performance.

- [W8A16](w8a16/build.sh) uses XRE under `xre` and XDNN under
  `xtcl/{include,so}`. It links the existing pool provider and
  [session](../../tensor/xdnn/w8a16/session.cpp) into `libk2rt-vllm.so`.
  The third argument supplies the caller's Rust core. Omitting it preserves
  the standalone Rust build. The compatibility initializer still performs
  two FC warmups. Both W8 entries remain unpriced candidates.
- [ResNet-50](vision/build.sh) uses `xre/{include,so}` and
  `xdnn/{include,so}`. It requires the Rust core and links the native arena
  and `libk2rt_resnet50.so`. Keep the host arena check and verify dependency
  resolution before use. The device code still requires two XRE domains,
  PCI 0x100 and model 0. The measured JPEG series belongs only to the
  original application, SDK and three library hashes. The original script
  is preserved as evidence. Rebuilds require independent approval.

The old shell commands forward the same arguments. Each compatibility C++
file includes its canonical translation unit. Compile only one copy. The
source and recipe locations change the affected inventory digests. Old
installation tickets do not carry over. See the root LICENSE, NOTICE and
THIRD_PARTY_NOTICES.md for distribution terms. SDKs, model weights and JPEGs
remain external.

## Model geometry and Stack 1.3

```python
from runtime.kl1.stack_profile import ROLES, StackGeometry, require_stack

geometry = StackGeometry(2048, 128, 16, 2, (6144, 5632))
kn = dict(zip(ROLES, geometry.projections(1), strict=True))
assert kn["v"] == (2048, 256) and kn["down"] == (5632, 2048)
require_stack(geometry, edition="short", capacity=512, max_rows=129)
```

Construct the geometry from the declared input width, head dimension,
query and KV head counts, and the ordered tuple of **all** layer widths.
It describes the seven logical projections before any packing. A well-formed
decoder can still fail this implementation's screen. Use the session's
maximum append length here and each actual call's row count for the
inventory. The screen shares the inventory's head, capacity, row and FFN
limits, checks every layer and caps the unguarded private root at 1 GiB.
It does not reserve space. The compiler and C tables must still check the
whole plan, including actual weights, Q4 layout, writer, positions, RoPE,
root guards, device, generations and remaining budget.

## Build provenance for ordinary bundles

For new installations use `runtime.kl1.operators.stack_inventory(build, expected_sha256=pin)`.
Pass the original bytes of `build.json` and the independently approved
bundle's `stack` value. The caller verifies that bundle against the release
allowlist before passing the pin. Never derive the pin from the same unchecked
input. The reader uses the production recipe, image policy and linkage
calculation from this source distribution. It checks the names and digest
format of the separate arena inputs. The approved pin binds their exact bytes.

The result describes the six entry points of **one** ordinary Stack 1.3
library, with package-relative evidence `build.json`. The compiler still
verifies the actual dependencies, CLI capabilities,
geometry and call sequence. Entries carry no cost or execution authorization.
Test with `python -IB runtime/kl1/test_stack_inventory.py`.

The following revisions are for replaying archived evidence.

Use `inventory(revision="guarded-release")` to check the ordinary
[short](evidence/guarded-release-short.json) and
[long](evidence/guarded-release-long.json) bundle manifests. Their Rust and
Dense digests match the default guarded inventory. The seven external source
pins and new linker reports give each release build a distinct proof digest.
Match that digest to the actual bundle's `stack` and installed `build.json`.
The default inventory remains available for its original callers.

Use `inventory(revision="model-terminal")` for the separate
[short](evidence/model-terminal-short.json) and
[long](evidence/model-terminal-long.json) receipts. Only the historical
linkage digest differs from guarded-release. The model adapter must also
verify the CLI and its bundle before accepting a new output policy.
The Stack ABI and supported device selection values remain unchanged.

## What ran through Stack 1.3

Use [one joint build](../dense_q4/STACK.md) and the installed
`k2rt_stack_get_api` table. The model path goes from
`frameworks/ggml/model/prefill.hpp` through `models/native_stack/wide.hpp`
to the zero-initialized IO request in `models/native_stack/driver.hpp`.
In [stack62.inc](../kv_cache/kl1/stack62.inc)
`run_io` goes through the capture and program wrappers even with **both
masks zero**. These calls use the ordinary loop. Each layer reads the
previous hidden state and writes the next alternating region on the same
owner. [Block](../kv_cache/kl1/block61.inc) calls
[project](../kv_cache/kl1/project60.inc) for Q/K/V, RoPE, two KV writes and
[Flash](../dense_q4/flash/flash59.inc), then runs O and the residual,
FFN norm, Gate/Up, SwiGLU, Down and the residual. The original Dense checks
and completion checks apply. A failed transfer or partial submission stops
the session. KV commits before the IO result is published. A failed
download therefore cannot be retried by submitting the same append.
The model adapter owns input preparation and the CPU Q6_K head.

The six registered C entry points on this DSO share that implementation.
A recorded Stack call exercises internal functions. It cannot qualify a
standalone invocation of each getter. Keep one `run_io` record per build.
Use each append's actual width, KV span and selection to interpret the run.

### Checked wide prefill

[Eight closed observations](evidence/stack-wide.json) bind the short
`kl1.stack.short` record to a specific executable, build, bundle, libraries
and corrected 384-image set. The original controller used PD0, one request
per process, capacity 512, masks 0/0, ALL rows, no teacher or cut. The
offline review matched all eight report and exit digests to the aggregate,
checked exit status and queue deltas, compared plans against their original
pins and replayed the model's `review_wide.review`. It used only output
digests for the cross-width comparison.

| Bundle | Stack build | Dense | CLI | Evidence for this package |
|---|---|---|---|---|
| Short `b4a748a9` | `446134af` | `ab56581c` | `514bfb53` | Eight runs below, active KV spans 256 and 512 |
| Long `cf1a53ce` | `fbe934ae` | `b96726f0` | `5a23281c` | Linked. No matching long run in this set |

The original two clients fix capacity at 512. The later [long client](#long-prefill)
uses the same long library and declares larger capacities explicitly.
A 129-row append splits **queries** into 128+1 inside Flash. Dense still
sees 129 rows on each ALL projection.

| Head dimension / FFN / layers | Positions | Append sizes | Dense calls | Flash calls / Common slices | PD0 launches | Sampled peak pages |
|---|---:|---|---:|---:|---:|---:|
| 64 / 5632 / 22 | 128 | 128 | 154 | 22 / 22 | 1323 | 6136 |
| 64 / 5632 / 22 | 129 | 129 | 154 | 22 / 44 | 1499 | 6139 |
| 64 / 5632 / 22 | 512 | 128 × 4 | 616 | 88 / 88 | 5292 | 6146 |
| 64 / 5632 / 22 | 512 | 129 × 3 + 125 | 616 | 88 / 154 | 5820 | 6148 |
| 128 / 6144 / 42 | 128 | 128 | 294 | 42 / 42 | 2523 | 10713 |
| 128 / 6144 / 42 | 129 | 129 | 294 | 42 / 84 | 2859 | 10716 |
| 128 / 6144 / 42 | 512 | 128 × 4 | 1176 | 168 / 168 | 10092 | 10713 |
| 128 / 6144 / 42 | 512 | 129 × 3 + 125 | 1176 | 168 / 294 | 11100 | 10716 |

- Total launches by domain were **40508, 0, 0**. Pages are 128 KiB.
  The [source estimate](../../tools/hpc/wide-budget.md) counts explicit
  launches and vendor API calls separately. Counting each vendor call once
  leaves two additional queue entries per layer per append in all eight
  runs. The residual has no operator attribution.
- At 512 positions each model's two schedules have identical reported
  hidden and score hashes for all rows. The active spans were
  256/256/512/512 and 256/512/512/512 respectively. There is no physical
  KV readback, independent CPU quality result or performance price here.
- Each sample lists Dense HBM, Dense L3, Flash HBM and Flash L3 bytes
  after a wave.
  On D64 the second counter changed from 8388608 to 10616832 bytes at
  the first S512 wave. At M129 the last Flash slice reports only 82944
  bytes there. This shows why the final request cannot bound peak usage.
  The samples alone cannot identify the actual scratch backing or the DQ
  split. All eight `paths` counters were zero in every report. With a
  successful 10616832-byte L3 reservation the projected D64 Gate/Up
  split becomes 5184+448. Its first panel exceeds the SDNN combine limit.
  Capturing the actual panel path would be necessary to confirm it.

Run `python -IB runtime/kl1/test_stack_inventory.py` for the public digest,
identity, shape and accounting checks. The public record contains hashes
and aggregates only. Full replay requires the approved plans, reports and
exit records. The compiler still receives `linked` and no price.

### Fast path boundaries

The reviewed frontend matchers live in the f68cd9ff GGML Kunlun backend.
The native CLI enforces its own `frameworks/ggml/model/binding.hpp` policy.
The Common references below refer to the patched **5287d3c3** library.
Use the [joint build](../dense_q4/STACK.md) with
[corrected images](../dense_q4/IMAGES.md). The uncorrected fused PP Flash
image is excluded even when the measured graph bypasses that matcher.

| Mechanism | Ordinary Stack and support boundary |
|---|---|
| Packed Q4 and decode | The seven weights per layer remain bound. [resolve60](../kv_cache/kl1/project60.inc) checks the original owner, generation, exact payload and ready layout. It excludes Wave60 and the PP Neox layout and requires Wave102 for K5632/6144 Down. Common `q4-common.inc:1496–1544` can quantize one F32 row to Q8 in K32 blocks and run V7 GEMV. `M1_FAST=0` only disables the special graph. |
| Ordinary prefill | For F32 M≥2 with W8 ready, `q4-common.inc:1546–1664` supports per-row two-pass int8, online panel expansion, XDNN FC with 2M rows and scale combine. The SDNN combine requires width ≤4096, a multiple of 16 and no padded last write. Wider panels use the alternate combine. `KUNLUN_W8_PP=1` requests this family. The model policy excludes the distinct `KUNLUN_PP_W8` and `KUNLUN_PP_W4` layouts. |
| Weight and activation reuse | The eight reports have 7L weight uploads once per session and 7L logical projections per append. Packed codes and W8 scales can persist while the shared DQ panel is overwritten. [Program](../kv_cache/kl1/program66.inc) bits 1/2 request QKV M1/PP and 4/8 request Gate/Up M1/PP. Capture is a subset. With both masks zero there is no group handoff. A separate trial needs the same lease, spans, activation, layer and generations plus the actual group and capture deltas. |
| Resident W8 panels | `evo55.inc:7–69` and `q4-common.inc:1604–1647` support optional pre-expanded blocks, direct reads or an extra staging copy. They require an extended weight payload, selected geometry, mode 2, matching splits and an actual 8 MiB L3 buffer. No TP, submit-only or Super96. The ordinary model policy excludes HPC54 and EVO. Only M128 in the wide schedule even fits a row slot. The 129-row Dense input stays whole. |
| Ordered attention | [flash59.inc](../dense_q4/flash/flash59.inc) fixes native ROW58 on, ordered online, block 512 and query tile 128. Common `flash.inc:277–292,328,372–375` uses slot peaks, per-query visible maxima and ROW58 KQ/PV. The configured `reuse1024` string alone cannot prove legacy KQ execution. KV57, TG58, legacy KV DMA/max, decoding, pipeline and TG grouping stay off. `KUNLUN_FLASH_KV` separately permits the multirow SET_ROWS writer. The plan counts 4 + 3×ceil(S/512) expected row kernels per query slice. |
| Community PP_FAST | GGML `single-pp-prefill.inc:76–87,195–238,303–374` requires a 32-layer match, embedding width 4096, M≥16, full-width Q/K/V, 11008-wide FFNs where included, F16 cache, eligible PP W8 or Wave60 weights, and consecutive positions matching slots. The final attention-only cut can leave a suffix. These 2048-wide GQA stacks fail the geometry. |
| Community M1_FAST | GGML `single-m1-decode.inc:115–127,232–234,275–286,330–342,376–405` requires width 4096, 32 heads of 128, K/V width 4096, FFN 11008 and the resident 32000×4096 head. The current slot must equal position <1024. GGML can announce a compiled plan before reading the slot. Both GGML matchers try by default unless set to literal 0. The Stack policy explicitly requires 0 for both. |
| CDNN and cross-layer overlap | Common `pp-prefill.inc:191–195,271–278,620–657` uses a separate stream, scratch and partial K/V waves inside the special PP path. With all V7 and CDNN DQ enabled, early Q starts at chunk 128, early O at 256, using two or three rotating slots. The legacy scratch FA requires position and slot zero plus aligned rows. Its persistent alternative checks non-V7, alignment, cache pointers and valid ends. The Stack alternates hidden buffers serially. No overlap evidence follows from those buffers, queue totals or available CDNN symbols. |

The CDNN prefill workspace alone requests four DQ buffers totaling
118.5 MiB before the alternate Q and O allocations (16 MiB each). The
8 MiB setting in the ordinary path sizes a different workspace. Reusing
the stream algorithm would require independent slot ownership, producer
and consumer fences, and cancellation and error handling through the last
outstanding operation. No such lease crosses Stack layers.

To reuse a cached peak across appends one would have to invalidate it on
truncation as well as when the allocation or epoch changes. Common
`m1-decode.inc:475–495` resets at position zero and can seed a nonzero
prefix when the pointers or epoch change. A rollback can retain both
addresses. Keep ROW58's visible-row computation and require a dirty-tail
replay before changing the cache contract. Likewise, compare the same
output selection. LAST narrows the final residual and FFN after O, so
its FFN can use M1 arithmetic where ALL uses PP.

## Records

`impl_id` names one entry. `abi` gives its getter or direct export. For tables negotiate `version`, use `entry` on that table or its common prefix and pass `selector` where present. For a CLI, `main` identifies an executable and `entry` names its operation. Never dispatch that as an in-process call. The source, header and build fields are repository-relative provenance, including legacy application references. No application or example script is imported by the production inventory.

`constraints.axes` orders the geometry. Each bound is an inclusive minimum, maximum and required divisor. A nonempty `allowed` lists whole tuples with zero as a wildcard. Each `products` entry limits the product at two zero-based indices. The validator names the existing owner-side check.

The `dtype` describes operand storage at the API boundary. The separate `contract` identifies arithmetic. For example, the vision executable takes FP32 buffers while applying W8A8 internally. KV registration covers all-F32 append only, with binary16 KV storage. Flash uses `None` because the typed `Flash.operation()` derives the field from its descriptors. Require the native Flash validator for those rows. Geometry alone cannot validate strides, roots, packed payloads, mask contents, versions, resident weights or the arithmetic chosen inside a library.

| Family | Entry | Input and required checks |
|---|---|---|
| General | `tensor.*` | Tensor 1.0 FP32. Use local M,K,N for MM and linear, local M,K otherwise. MM uses W[K,N], linear W[N,K]. Check row placement and weight replication with Card::graph. Transpose needs one PD. Only pack accepts a strided X. |
| General | `pool.fc_i8` | X[M,K], W[N,K] signed bytes, Y[M,N] FP32. Six distinct leases, three four-word maxima and zero or 256-byte guards per side. |
| Vision | `vision.resnet50` | Direct legacy application C export. Dedicated arena and XDNN, NCHW FP32 1×3×224×224 input, INT16 internal FC and convolution, separate residual, 1,000 floats and three uint64 stage durations out. The receipt also includes JPEG preprocessing and ranking. |
| Vision | `vision.conv3x3` | Existing W8A8 standalone executable, NCHW batch one, OIHW 3×3, stride and pad one. Existing file and quantization checks apply. |
| LLM | `w8.linear`, `w8.gated` | Existing signed W8 weights, row maxima and FP16 activations. Axes M,K,N use padded physical dimensions. For gated, N is the inner width and the first weight has 2N rows. Select device correction only. Keep original tile, scale ownership and wait semantics. |
| LLM | `dense.q4`, `dense.q4.long` | Q4_0 and F32 views. Dense 1.2 exposes `base.run_device`. Use `base.plan_device` with the actual name, Common policy, layout and weight generation. K,N,M alone cannot prove a V7, PP or W8 hit. |
| LLM | `flash.row58.*`, `kv.*`, `gqa.*` | D,H,HK,M,S. Flash requires ROW58 V2 and a successful probe with the actual tensor descriptors and environment. The KV session checks pending position, model epoch and layer order. GQA requires F32 projection, adjacent RoPE and distinct resident handles. |
| LLM | `block.*`, `stack.*` | Same five axes with F as sixth. Check each layer, including its FFN width. The owner holds the original KV session and norm storage. Stack 1.3 uses `run_io` with ordinary masks 0/0. Read `committed` and `delivered` separately. |
| LLM | `v7.host.*` | Earlier Dense 1.0 staged host execution. Only the baseline of each recorded shape is indexed. Internal path counters in those reports were all zero. The receipts do not identify individual accelerated branches. |

## Evidence and recovery

- `device` describes only the named historical binary and experiment. The vision record uses the PD0 overlap report whose C++, Python and build inputs all match the archived sources. V7 uses three distinct PD0 comparisons. Neither includes a qualification for a rebuilt library.
- `linked` identifies the two closed builds of the selected Core revision. Their public build summaries preserve the Rust, Dense, Common, XRE, XDNN, 384-image manifest, twin binaries and source identities. The default `inventory(revision="guarded")` uses the guarded arena. Request `inventory(revision="18c6eb3")` only to inspect the earlier pair without Core negotiation. Both revisions have the same Rust and generated Dense source hashes but different arena code and different Dense DSOs. A later build must carry its own record even if Dense happens to hash identically. The long binary has no inherited hardware qualification for 768 or 1024 tokens.
- `candidate` records a source interface without a matching closed artifact in this inventory. This includes W8A16 and generic Tensor and FC entries. A prior model benchmark alone cannot identify these standalone calls.
- `artifact_sha256` binds the named DSO or executable. `proof_sha256` hashes the complete evidence file. `dependencies` are recorded companions and cannot replace the full installation check. Treat the empty set as missing evidence. Keep `price_eligible` false in all three states.

Run `python3 -IB runtime/kl1/test_operators.py` from a full source checkout to cross-check the historical reports and source contracts offline. Archived inventories read their selected link summaries. The installed Stack reader uses the approved build bytes and never consumes the observation file. Recheck versions, budget and live identity in the original owner before any deployment.

## Long prefill

[Measured runs](evidence/stack-long.json) cover twelve cold ALL requests
on K200 PD0. Bundle `1c7e7552` binds client `87183f73` to Stack build
`fbe934ae`. The two additional capacities require the matching client,
its declared capabilities and independent approval of each requested
capacity. Use the [model guide](../../frameworks/ggml/model/STANDARD.md)
to prepare and bind a request. The library hash alone also matches an
earlier client limited to 512.

Each row below represents two separate requests. The two batch widths
produced matching complete hidden and score digests for every model and
length. Each number in the launches column is a device queue counter
delta for one request. The maximum observed allocation was 1,361 MiB for
Mini and 780 MiB for Tiny. Sampling can miss transient allocations.

| Model | Positions | Launches at 128 / 129 | CPU PPL → Stack PPL | Mean KL from CPU | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| MiniCPM5-2B | 512 | 10092 / 11100 | — | — | — |
| MiniCPM5-2B | 768 | 15390 / 17448 | 99.97394 → 100.27737 | 0.00659410 | 718 / 767 |
| MiniCPM5-2B | 1024 | 20688 / 23670 | 106.95129 → 107.22242 | 0.00673834 | 957 / 1023 |
| TinyLlama | 512 | 5292 / 5820 | — | — | — |
| TinyLlama | 768 | 8070 / 9148 | 15.53136 → 15.57754 | 0.00256620 | 733 / 767 |
| TinyLlama | 1024 | 10848 / 12410 | 15.07716 → 15.12455 | 0.00261754 | 977 / 1023 |

The 512-position controls check the transition from the short package.
For the longer inputs, the CPU control used the same width and IDs. The
diagnostic scores cover positions 0 through length minus two, predicting
the next token. The last row participates in the byte comparison only.
Every CPU score row differed from Stack. These fixed prefixes give no
full-corpus estimate. The counters establish 149,976 launches on PD0 and
zero on the other domains. They do not identify each internal kernel,
verify physical KV contents or establish a speed ranking.
