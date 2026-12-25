# GGUF model frontend

Start with [the shared model request and standard GGML client](STANDARD.md)
for CPU, ordinary, grouped and direct Stack routes. This page describes
the direct Stack target and its model-specific contracts.

One host binary binds the original Dense 1.2 and Stack 1.3 tables. The
model adapter consumes a GGUF v3 llama-family file, width 2048, either
D128/H16/KV2 or D64/H32/KV4 with FFN 6144 or 5632. Seven Q4_0 projections
and two F32 normalization vectors per block are required. The embedding
is Q4_0. The last normalization stays in Stack and the original raw Q6_K
head uses four CPU workers with no further normalization. Unknown roles,
scales or shapes are refused. This caller does not replace the standard
llama.cpp GGML graph.

## Building

Follow the [clean build instructions](STANDARD.md#direct-stack) for a
new joint Rust, Dense and model client. The build owner supplies licensed
dependencies and validates the full library closure. Nothing is downloaded.
For host-only mock runs use a new output directory.

```sh
bash frameworks/ggml/model/test-host.sh "$HOST_OUT"
```

For a standalone relink against a prebuilt Stack, use the integrated
`build.sh --runtime-pins` with the authenticated `build.json` and its
independently recorded SHA-256. Without this option the low-level script
accepts only historical pinned binaries. A trusted admission header defines
a global `void k2rt_accept78()` which terminates or throws on rejection.
Builds without an admission header support offline inspection only. Device
execution through `k2rt-model` and its aliases requires an admission-enabled
build. An inspection-only build rejects execution before opening the model
or creating output files.
No controller or credential is included. Long builds allow only wide
commands. A long executable must also answer `k2rt-model --capabilities`
with exactly `wide1024 wide768` and LF before binding a prefix above 512.
That probe opens no owner and does not authorize the executable or DSO.
Keep the old 512-only bundles distinct.

## Commands

Run `k2rt-model MODE OPTIONS`. Existing command names are also accepted
as executable aliases. Each row describes a separate fresh owner.

| Mode | Inspection | Execution | Input fields after flag |
|---|---|---|---|
| graph | --plan | --audit or --check | MODEL IDS PREFIX SELECT DIRTY |
| graph | --plan512 | --audit512 | MODEL IDS PREFIX SELECT DIRTY |
| graph | --plan-trace512 | --trace512 | MODEL IDS PREFIX SELECT DIRTY |
| generate | --plan | --decode | MODEL IDS PREFIX LIMIT EOG |
| feedback | --plan-feedback | --feedback | MODEL IDS PREFIX LIMIT EOG |
| full | --plan-full | --full | MODEL IDS |
| wide | --plan-wide | --wide | WIDTH MODEL IDS |

Inspection returns the original ordered declaration before opening the
device. Execution inserts BDF immediately after the flag, then appends
SCORES HIDDEN for graph and prefill, SCORES alone for --check, or
STEPS SCORES HIDDEN for generation. Feedback adds a second triple for
the replay. Supply unmodified little-endian int32 IDs. Select 0, 1 or 2
for ALL, LAST or NONE. For graph --plan/--audit and --plan512/--audit512
the model also accepts 3 (full-last). This keeps the final prefill wave
at full width through its FFN and final normalization, then passes only
the last returned hidden row to the CPU head. See [the row contracts](STANDARD.md).
The first three workflows retain their original
position limits. Full returns all 512 positions in eight batches.
Wide accepts 128 or 129 rows and a matching one-wave input or 512 IDs,
including the final 125-row tail. New long bundles additionally accept
768 or 1024 IDs. Capacity then equals the input length, and the last
129-wide wave contains 123 or 121 rows respectively. Each 129-row append has one KV commit,
two Flash query slices and one full-width output head call.

Only a separately admitted process may execute. Use the original plan
environment names, selected runtime edition, one owner and one request
per process. The controller must bind the original plan line without
the terminal LF and the actual file digests. File existence alone cannot
establish success. Require closure, no error, matching counters and
the independent output verifier. No default kernel or route promotion.

## Complete prefill captures

### Bind the original process

The owner first runs `k2rt-model wide --plan-wide WIDTH MODEL IDS`.
The execution argv is
`k2rt-model wide --wide BDF WIDTH MODEL IDS SCORES HIDDEN`.
The four-wave case uses a single 512-ID file. A one-wave case requires
exactly WIDTH IDs. Keep the input IDs unchanged across implementations,
including any BOS replacement already made by the tokenizer. Use a fresh
owner per comparison. For ALL at width 64 the short edition instead uses
`full --plan-full MODEL IDS` and `full --full BDF MODEL IDS SCORES HIDDEN`.

```python
from frameworks.ggml.model.frontend import prepare, prefill_completion
from frameworks.ggml.model.model_prefill import budget, verify_environment

job = prepare(model, ids, route="stack-"+edition, prefix=tokens, width=width,
              capacity=max(512, tokens), batch=512,
              model_sha256=model_digest, input_sha256=ids_digest)
# The owner collects stdout for job.inspection with the original
# read-only input bindings. Strip only the terminating LF of the single line.
line = stdout.decode("ascii").removesuffix("\n")
sizes = budget(job, line)
argv, bindings = job.command(out/"scores.f32", hidden=out/"hidden.f32",
                             bdf=bdf, observed=line)
if not bindings.items() <= owner_env.items():
    raise ValueError("missing or stale model, input or plan binding")
verify_environment(owner_env, realpaths, kernel_dir)
# After independent admission, execution, closure and sealing by the owner
report, rows = prefill_completion(
    job, line, out, positions_digest, identity=identity_digest,
    contract=contract_digest, take=(0, tokens-1))
```

Supply the exact plan line in `WIDE76_PLAN` or `FULL75_PLAN`. The returned
`bindings` also include `GRAPH73_MODEL_SHA256` and `GRAPH73_INPUT_SHA256`.
Apply them without overrides. Verify all static settings against the actual
child environment. `realpaths` maps each of the seven library names in
`model_prefill.LIBRARIES` to its resolved absolute Linux path. The owner
must still check file contents, live process mappings, the kernel directory,
the approved stack edition, descriptor identity and the admission handshake.
The fixed settings include `KUNLUN_W8_PP=1`. Both `KUNLUN_PP_W4` and
`KUNLUN_PP_W8` must be absent even if their value would be zero.

For a small set of shapes, group the **planning** calls on one immutable
GGUF. The requests have the same arguments as `prepare` except for
`model` and `model_sha256`. For example, compare two widths on one prompt.

```python
from frameworks.ggml.model.frontend import prepare_many

jobs = prepare_many(model, [
    dict(ids=ids512, input_sha256=ids512_digest, route="stack-short",
         prefix=512, width=m) for m in (128, 129)
], model_sha256=model_digest)
```

One call uses one read-only mapping and one full GGUF hash. It verifies
the directory once per dialect, keeping standard GGML and Stack separate.
An identical input path reuses a descriptor within this call. Each request
still validates the shape, IDs and any end tokens independently. All
descriptors stay open until the final stamp and path checks.
An error discards the whole group. Results follow request order. There is
no persistent digest cache. Each execution process still requires its own
inspection, authenticated inputs and admission.

Create an empty private directory before starting a child. This executable
opens both exclusive 0600 outputs **before** the owner handshake. An
intentional pre-owner refusal needs its own existing directory, a verified
refusal at the handshake and two empty files. A missing directory fails
earlier. Keep failures separate and never accept or reuse partial outputs.

The owner archives the actual IDs as `ids.i32` and the original stdout as
`receipt.json`. Seal `positions.json` with eight SHA-256 fields. Use
`model`, `input`, `receipt`, `hidden`, `scores` for file digests,
`plan` for the digest of the canonical `job.wire`, and `identity`,
`contract` for the parent's authenticated run identity and numerical
contract. Pass the SHA-256 of the exact positions file as `positions_digest`.
Comparing just the header or selected rows is insufficient.

### Reading the budget

`arena_bytes` includes private and scratch storage, both activation roots,
packed weights, guards and page rounding. Do not add those components again.
Allow separate space for provider workspaces and the live process. Host
head context, input mappings, temporary vectors and output archives have
different lifetimes. `archive_bytes` counts only the two FP32 files.

At width 129, query tiles 128 and 1 share a single KV commit and one CPU
head invocation. For 512 inputs the last wave has 125 rows. A 256-key
physical tile in the first wave does not change the 512-slot KV capacity.
On D64/H32 the maximum logical Flash request on a 512-key wave is
10616832 bytes. A shared pool can grow and affect later projections.
The final one-row sample does not establish the high-water mark or the
selected W8 panel. Use actual queue and pool evidence separately.

For long inputs the full key extent is rounded up to a multiple of
256. Flash processes at most 512 keys per block. Count all blocks for
each query slice, including the wave that straddles position 512.
The table gives logical totals for one layer, in a single process
starting at position zero. The row-kernel column uses four per query
slice plus three per key block. Physical launch totals require device
evidence.

| IDs | Width | Commits | Final rows | Query slices | Key blocks | Row kernels |
|---:|---:|---:|---:|---:|---:|---:|
| 768 | 128 | 6 | 128 | 6 | 8 | 48 |
| 768 | 129 | 6 | 123 | 11 | 16 | 92 |
| 1024 | 128 | 8 | 128 | 8 | 12 | 68 |
| 1024 | 129 | 8 | 121 | 15 | 24 | 132 |

### Full-stream readers

Use `review75.py` for the eight fixed calls and `review_wide.py` for
128/129-row waves. Both provide `capture(folder, pin, take=())`, returning
the report and selected hidden/logit rows only after checking both complete
streams. The pin covers the original positions.json bytes. For a 512-row
prefix the last row has no label. All 511 targets and the 255 targets at
positions 256 through 510 are reported separately. Every other prefix length has
diagnostic next-token targets only. Include the unlabeled final row
in both archives. These routines do not authorize execution or establish
which provider ran. The tests need only a Python interpreter.

```sh
python3 -IB frameworks/ggml/model/tests/test_metadata.py
python3 -IB frameworks/ggml/model/tests/test_review75.py
python3 -IB frameworks/ggml/model/tests/test_wide.py
python3 -IB frameworks/ggml/model/tests/test_prefill.py
```

## Source lineage and limitations

The standalone translation unit replaces the old build-time source
rewrites for graph, teacher, trace, generation, feedback and all-row
prefill. The driver and arena checks come from the original guarded
Stack client. K2RT owns all device allocations and KV. The frontend
uses leases and one session. Programs access no private KV contents.
The names in the serialized protocol stay unchanged. The binary identity
changes and requires a separate link, admission and numerical comparison.
The fixed-geometry history is not a performance claim. Real device execution
and official comparisons remain subject to the process owner.
