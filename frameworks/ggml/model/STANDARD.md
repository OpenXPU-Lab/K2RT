# Dense GGUF application entry

Use [frontend.py](frontend.py) for standard GGML, direct Stack and greedy
generation. It prepares arguments for the existing owner. It never chooses
a faster route on the caller's behalf, loads a provider or starts a process.

- [Build the clients from a clean checkout](#rebuild-and-checks).
- [Choose a route and its output rows](#route-selection).
- [Prepare identical Mini WikiText inputs](#mini-wikitext-blocks).
- [Reuse a short Stack owner for independent blocks](#independent-corpus-blocks).
- [Compare a fixed continuation](#mapping-an-existing-fixed-token-run).
- [Separate legacy timing and current GGML evidence](#timing-and-equivalence).
- [Replay teacher inputs or generate tokens](#teacher-replay-and-natural-generation).
- [Check the complete all-row archives](README.md#complete-prefill-captures).
- [Hand off a split GDN model](#split-fused-gdn-handoff).

Use the original GGUF and little-endian int32 token IDs, including BOS
when required. Bind both full-file SHA-256 digests. Keep paths, stamps,
request bodies, activations and scores private. The two clients deliberately
link different provider sets. The caller uses the same request API for both.

```python
from frameworks.ggml.model import frontend as model_api

job = model_api.prepare(model, ids, model_sha256=model_hash,
                        input_sha256=ids_hash, route="cpu", prefix=512,
                        batch=512, width=129, output="all")
argv, bindings = job.command(scores)
```

For any Stack request, give `job.inspection` to the process owner first.
It returns the exact argv to inspect the plan without opening a device.
Standard GGML returns `None` and checks the request at execution. Retain
the same executable, input identities, working directory and build edition
throughout. For example, the same complete prompt can run as four waves.

```python
job = model_api.prepare(model, ids, model_sha256=model_hash,
                        input_sha256=ids_hash, route="stack-short",
                        prefix=512, width=129, output="all")
inspection_argv = job.inspection
# Require successful inspection. Use the unmodified single stdout line.
line = stdout.decode("ascii").removesuffix("\n")
argv, bindings = job.command(scores, hidden=hidden, bdf=bdf, observed=line)
```

The controller resolves the executable and all libraries, retains custody
of the inputs, binds the exact command and request variables to the approved
environment and checks health and release. Each execution uses fresh output
paths. Neither the inspection nor `bindings` is an execution grant.

On an integrated checkout, a Stack controller with a verified current
package can call [`compiler.kl1_model_routes.bind_command`](../../../compiler/kl1_model_routes.py)
with the same job, limits, actual inspection argv, inspected executable
digest, raw line, installed resources, build and external approval. It
calls `job.command` and returns the ticket, argv and environment additions.
Use that single result. Do not reconstruct argv or transfer the approval
to another process. The standard GGML client is outside this registry.

## Route selection

| Request | IDs supplied | Output choice | Returned data and verifier in `frontend` |
|---|---|---|---|
| Standard GGML | prefix then optional fixed continuation | `all`, `last` or `score` | FP32 scores, `standard_completion` plus independent score checks |
| `stack-short` | 512 IDs for width 64, 128 or 129, or a single wave of 128 or 129 IDs | `all` | hidden and scores, `prefill_completion` |
| `stack-long` | 128 or 129 IDs matching width, or 512 at either width. New long bundles can also use 768 or 1024 IDs at either width | `all` | hidden and scores, `prefill_completion` |
| `stack-corpus` | 1 to 12 complete independent 512-ID blocks in one file | `all` | two continuous FP32 archives, `review_corpus.review` and the quality stream reader |
| `stack-audit` | prefix, six teachers, optionally six pollution IDs | `all`, `last`, `none`, `full-last` | hidden and scores including replay, `graph_completion` |
| `stack-generate` | prompt only, separate CPU EOG file | `last` | choices, hidden and scores, `generate_completion` |
| `stack-feedback` | same input as generation | `last` | natural and replay triples, `feedback_report` then `feedback_completion` |

Use lowercase names exactly. The standard mask determines returned
logits. Stack audit also controls where the last block narrows. A standard
`last` run does not prove equivalence to either Stack shortening rule.
Standard modes consume fixed IDs and do not sample. Greedy generation is
available only on short Stack with an admitted geometry. It returns token
IDs, not decoded text. No route changes on error.

### Client placement

| Route | Client and placement | Required identity |
| --- | --- | --- |
| cpu | upstream GGML CPU schedule | CPU-only registry and client |
| plain | upstream GGML on KUNLUN0, bridge disabled | original or separately pinned patched upstream |
| project | same GGML frontend, ordinary projections | K2RT graph, model and scratch enabled, group 0 |
| capture / duo | same as project, eligible groups only | corresponding K2RT group mode |
| stack-short / stack-long | direct Stack 1.3, CPU embedding and CPU Q6_K head | separate short or long library, compile with capture support, both runtime masks zero |
| stack-corpus | short Stack 1.3, four 128-row calls per block | guarded corpus-only client, both masks zero, no QKV trial |
| stack-audit / stack-generate / stack-feedback | direct short Stack 1.3 with the same CPU endpoints | graph teacher, greedy and fixed replay programs, both runtime masks zero |

All standard modes use the original model loader on a single file
descriptor, the original vocabulary, one llama_context, four threads,
F16 KV and requested Flash attention. Input lookup, final normalization
and the output matrix are scheduled by upstream. Enabling GPU layers or
requesting Flash does not prove head location, precision or kernel use.
The standard client never requests private embeddings or KV contents.
It supports the checked plain Llama GGUF v2/v3 roles including seven Q4_0
projections, F32 normalization weights, Q4_0 embedding and Q6_K head.
The standard path has no model name or layer count dispatch table.
A missing KV head count defaults to the query head count, the rotary
dimension to the key head width, and the rotary base to 10000 as in
`f68cd9ff/src/llama-model.cpp`. Present fields must keep their wire types.
Matrix dimensions must still match. For the upstream llama tokenizer,
the SentencePiece default requires BOS unless explicitly disabled.
The direct Stack contract keeps explicit fields, v3 and its own bounds.
A different architecture or non-neutral scaling requires a separate
mapping. Group support is narrower than graph support. A 4096-wide input
may go through ordinary GGML without any group hit. Original community
fast paths stay under the control of the independently pinned library.
Do not assume a fast path is eligible on the 2048-wide GQA geometry.

`job.geometry` reports necessary conditions before the controller picks
the pinned libraries. The slot count covers only the seven block
projections per layer. Common plus model attach require K in 32..16384
in steps of 32 and N in 64..16384 in steps of 64. A positive count does
not guarantee registration, memory availability or dispatch. For example,
the following directories give different placement constraints.

| H, KV heads, head width, FF width | Q4 slots by shape | Group input shape | f68 Q6_K shape |
| --- | --- | --- | --- |
| 32, 32, 128, 11008 | 224 of 224 at 32 layers | no | yes at 32000 |
| 32, 4, 64, 5632 | 154 of 154 at 22 layers | yes | yes at 32000 |
| 16, 2, 128, 6144 | 294 of 294 at 42 layers | yes | no at 130560 |

The f68 head requires a contiguous non-view weight, K of 2048 or 4096,
N of 32000, at most 512 rows and enabled `KUNLUN_Q6_K_SDNN`.
Inspect the actual schedule for every other head. Keep Q6_K intact.
`single_m1_try_execute` and `single_pp_try_execute` can consume a graph
or prefix before ordinary projection interception. Record the first
unconsumed node and executed calls separately. In ordinary Common,
Wave60 eligibility excludes the V7 single-row path even at M1. With
Wave60 and W8_PP enabled, K4096 N11008 can require 45088768 bytes of
temporary HBM for full dequantization followed by three FC panels of
4096, 4096 and 2816 columns. Do not reuse the 2048-wide scratch bound.

Context capacity is 256, 512, 768 or 1024. Logical and physical GGML
batch sizes must match and fit the context. The positive wave width may
be as large as that batch size. After the prefix, every additional ID in
the file is appended in order at M1, reusing the committed prefix in the
same context. Each process starts with empty KV.
For eight consecutive output distributions use a prefix and seven real
continuation IDs with `output="last"`. For the 512-position corpus use
`output="all"` or `"score"`. The latter delivers positions 256..511.
Only positions 256..510 have next-token targets. Report width 512 and the
8×64, 4×128 or 3×129+125 partitions separately. Stack accepts only its
own explicitly bound shapes. It has no upstream 512-row single call.

For 768 or 1024 IDs use `capacity=prefix` and `batch=512` with
`output="all"`. Match ID bytes, wave width, capacity and return rows
with the CPU control. See [long admission and counters](README.md#complete-prefill-captures).
No short bundle or older long executable gains this capability.

## Mini WikiText blocks

Use the integrated [quality index](../../../quality/k2rt_quality/contracts.py),
the unmodified raw WikiText-2 test split, the complete authorized Mini
little-endian i32 sequence and the registered Q4_0 GGUF. A text prompt,
a token count, a block digest alone or a sequence without its unscored
tail cannot stand in for those inputs. The existing independent inventory
check is `python3 -IB quality/check.py corpus m "$RAW" "$SEQ"`.

From a trusted controller using the integrated checkout, supply a new
directory under a private parent. This is the complete preparation step.

```python
from frameworks.ggml.model.wiki_inputs import prepare_blocks

jobs = prepare_blocks(model, raw, seq, new_dir, [510], widths=(64, 128))
split, wide = jobs[510, 64], jobs[510, 128]
inspection_argvs = (split.inspection, wide.inspection)
```

The two plans use the **same** `510/ids.i32` and SHA-256. Use `(64,)`
or `(128,)` to prepare just one split. The function verifies the entire
sequence before selecting whole blocks, then calls `prepare_many`. Use
one cold owner per plan and retain distinct output directories. Keep the
ID files in place until closure. Do not reuse a failed preparation.
For a large selection, budget one descriptor per distinct block plus
the model or split the request into smaller groups.

There are 559 complete 512-token blocks (zero-based 0..558) and 375
tail tokens. Copy exactly 2048 bytes at byte offset `2048 * chunk`
without prepending or replacing BOS. Both plans deliver all rows. Score
logits 256..510 against IDs 257..511. For local logit position `i`,
the global target is `512 * chunk + i + 1`. Block 510, logit 400 targets
261521. Never borrow the next block's first token as a label.

The F16/Q4 CPU comparison uses this same sequence and 255 targets per
block. Its single 512-row call has a different execution order from
8 × 64 and 4 × 128. Use the matching CPU SPLIT and W128 controls for
partition comparisons. The F16 file remains with its original CPU reader.
The new plans are Q4-only. No corpus metric follows from preparing them.

For standard CPU controls, pass that block's file, `wide.model_sha256`
and `wide.input_sha256` to the same `prepare` API. Keep prefix, context
and batch at 512. Compare width 512 with `score`, then 512 with `all`,
then the matching wave width with `all`. On the integrated quality tree
use `quality/check.py rows` with `--mini-block` to align the 255 targets
to the original shard. Historical NLL alone cannot establish agreement
of either the argmax or the full distributions.

### Independent corpus blocks

Use the integrated [build](../../../tools/kl1/build.py) with the same
approved inputs as [Direct Stack](#direct-stack). Supply a fresh output
directory. Build the corpus client separately.

```sh
python3 -IB tools/kl1/build.py short "$COMMON" "$XRE" "$XDNN/so" \
  "$IMAGES_384" "$FRONT/ggml/include" "$PINNED_GGML_LIB" "$WORK/corpus" \
  --accept-header "$ACCEPT" --corpus
```

This guarded build defines `K2RT_CORPUS=1`. The only capability line is
`corpus512` followed by LF. It requires its own approved CLI digest and
package. Existing short and long builds do not accept this request.
Use the existing model API for both the plan and the command.

```python
from frameworks.ggml.model.wiki_inputs import prepare_corpus
from frameworks.ggml.model.model_prefill import budget

job = prepare_corpus(model, raw, seq, new_dir, start=509, count=2)
inspection_argv = job.inspection
# After successful inspection of this exact package by the process owner
observed = stdout.decode("ascii").removesuffix("\n")
resources = budget(job, observed)
```

This example writes blocks 509 and 510 to `new_dir/ids.i32`. The raw
sequence and model must match the Mini index. For other approved inputs
use `prepare` with `route="stack-corpus"`, `capacity=batch=prefix=512`,
`width=128`, `output="all"` and the digest of the complete ID file.
Inspection uses `k2rt-model corpus --plan-corpus MODEL IDS`. Use the
controller's `bind_command` with the original observed line. It delegates
to `job.command` to bind `CORPUS_PLAN`, the model and input digests and
`k2rt-model corpus --corpus BDF MODEL IDS SCORES HIDDEN`.

All calls use one fresh owner and the original Q6_K head. For B blocks
and L layers, expect 7L weight uploads, 4B commits, 28BL Dense submissions,
4BL Flash completions, B−1 cursor resets and 5B snapshots. The final
cursor holds 512 rows. Each append event starts with stage 0, local KV
position and global file row. A cut records `[5,0,revision]` between
blocks. Verify the complete receipt against the inspected plan. Truncation
discards logical rows and makes no claim about physical erasure. Before
accepting reuse, compare every hidden and score word of the second block
against that block run alone from a fresh process. Keep the program,
token bytes, provider, numerical settings and wave order fixed. Reject
a partial group on any error. Preserve failure evidence.

Allow `512 * B * 4 * (2048 + vocab)` bytes for the two private archives,
plus separate space for receipts and scores under review. At Mini's
130560 columns twelve blocks require 3,258,974,208 archive bytes. The
binding covers the entire group. In `positions.json` pin the canonical
plan digest, the exact receipt bytes and both complete archives, along
with model, input, identity and contract. Use the integrated quality
reader after successful closure.

```sh
python3 -IB quality/check.py compact positions.json "$PIN" out ids.i32 \
  scores.f32 group.json --hidden hidden.f32 --corpus 509 "$SEQ"
```

`review_corpus.review(receipt, pins)` checks decoded events and counters.
The quality reader also verifies the original bytes, sequence slice,
per-block scores and stream lengths. Keep the block index and all 255
target losses per block. Only matching output archives support full
distribution comparisons. Do not reuse single-block timings or claim
a speedup from a reduction in weight uploads.

## Mapping an existing fixed-token run

The original fixed-token client reads a whitespace-separated decimal
token file. A file called `corpus.ids` can designate different sequences
even on the same model. Use the digest of the complete approved source,
including unused tokens. The following is a **new common control** using
the existing application API. Supply the vocabulary size from the
validated GGUF and an independent digest for the model. The caller owns
all input and output paths.

```python
from pathlib import Path
from frameworks.ggml.model import frontend as model_api

raw, labels, options = model_api.teacher_window(
    Path(decimal_ids).read_bytes(), decimal_sha256=decimal_pin,
    prefix=512, steps=8, vocab=v, capacity=1024, batch=512, final_only=False)
with open(ids, "xb") as fp:
    if fp.write(raw) != len(raw):
        raise OSError("incomplete tokens")
requests = [dict(ids=ids, route=route, **options) for route in routes]
jobs = model_api.prepare_many(model, requests, model_sha256=model_hash)
```

Integer sequences still work without `decimal_sha256`. The bytes form
requires an independent pin and checks the whole file before use. Keep the
pin and all eight labels in the comparison record. The submitted file
contains 519 little-endian int32 IDs (2076 bytes). The last label is
outside KV and cannot be authenticated by that file alone. Do not change
BOS or retokenize. For each job, use `job.command(new_scores)` and
`standard_completion(job, report)` with its own approved process and
fresh output. The first call is `[0,512,511,1]`. Seven one-row calls
follow through `[518,1,0,8]`. Compare all eight vocabulary rows, including
the final prediction. The score file has `32 * vocab` bytes.

| Original fixed-teacher control | Context | Prefixes in process order | Output rows per prefix |
|---|---:|---|---:|
| MiniCPM5 Q4_0 | 4608 | 63, 64, 65, 127, 128, 129, 512 | 8 |
| TinyLlama Q4_0 | 2304 | 64, 128, 512 | 8 |
| Llama 2 7B Q4_0 | 1024 | 64, 128, 512 | 8 |

Those runs used the f68 frontend, four threads, batch and microbatch
512, F16 KV, one sequence, requested Flash and one PD. Each prefix
started with cleared KV in a **shared** model process. Standard GGML
runs a fresh process with a maximum context of 1024. Only the last model
matches the original capacity here. Earlier prefixes can affect residency
even when KV is empty. An individual control cannot establish equality of
the whole historical sequence of requests. In the old `final_only=0`
mode each prefill call returned its own last row. `output="last"` can
match that mask only for a one-wave prefix. The helper rejects other
splits unless the original used `final_only=1`.

### Timing and equivalence

Keep these comparisons separate and pin the actual modules and environment
of each run. The following labels refer to distinct implementations.

| Arm | Existing interface | Evidence boundary |
|---|---|---|
| Community f68 | `plain` with the original host libraries and a separately approved repaired kernel set | Record PP_FAST and M1_FAST separately. Both default on when unset in f68. The dedicated 4096-wide Llama graph cannot be assumed on 2048-wide GQA. |
| MAIN54 | `plain` with the matching patched backend and Common pair | Identify queue-only, resident or adaptive arm and record the actual queue, cache and hit counters. A preload-based arm is incompatible with the guarded client. |
| Original 56b projection bridge | Historical runner only for graph-enabled runs | This backend has neither model registration nor scheduler scratch lookup. It cannot satisfy `project`, `capture` or `duo` today. Never label a bridge-disabled `plain` run as a projection hit. |
| Joint GGML bridge | `project`, `capture`, `duo` with the matched [joint family](../kl1/README.md) | Verify the actual model attachment, scratch, graph and group records. Only the two smaller model families had the paired joint teacher checks. K4096 does not qualify for the group path. |

The historical 56b comparison kept `KUNLUN_W8_PP=1`, `KUNLUN_V7_GEMV=1`,
`KUNLUN_W8_SCRATCH_MB=8`, `KUNLUN_PP_W4=0`, `KUNLUN_PP_W8=0`,
`KUNLUN_M1_FA_1024=1` and `KUNLUN_PP_FA=1`. Its ordinary control explicitly
set both FAST bits to zero, enabled activation sharing and disabled the
RMS queue. This can isolate the bridge, but it cannot stand in for the
fast community baseline. Keep a separate fast-enabled comparison with
the original eligibility and actual execution evidence. The similarly
named `W8_PP` and `PP_W8` settings are different. A cold baseline must
also match prefill output selection, KV initial state, device placement,
input and weight digests, prefix history, sampling, and synchronization.

For a time-only comparison the earlier greedy loop cleared and synchronized
KV before the timer. Initialization was separate. Prefill ended after
retrieving the requested logits. First-token time included the first
argmax. For `S` generated tokens only `S-1` one-row decode calls ran, and
each step timer covered decode through logits retrieval. Report prefill
as `1000 * P / pp_ms` and decode as `1000 * (S-1) / sum(step_ms)`.
Wall time also included token selection. Report the full wall interval
separately. Teacher runs including loss and file writes, six-thread
upstream PP/TG microbenchmarks, and four-thread cold greedy runs have
different denominators. Compare numerical evidence before alternating
unprofiled runs with the same timer. Preserve failures and both orders.

The standard client synchronizes every batch and writes all selected
rows. Its receipt establishes the submitted call stream only. It does
not report those internal timers or run greedy decoding. The 56b and
joint teacher checks, whole-window elapsed time and submission counts
cannot price this client. Use a separately qualified timing executable
for a speed claim. A different compiler, graph partition, image set or
context needs its own evidence.

## Split fused GDN handoff

The inspected Qwen4exp trunk uses fused `attn_qkv_gate` and
`ssm_beta_alpha`. The pinned f68 loader in `src/models/qwen4exp.cpp`
requests separate QKV, gate, beta and alpha weights. Neither the dense
client nor Stack can serve that directory. Preserve the external Strata
owner, its compatible loader and its individual main and PLE files.
Only the existing authorized controller may make this handoff.

```python
from runtime.strata.local41 import validate_weight_receipt
from frameworks.ggml.model.frontend import strata_inputs

verified = validate_weight_receipt(receipt, model_path, ple_path, True)
roles = strata_inputs(verified)
```

Use absolute paths and the live verification result in the same trusted
process. The adapter rechecks file identity and reads the directories.
It does not recompute payload hashes or authenticate arbitrary serialized
receipts. Retain the files unchanged until the original owner closes.
`files` holds ordered model and PLE records with paths, byte lengths,
digests and stamps. `layers` lists GDN or QSA and each gate, up and
down expert format. `mtp` lists prediction blocks separately.
The IQ1_M directory extent follows GGML type 29 and the 56-byte block
for 256 entries. This enables inspection without adding a compute path.
Placement, authorized expert sets, CPU fallback and startup remain with
the existing owner. This result has no launch command or price.

## Rebuild and checks

Run from a clean, integrated K2RT checkout on Linux x86-64. Use
Bash, Git, Python 3.10+, CMake, a C/C++17 toolchain and binutils. The
commands below use existing local inputs. Keep every output separate
and new. Check the source commit and each external library before use.
A successful host build alone gives no numerical or deployment approval.

### Standard CPU client, original GGML and CPU tokenizer

Start from the pinned [upstream repository](https://github.com/UnagiDojyou/kunlunK200_llama.cpp/tree/f68cd9fffdbb8fa995ef0b912da33eeaafba004e).
Set `UPSTREAM` to a local clone and `WORK` to a nonexistent absolute path
outside both repositories. Use a host with AVX2, FMA and F16C. The following
builds a fresh CPU reference. For exact comparisons against a previous
deployment, use the matching signed libraries and compiler instead.

```sh
set -euo pipefail
umask 077
unset LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH GGML_BACKEND_PATH LLAMA_TRACE
REV=f68cd9fffdbb8fa995ef0b912da33eeaafba004e
test "$(git -C "$UPSTREAM" rev-parse --verify "$REV^{commit}")" = "$REV"
mkdir "$WORK"
FRONT="$WORK/upstream"
mkdir "$FRONT"
git -C "$UPSTREAM" archive --format=tar "$REV" | tar --no-same-owner -xf - -C "$FRONT"
cmake -S "$FRONT" -B "$WORK/cpu" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DGGML_NATIVE=OFF -DGGML_KUNLUN=OFF -DGGML_BACKEND_DL=OFF \
  -DGGML_CPU=ON -DGGML_OPENMP=ON -DGGML_CPU_REPACK=ON -DGGML_CCACHE=OFF \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$WORK/cpu" --parallel 1 --target llama
CPU_LIB="$WORK/cpu/bin"
NEW_CPU="$WORK/standard"
bash frameworks/ggml/model/build-standard.sh cpu "$FRONT" "$CPU_LIB" "$NEW_CPU"
(cd "$NEW_CPU" && sha256sum --strict -c libraries.sha256 SHA256SUMS)
for app in k2rt-ggml eog75; do
  LD_LIBRARY_PATH="$CPU_LIB" ldd -r "$NEW_CPU/a/$app" > "$WORK/$app.ldd"
  if grep -Ei 'undefined symbol|not found|libggml-kunlun|libxpurt|libxpuapi' "$WORK/$app.ldd"; then exit 1; fi
  for so in libllama.so.0 libggml.so.0 libggml-base.so.0 libggml-cpu.so.0; do
    grep -Fq "=> $CPU_LIB/$so " "$WORK/$app.ldd"
  done
done
```

The CPU build also links the existing `eog75` reader from this directory
in both passes. The guarded build omits it. Run only with the approved
CPU libraries and the original GGUF. Set `NEW_END` and `VOCAB_REPORT` to
fresh absolute paths in a private directory. For a repeatability check
run the second binary with distinct destinations and compare both files.

```sh
env -i LD_LIBRARY_PATH="$CPU_LIB" OMP_NUM_THREADS=1 \
  "$NEW_CPU/a/eog75" "$MODEL" "$NEW_END" > "$VOCAB_REPORT"
env -i LD_LIBRARY_PATH="$CPU_LIB" OMP_NUM_THREADS=1 \
  "$NEW_CPU/b/eog75" "$MODEL" "$NEW_END.b" > "$VOCAB_REPORT.b"
cmp "$NEW_END" "$NEW_END.b"
cmp "$VOCAB_REPORT" "$VOCAB_REPORT.b"
sha256sum "$NEW_END" "$VOCAB_REPORT"
```

Verify the model and executable digests, all four CPU library mappings
and the origin of this report before accepting the EOG set. Require one
CPU registry, a matching vocabulary, `eos_included=true`, one to 64
entries and exactly four bytes per entry. Bind the resulting end file
digest to the same model for both natural generation and feedback. A
declared EOS alone may miss other end tokens.

Keep reader identity and token identity separate. With the original
portable CPU libraries, GCC 12.3.0 reproduced the earlier `k2rt-ggml`
executable byte for byte (SHA-256 prefix `cf0d7088`). The two new
`eog75` builds agreed (`453f9d11`) and differed from the earlier
reader (`4cbbbb0b`). Both reproduced the previous end-token files on
the two checked models. Bind the full digests of the tools actually
used. These observations do not qualify another model or a freshly
compiled replacement library.

### Guarded GGML and the projection bridge

Use the same headers with the matching existing KUNLUN provider for
`plain`. For `project`, `capture` or `duo` build the
[GGML bridge](../kl1/README.md) using the original local Git checkout,
a qualified DUO56 prefix including the **repaired** 374-file set,
a compatible Rust library and an authorized SDK. Supply absolute paths.
`XRE` and `XDNN` are SDK roots. Both device clients require an owner
header defining global `void k2rt_accept78()` which fails on rejection.

```sh
export XRE XDNN JOBS=1
BRIDGE="$WORK/bridge"
bash frameworks/ggml/kl1/build.sh "$UPSTREAM" "$PREFIX" "$RUST_SO" "$BRIDGE"
env LD_LIBRARY_PATH="$BRIDGE/build/bin:$BRIDGE/native:$PREFIX/lib:$XDNN/so:$XRE/lib64" \
  bash frameworks/ggml/model/build-standard.sh guarded "$BRIDGE/llama" \
    "$BRIDGE/build/bin" "$WORK/guarded" "$ACCEPT"
```

Use a separate new build for a plain upstream library or an optional
managed bridge. Check the full dependency chain, including the bridge
native directory, before launch. The process owner must bind PD0,
scratch capacity, activation sharing, graph and model policies, and the
requested group mode. `plain` disables interception. Neither a registered
backend nor a requested mode proves a hit.

Check the executable and its recursive dependencies in the same clean
resolution environment as the target process, including `ldd -r` for
trusted builds and live mappings for the approved run. The build-time
client hashes alone cover only its direct GGML inputs. For a static
backend registry the model-specific shared libraries are:

| Use | Required resolution in addition to the executable and system libraries |
|---|---|
| All | `libllama.so.0`, `libggml.so.0`, `libggml-base.so.0`, `libggml-cpu.so.0` |
| PD0 | Also `libggml-kunlun.so.0`, `libkunlunk200.so.0`, `libxpurt.so.1` and `libxpuapi.so`, plus the separately bound kernel directory |
| Joint backend, even when disabled | Also `libk2rt_dense_q4.so` and `libk2rt.so`. Keep its matching `libllama.so.0` and provider together. |

Bind the approved repaired 374 files through `KUNLUN_KERNEL_DIR`.
Only use the qualified bridge prefix with the bridge build. The 384-file
Stack library is a different ABI family. The standard client and the
joint build from an existing prefix have no runtime dependency on the
repository's experiment directories. The historical Common rebuilds,
component benches and separate combo57 recipe have independent inputs.
Do not invoke them as part of launching a standard request.

In the joint process, set `K2RT_KL1_GRAPH=1`, `K2RT_KL1_MODEL_WEIGHTS=1`,
`GGML_KUNLUN_Q4_ACT_SHARE=1`, use the current authorized PD0 PCI value
and the approved scratch limit in `K2RT_KL1_SCRATCH_MIB`. Set
`K2RT_KL1_GROUP` to `0` for project or the exact requested group name.
Earlier joint controls used 64 MiB for Mini and 80 MiB for Tiny. Those
were scheduler scratch reservations, not device peaks or grants.
Verify `ggml_backend_kunlun_mark_model_q4` and
`ggml_backend_kunlun_sched_scratch_type` through the provider registry.
A graph's zero staged inputs and zero readbacks concern the projection
bridge. They do not include all GGML transfers or CPU logits.

### Direct Stack

Use [the offline build](../../../tools/kl1/build.py) on the integrated
tree. Supply the reviewed Common prefix, SDK roots, XDNN library
directory, sealed 384-file set, original pinned GGML CPU pair directory,
and a trusted admission header. The controlled recipe used Rust 1.85.1
and GCC 12.3.0. The CPU libraries above are not interchangeable with the
pinned pair unless their hashes match. Keep the Common and XRE SONAME
aliases, including `libxpurt.so` pointing at `libxpurt.so.1`.

```sh
for edition in short long; do
  python3 -IB tools/kl1/build.py "$edition" "$COMMON" "$XRE" "$XDNN/so" \
    "$IMAGES_384" "$FRONT/ggml/include" "$PINNED_GGML_LIB" "$WORK/$edition" \
    --accept-header "$ACCEPT"
done
```

The build verifies Rust, Dense, the CLI, seven linked objects and live
ABI negotiation before publishing the first-party files and receipts.
Use an admission-enabled `k2rt-model` build for all device commands and
their aliases. A build without `--accept-header` is for offline plans,
supported capability queries and ABI checks. Its CLI rejects execution
before opening the model or creating outputs.
Use Core 1.0, Dense 1.2 and Stack 1.3. Keep runtime group and capture
masks at zero. The 374-image provider needs its own GROUP56 ABI. Do not
combine the providers. The older low-level six-argument model link
recipe is for its original pinned pair only.

### Checks and evidence

```sh
python3 -IB -m unittest discover -s frameworks/ggml/model/tests -p 'test_*.py'
python3 -IB frameworks/ggml/model/tests/test_wide.py
python3 -IB frameworks/ggml/model/tests/test_review75.py
```

To replay the eight archived short-edition Stack controls on an integrated
checkout, run `python3 -IB quality/check.py wide-summary`. The
[summary reader](../../../quality/k2rt_quality/wide_summary.py) checks the
fixed-prefix comparison at 128 and 129 rows per wave. It uses compact
evidence, does not reread the large streams, and assigns no price. Use
the [complete capture checks](README.md#complete-prefill-captures) when
admitting new outputs.

`standard_completion(job, report)` checks one application report decoded
from stdout against the requested calls. Each tuple gives the zero-based
input position, rows, skipped rows and cumulative returned rows. Require
successful process exit, exact output extent, full score verification,
root and model release, actual bridge and group accounting and separate
health evidence before accepting a run. A partial file after failure
carries no success status. The client never retries a failed decode or
silently changes backend. No timing or deployment is inferred.

## Teacher replay and natural generation

The following calls prepare arguments for the existing guarded process
owner. Keep the original inspection line from `job.inspection`
without its final LF. For the trajectory modes `wire` preserves the
exact field order from the binary. Reordering it invalidates admission.
The controller retains descriptor, mapping, generation, permission, health
and exit checks. Constructing an Invocation grants no authority.
`job.verify_inspection(line)` returns the validated Stack declaration for
Compiler nomination. It checks the argument dialect and the declared
call order. An inspection is a separate process from execution. The owner
must independently bind the original files, binaries and live session.

For `full` and `wide`, `job.wire` is canonical JSON used for hashing.
Feed `job.command` the actual ordered stdout from the corresponding
inspection, removing only its terminating LF. `job.verify_inspection`
checks both the declaration and byte order required by the executable.
Never substitute a sorted or pretty-printed copy of the plan.

```python
from frameworks.ggml.model import frontend as model_api

teacher = model_api.prepare(
    model, ids, route="stack-audit", model_sha256=mh, input_sha256=ih,
    prefix=p, width=64, capacity=256, batch=64, output="last")
# Use the response to teacher.inspection.
teacher_argv, teacher_env = teacher.command(
    scores, hidden=hidden, bdf=bdf, observed=teacher_line)

natural = model_api.prepare(
    model, prompt, route="stack-generate", model_sha256=mh, input_sha256=ph,
    prefix=p, width=64, capacity=256, batch=64, output="last",
    limit=limit, eog=end_file, eog_sha256=end_hash)
# Use the response to natural.inspection, in a separate run.
natural_argv, natural_env = natural.command(
    gen_scores, hidden=gen_hidden, steps=trace, bdf=bdf, observed=natural_line)
```

For graph audit, use capacity 256 or 512, prefill width min(64,p), then
six actual teacher IDs. `dirty=True` adds a six-ID suffix that differs from the teachers.
The output selection applies only to prefill.
The `calls` tuples include replay. Check revisions, truncations and
source positions with `model_teacher.events(plan, audit=True)`.
For generation the prompt has exactly p IDs. The trusted tokenizer supplies
all sorted unique EOG IDs in a separate little-endian i32 file. Capacity
is 256 and p + limit − 1 must fit. Before execution `calls` contains only
prefill. A stop token counts as a decision and is never fed back.

Decode the complete stdout with `model_evidence.decode` and use fresh
binary input streams for hidden states and scores, in that order. Pass the
authenticated output hashes from the process owner.

```python
from frameworks.ggml.model import frontend as model_api

teacher_summary = model_api.graph_completion(
    teacher, teacher_report, hidden_fp, scores_fp, hidden_sha256=hh, scores_sha256=sh)
natural_summary = model_api.generate_completion(
    natural, natural_report, trace_bytes, gen_hidden_fp, gen_scores_fp,
    steps_sha256=th, hidden_sha256=gen_hh, scores_sha256=gen_sh)
```

Graph verification compares both streams during replay and recovery.
Generation verifies first-maximum ties, token feedback, termination,
counts and actual calls. `model_generation.inspect(folder,pin,binary=True)`
also accepts the original natural.v1 packet for a separate quality owner.
These checks require no SDK. They do not infer the actual projection
implementation from a zero legacy path counter.

### Full-width FFN with one head row

For a graph audit only, `output="full-last"` selects model policy 3 on
the same CLI. Use its own authenticated binary and plan. The Stack still
accepts exactly three physical modes. Intermediate prefix waves use NONE.
The terminal wave uses ALL, including the final FFN and output RMS. The
driver checks the complete delivery before selecting its final contiguous
2048-word vector. The CPU Q6_K head runs at width 1. All subsequent teacher
and replay steps use the original one-row LAST. The existing LAST policy
continues to narrow the last block before the FFN.

`Invocation.calls` counts physical deliveries. `Invocation.widths` lists
(device rows, head rows) for every append, omitting cuts. Only selection 3
adds this list as `widths` to the receipt. Event columns 10 and 12 still
count the actual transferred rows and bytes. The two files retain only the
head rows, indexed by their original absolute positions. For P=81 the
prefix pairs are (0,0), (17,1). The terminal download is 139264 bytes,
of which 8192 bytes enter the hidden archive. No additional root is needed.
For P=65 the second pair is (1,1).

To isolate the numerical change use identical clean inputs, the same
batch history and independently authenticated runs. Compare terminal
hidden bytes to ALL. For the one-row head use [cross cell 1](HEAD-CROSS.md)
on that hidden vector. The batch-width head can round differently.
Verify the six later teacher rows and replay separately. Match physical
commands using the controller's receipts. No runtime policy flag, program
mask or transfer of previous executable eligibility is implied.

### Natural choices followed by teacher replay

Select `stack-feedback` with the same prompt, EOG set and bounds as
`stack-generate`. Use its own `feedback --plan-feedback` line and a
fresh directory. Keep the original `kind` in the inspection. The owner binds the actual stdout, six distinct files,
their SHA-256 digests, model, tokenizer and policy in the same run.

```python
from frameworks.ggml.model import frontend as model_api

job = model_api.prepare(
    model, prompt, route="stack-feedback", model_sha256=mh, input_sha256=ph,
    prefix=p, width=64, capacity=256, batch=64, output="last",
    limit=limit, eog=end_file, eog_sha256=end_hash)
argv, env = job.command(folder/"scores.f32", hidden=folder/"hidden.f32",
                        steps=folder/"steps.i32", bdf=bdf, observed=feedback_line,
                        fixed=(folder/"fixed_steps.i32", folder/"fixed_scores.f32",
                               folder/"fixed_hidden.f32"))
# After an independently admitted and closed process, output_hashes maps
# those six basenames to the digests collected by the controller.
result = model_api.feedback_completion(job, model_api.feedback_report(stdout_bytes),
                                       folder, output_hashes)
if not result["exact"]:
    raise ValueError(result["agreement"])
```

For n decisions, read n natural rows and 2n−1 fixed rows. After rewind
to zero, all n fixed rows use the natural choices. After truncation to
the prompt, only the n−1 decode rows run again. One decision requires
only the first rewind. A valid non-exact record identifies the first
different hidden or score word. Missing data, changed token ancestry,
malformed counters or a conflicting difference count reject the record.
These checks confer neither pricing nor deployment authority.
