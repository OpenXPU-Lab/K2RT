# Contiguous KV sessions for KL1

[Build the joint Dense and KV owner](../../dense_q4/STACK.md). Use one Rust library, one Dense DSO and the original projection bindings. The older standalone commands below remain available for compatibility.

`k2rt_kv_get_api` negotiates the optional 1.0 table in
[k2rt_kv_session.h](k2rt_kv_session.h). It shares the existing Dense owner
and Common runtime mutex. The adapter can supply already projected, rotated Q
and K and the new V. It does not have to construct a GGML graph. Existing
Dense, model and Flash entry tables retain their sizes. The default service
does not load this experiment.

## Projected input

[GQA 1.0](k2rt_gqa.h) extends this same session with three Q4_0 projections,
two ordinary adjacent-pair rotations, both cache writes and one attention
operation. Use the compiler and binding examples
to validate graph roles and byte intervals. Call GQA.open instead of KV.open
and GQA.project instead of KV.layer. The KV cursor and all other calls below
stay the same. The consumer supplies normalized F32 X. This scope ends at
the attention result before its output projection.

Before opening, bind either a Dense-owned weight via GQA.loaded or a model
registration with its post-upload generation. GQA.open snapshots all layers.
Unload, re-upload and detach of referenced weights fail while the session
is live. A model registration must use independent storage. An overlapping
registration or arena acquisition is rejected before writing the new span.
Keep all external allocations valid until their last user has drained.

Keep the process configuration fixed. For this table only, leave
`KUNLUN_W8_PERROW` unset or select `all`. Leave `KUNLUN_W8_PT`,
`KUNLUN_W8_PP`, `KUNLUN_V7_GEMV` and `KUNLUN_W8_QUANT_SDNN` unset
or set to `1`. A batch-wide activation scale could leak future token
magnitudes into earlier projections. Separate M1 and prefill arithmetic
and the choice of rotation path can still affect cross-batch equality.

## Lifetime

1. Plan the session with [kl1_kv60](../../../compiler/kl1_kv60.py) and
   compare all seven byte counts with the C table's `plan`. Reserve separate
   roots for live inputs and results, with guards. Leave room for weights,
   Common workspace, programs and the actual device's other reservations.
2. On the thread that owns the Dense device context, obtain the generation
   from Flash.context. Bind a nonzero model epoch to the weights, position
   convention and arithmetic settings. Zero-initialize a cursor and call
   `open`. A nonzero cursor on error still needs cleanup. A failure that
   left only an unpublished root is handled by closing the Dense context.
3. Call `begin` at exactly the committed length. For every layer in order,
   bind Q, new K, new V and Y to four disjoint ranges in live managed roots.
   Call `layer` and check the result. Only call `commit` when all layers
   and downstream checks for this batch have succeeded. A cursor is replaced
   after every accepted mutation. Do not reuse a copy.
4. `cancel` abandons a pending batch. `truncate` shortens a committed
   prefix. Both retain the physical slots. Every subsequent layer overwrites
   its newly visible rows before reading them. Never publish outputs of
   abandoned, failed or incomplete batches.
5. Read `stats` before closing. A backend failure after submission poisons
   the context. No retry or alternate computation is permitted on that
   context. Close on the same thread, retaining the cursor if the fence or
   retirement has failed. Keep the context and any referenced buffers alive
   until completion has been proved. A successful KV close checks guards
   and retires the root. Reclamation is deferred to Dense.root_fence, arena
   pressure or final close. A new open can fence a retired lease under
   pressure. This also works for a pool that fits only one session.

The root stores interleaved half-precision heads in physical token order,
followed by immutable identity indices and a shifted causal mask template.
For 42 layers with two heads of width 128, capacity 1024 and at most 129 rows
per append, the two planes occupy 44,040,192 bytes. The indices add 4,096
and the mask adds 1,056,768. Initialization uploads the entire 45,101,056
bytes, including zeros for all physical slots. The two guards add another
512 bytes of reserved capacity. Cold transfer counters cover payload only.
The input and output roots, casts, Flash scratch and guard transfers are
separate. See the layout and proof fields.

## Numerical and ownership limits

This table covers one causal sequence and one dense owner on PD0. The two
head layouts are D128 with 16 Q and 2 KV heads and D64 with 32 Q and 4 KV
heads. The short build supports 256 and 512 slots. The long build adds 768
and 1024. Both allow 1 through 129 new rows per call. Keep physical slot
order and the 512-key reduction partition fixed. Reordering a live key
across partitions can change PV rounding. No packed multiple sequences,
offset RoPE remapping, sliding, page remapping or implicit cache compaction
is admitted.

The caller certifies finite Q, K and V including conversion to binary16.
The ABI checks spans, layouts and identity, and does not scan input values.
Masked coordinates can still participate in physical reads. A finite mask
or a zero multiplier cannot sanitize a hidden NaN. F16 input uses the
original words and a synchronous device copy. F32 input explicitly uses
Common SET_ROWS with its identity indices. Neither branch claims bitwise
agreement with an independent vendor cast. The consumer uses ROW58 and
the existing `flash59_policy` plus explicit `K2RT_KL1_TG58=0`. It has no
implicit alternate arithmetic. Keep these settings fixed across the session.

## Verification and dependencies

From the source root, with a fresh output directory under an existing parent,
run the following commands on Linux.

```sh
cargo build --release --locked --offline
bash runtime/kv_cache/kl1/test.sh "$PWD" "$PWD/target/release" "$NEW_OUTPUT"
```

The tests use the real Rust buffer pool, native arena, Dense and Flash C
interfaces. Host substitutes implement the backend transfers and emit output
markers. They check the full visible KV and mask geometry, canceled tails,
rewinds, stale epochs, tight-capacity reopen and failures during upload,
write, Flash and close. The Python emitter supplies numerical layouts used
by C++ calls to the actual ABI. These tests do not measure hardware speed
or validate softmax on a device.

`build.sh ROOT COMMON_PREFIX XRE_PREFIX XDNN_LIB_DIR RUST_SO short|long NEW_OUTPUT`
is a separate link check using externally supplied, pinned dependencies. It
builds twice, compares the libraries and checks the six exported tables.
It never opens a device. Keep the original Kunlun
and llama.cpp notices with their
respective sources. The new K2RT glue is Apache-2.0. No SDK, weights,
accelerator binaries or upstream runtime are included here.

## Complete layer

[Block 1.0](k2rt_block.h) adds a full dense layer to the same translation
unit. See the layer evidence and scope.
Each call records a separate completion bit. A Flash success can advance
the KV cursor before a later FFN failure. Keep the returned cursor even
on error, read the status and close. Never publish a partial result or
retry an in-flight command. The original SDK can abort a process on fatal
errors, so the external isolation and recovery checks still apply.

[Stack 1.0](k2rt_stack.h) exposes the layer sequence through one
`k2rt_stack_get_api` table in this library. Model load binds the ordered
layers and owned norm copies. A run validates all live views before begin,
then alternates two activation banks in a single scratch reservation.
It commits the whole KV interval only after the requested final normalization
succeeds. NONE has no output and skips that normalization. The token lookup
and vocabulary head are external. After a successful Stack call, an error
in the head must not cause a second append at the same position. See the
scope and tests.
