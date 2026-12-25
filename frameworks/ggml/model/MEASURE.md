# Short resident teacher measurement

This is an isolated measurement executable, not a mode of the normal
client. The trusted build owner adds `#define K2RT_HOT_TEACHER 1`
after the complete original admission header in a **new** header. Keep
both hashes. Use the same controller hook and plain runtime masks. In a
clean build with the pinned compiler and inputs run

```sh
here=frameworks/ggml/model
( cat "$ACCEPT"; printf '\n#define K2RT_HOT_TEACHER 1\n' ) > "$NEW_ACCEPT"
bash "$here/build.sh" --runtime-pins "$RECEIPT" "$PIN" short "$COMMON" \
  "$GGML_INCLUDE" "$GGML_LIBS" "$RUNTIME" "$NEW_OUTPUT" "$NEW_ACCEPT"
c++ -std=c++17 -pthread -Wall -Wextra -Werror -O1 -fno-fast-math -ffp-contract=off \
  -Iinclude -Iruntime/dense_q4 -Iruntime/kv_cache/kl1 -Imodels/native_stack \
  "$here/tests/test_measure.cpp" -o "$NEW_TEST"
"$NEW_TEST"
```

The short C++17 client uses the same model.cpp, Stack 1.3 run_io and
CPU head as graph. No device trace, mask, capture, extra image, new DSO
entry or change to the application ABI. Use separately verified short
libraries, one per process. The original build without the measurement
macro does not include this CLI. Do not use a diagnostic library.

The parent's inspection argv after the executable is
`measure --plan MODEL IDS PREFIX REPEATS`. For an authorized run the
corresponding argv is
`measure --measure BDF MODEL IDS PREFIX REPEATS SCORES HIDDEN`.
Use K2RT_MEASURE_PLAN with the exact raw plan line minus the final LF.
All seven library identities, GRAPH73_MODEL_SHA256, GRAPH73_INPUT_SHA256,
the parent handshake and existing policy remain mandatory. Keep the
original ID file of P prefix plus six actual teacher tokens. The
single-wave protocol covers P from 1 to 64 and 1 to 32 measured repeats.
The first comparison should use P=17 under one agreed repeated policy.

One full unmeasured pass warms the same owner. Before each timed pass
truncate the committed KV to zero without clearing the physical slots.
Use three CLOCK_MONOTONIC_RAW timestamps enclosing the prefix and the six
consecutive M1 calls. Include lookup, transfers, normal synchronization,
delivery, the host head and local error checks. No per-call timer, stats
read, comparison, formatting or file I/O occurs inside those intervals.
The original per-call cursor and commit checks remain active. Cumulative
KV counters are sampled after each complete pass. A bad report, cursor,
delivery, head, rewind or comparison terminates the process. No retries.

The only output files are the last matching seven contiguous rows each
of full FP32 scores and normalized FP32 hidden states. Every later pass
must match all seven warm-up rows in both streams exactly. Check both
files independently against the first seven rows of the corresponding
already verified graph LAST archive. Raw timings in pp_decode6_ns exclude
warm-up and rewinds. For R measured passes, expect R cuts, 7(R+1) heads
and batches, (P+6)(R+1) KV rows, 7L uploads, 49L(R+1) Dense submissions
and 7L(R+1) Flash calls. The output row count is smaller than the head
count because earlier passes are compared in memory. Read queue deltas
only from the parent's physical records, never from the submission total.

Compare distinct freshly started processes in both ABBA and BAAB order.
Align the same input, model, owner policy, room, runtime identity except
the one controlled change, CPU libraries, temperatures and measurement
mode. Count independent processes as replicates, not repeated passes
within one process. Report prefix time and six-row time separately.
These intervals do not measure natural generation or service throughput.
An ordinary client versus a tail-queue build is a provider comparison.
A full upstream GGML graph is a different comparison.

## Guarded upstream GGML comparison

Keep the normal client intact. Under a **separate** accepted build use
the same `NEW_ACCEPT` convention above and the existing f68 headers and
library directory. Build and recheck the original client without this
macro independently. Do not reuse its approval for the timing program.

```sh
bash frameworks/ggml/model/build-standard.sh guarded "$FRONT" "$GGML_LIB" \
  "$NEW_OUTPUT" "$NEW_ACCEPT"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -fno-fast-math \
  -ffp-contract=off -isystem "$NEW_OUTPUT/h" \
  frameworks/ggml/model/tests/test_standard_measure.cpp -o "$NEW_TEST"
"$NEW_TEST"
```

The test uses f68 declarations with synthetic calls and a deterministic
clock. It needs no device, model or provider libraries. For actual runs
the controller must bind the executable, provider, resolved dependencies,
environment, approved kernel inventory, device and exact argv as in the
[standard client](STANDARD.md#guarded-ggml-and-the-projection-bridge).
Only a currently approved repaired inventory can be used. The original
community kernel directory and the intermediate MAIN54 set with only
the three combine fixes both contain excluded programs.

Use `job.command(scores, repeats=R)` for a `plain` request. It appends
the canonical decimal R (1..32) as the final argv element and preserves
`K2RT_GGML_REQUEST` byte for byte. The controller must bind the independently
approved R to the actual process arguments since the base request does
not include it. The hot executable rejects all other routes. It
requires `last`, P in {17, 128, 512}, P+6 little-endian i32 tokens,
context 256 or 1024 with enough room, and a single prefill wave with
P ≤ width ≤ batch ≤ min(context, 512). Batch is at least 64. The model
must fit the ordinary client and vocabulary size must be 2..131072.
For the initial Stack control use P=17, width=17, batch=context=256.
A new P128/P512 control with batch=512 needs context 1024. Neither has
a matching hot Stack measurement in the P≤64 executable above.

Warm the complete seven-call sequence once on an empty context.
Before every subsequent pass synchronize, call `llama_memory_clear(mem,
true)`, synchronize again, and require both sequence positions to be
−1. This clears the KV buffers in place and resets metadata and write
positions. A stale cursor, a failed call or any changed score bit
aborts the request. Keep all diagnostic and profiling switches absent.
The owner must qualify the provider separately for uninstrumented runs.

CLOCK_MONOTONIC_RAW also measures each reset from before the first
synchronization through the empty-sequence check. Report this interval
separately in `reset_ns`, with one positive duration per measured pass.
The warm-up uses the newly allocated context and has no reset interval.

CLOCK_MONOTONIC_RAW measures from the first batch fill (including its
position check) to retention of the last prefix row, then through all
six single-row results. Each batch uses the normal synchronization,
position checks, original batch index, finite checks and full vocabulary.
GGML owns a borrowed score view. The measured copy protects it before
the next call. Exclude batch allocation, KV reset, warm-up comparison,
serialization and file I/O. The final file contains seven FP32 rows
in observation order, exactly `28 * vocab` bytes. It contains neither
the warm-up nor a separate hidden-state stream.

Use the original strict JSON decoder and validate the application record
with the same job and independently approved R.
The previous controller rejects this record because it does not
recognize `kv_reset` and `reset_ns`. Review and approve the new record
and executable before using either for a controlled run.

```python
from frameworks.ggml.model.frontend import standard_completion

result = standard_completion(job, record, repeats=R)
```

The seven call tuples describe one pass, validated in the original
evaluator on every pass. Require the complete score file to match the
same ordinary provider and controls. Compare cross-provider quality
independently. Include the embedding, logits, required transfers and
synchronization of each implementation. GGML can schedule its own head.
Do not attribute the elapsed difference to a single projection or to
a cache hit. The fixed six teacher inputs do not measure free generation.

### Rejected replay

Cold checks passed for Mini and Tiny at P17, P128 and P512. Mini's
three adaptive runs each matched the corresponding ordinary run across
all seven FP32 score rows. The first ordinary Mini P17 timed repeat
failed the byte comparison against its warm-up. This invalidates the
timing. The original failure record cannot identify the first differing
row. A separate CPU control matched all three repeats and a fresh run.
The cause on the device path remains open.

The hot build now reports the one-based trial, zero-based first differing
row and position, total differing FP32 words and rows, and maximum
absolute difference on a replay failure. The scan runs after timing.
A signed zero difference still fails even when the maximum is zero.
The process emits no token IDs, score values or accepted timing record
on this error. The diagnostic change requires fresh device validation.
