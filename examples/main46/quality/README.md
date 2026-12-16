# MAIN46 retrieval and prefix regression

Two separate prefix-enabled runs used the same ladder on MAIN43 and MAIN45. Every corresponding sampled ID matched. The strict rule compares the sequence of alphabetic words. Markdown punctuation alone passes, while an extra label such as A fails. In both builds the two 128-token answers and the 512-token A answer contain both codes in order. The 512 B response stops at its 32-token cap before producing the second code.

| Original case | Rendered tokens | Candidate prefix threshold | Restored tokens | Codes in order | Exact |
| --- | ---: | ---: | ---: | --- | --- |
| 128 A | 128 | 16 | 7 | yes | no |
| 128 B | 128 | 115 | 96 | yes | no |
| 512 A | 512 | 16 | 7 | yes | no |
| 512 B | 512 | 498 | 480 | no | no |

The cold label identifies the first document in a rung. The owners were already warm. For the first rung, the ladder planner starts from an empty predecessor list, while the combined suite had run multi on the same service. Treating that planner zero as complete session history produces a false mismatch. The bridge binds cache_prompt to the process flag --reuse-prefix and reports cache_n. The pinned llama.cpp revision is 0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4. Its tools/server/server-context.cpp computes the shared prompt, invokes server_prompt::get_reuse in tools/server/server-slot-sched.cpp, restores partial sequence state, invalidates unsuitable checkpoints and removes the suffix. At 128 B the latest checkpoint at position 123 was beyond the threshold, so position 95 supplied 96 cached tokens. At 512 B the corresponding positions were 507 and 479, supplying 480 cached tokens. The B cases each processed 32 prompt tokens after restoring the checkpoint.

On the cache-off service the two 512 B replays at caps 32 and 128 matched all 32 sampled IDs including EOS. They both contained birch and garnet with explanatory text. The first ID was 27775, compared with 9764 in the prefix-reuse tests. The cap difference is ruled out under the tested off condition. Prior history and prompt chunk boundaries also changed across conditions. These tests do not isolate checkpoint state, recurrence, attention or any specific kernel. The historical evidence has no cache-off 128 counterpart.

## Run the existing loopback API

Run from this directory on the API host, using a new output directory and no competing requests.

    python3 -IB client.py --output NEW_RUN --cache off --total-seconds 125 --cases ctx128-cold ctx128-reuse ctx512-reuse

Omit --cases and allow about 165 seconds to cover all four. The latter two fixture names describe prompt order, not the active cache mode. The client preserves the original sampling fields, checks rendered length against the fixture, and writes raw SSE plus separate strict-format, ordered-recovery and cache results. Use --model only to select the matching model under a different advertised ID. For a separately authorized service already launched with prefix reuse, use --cache previous and place each A directly before its B. Request fields do not toggle the bridge mode. An HTTP timeout cannot prove outstanding server work has ended.

## Longer rungs

    python3 -IB client.py --fixtures long --output RUN_2048 --cache off --total-seconds 240 --cases ctx2048-cold
    python3 -IB client.py --fixtures long --output RUN_4032 --cache off --total-seconds 450 --cases ctx4032-cold

Start with a single 2048 A after the short run. Use the 4032 case in a separate later run. With 32 output tokens and eight slack tokens, its admission total is 4072 and the context remains 4096. The long fixtures were generated with the existing Strata renderer/tokenizer after matching all four frozen short request bodies. Rendered token lengths and prompt ID digests are saved with the long fixtures. The optional B arms and local regeneration CLI are included.

## Reproduce the audit offline

    python3 -IB audit.py
    python3 -IB test.py

To reduce the original files independently, run audit.py --capture MAIN43 MAIN45 SERVICE --ledger NEW_LEDGER.json with the two combined run directories and the service evidence directory. The reducer reads the frozen ladder plans, SSE, sampled IDs, checkpoint log rows and the two cache-off bridge records. The reduced historical ledger keeps original SHA-256 digests and omits paths, host identity, and credentials.


## MAIN46 live service probes

[Long request](long46.json) used the frozen ctx4032-cold fixture in a 4096
context on the resident hybrid service. No prefix was restored. The 4032
prompt tokens took 314.9081 s. The reported generation interval covered 32
tokens in 7.9641 s. End-to-end wall time was 322.900 s. Both codes occurred
in order, with unwanted Markdown and explanation. The response reached
its length cap. Group counts cover multirow callbacks on 16 layers. Layer
39 processes only the output row. The grouped path covered 85,476 out of
516,096 expert slots (16.56%). The 108.444 s sum of callback intervals
includes transfers and waits. These counters come from service logs and
do not claim physical queue retirement of a still-running service.

[Instruction and record order](format46.json) used two fixed targets and
both presentations of the closing entries, with zero cached tokens and
the same greedy settings and cap. The original 128-token instruction
returned both codes in order in 4/4 cases and matched the exact two-word
string in 0/4. The explicit instruction used 144 tokens and matched
exactly in 2/4. Both failures were on entry A. With the standard order the
model returned cedar pearl instead of cedar coral. With reversed closing
entries it reached the cap before returning the second word. The suffix
changes both text and length. This small ablation cannot isolate a model,
quantization or backend cause. Prefix reuse is unnecessary to reproduce
the failure. No answer rewriting or trimming is applied.

On an authorized, idle example service run the following separately.
The prompt ladder checks text with the original normalized-word metric.
The format probe additionally checks literal string equality.

    python3 -IB client.py --cache off --total-seconds 750 --cases ctx4032-cold --output long
    python3 -IB format_probe.py --output standard
    python3 -IB format_probe.py --reverse --output reversed
    python3 -IB verify_live.py
