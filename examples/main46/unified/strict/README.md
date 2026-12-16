# MAIN46 strict retrieval review

This source-only review keeps the historical measure41 assessment intact.
Its exactness means the case-folded ASCII word sequence must equal the
reference, in order. Markdown punctuation by itself is allowed. Extra labels
or explanatory words fail. The verdict also checks resource evidence, rendered
length and cache metadata in the same historical order. Separate diagnostics
show ordered retrieval, non-target entry mentions and the independent cache
contract. Those diagnostics never promote a failed strict result.

## Short records and future four arms

The published history.json is reduced from the original m43retroff and
m43retron evidence. The reducer rechecks each request digest, archived goal,
full raw SSE text and usage, sample IDs, the original strict rule and both
short windows' physical retirement and 16 queue deltas. Corresponding short
streams match at every sampled ID. Prefix reuse restored 96 and 480 tokens on
the 128 B and 512 B questions respectively. Both codes appeared in order in
all four answers, and all four failed strict formatting.

For future runs, strict_suite.py makes two independent lexical document sets,
each with A and B at exact 128 and 512 model tokens. The control and explicit
styles retain the same archive text, target words and A/B branching positions.
real-tokenizer02.json pins 16 planned requests, with branches at tokens 84
and 468 for the two sizes. Text instructions change between styles. The
sampler, stop behavior, request limits and observed output are preserved.

wrap_measure.py only stages an isolated measurement source. It changes the
custom prompt producer and slots, checks that the strict function and
original producer remain intact, and writes a digest manifest. It does not
launch a service, make an API request or interact with the controller.

    python -B wrap_measure.py PUBLIC_MEASURE41.py explicit NEW_STAGE
    python -B audit.py --measure PUBLIC_MEASURE41.py --output NEW_HISTORY.json history --off OFF_EVIDENCE --on ON_EVIDENCE --long SUMMARY_2048 SUMMARY_4032 --long-raw SSE_2048 SSE_4032
    python -B audit.py --measure PUBLIC_MEASURE41.py --output NEW_RESULT.json intervention --control-off COLD_CONTROL --control-on REUSE_CONTROL --explicit-off COLD_EXPLICIT --explicit-on REUSE_EXPLICIT
    python -IB -m unittest discover -s . -p test_gate.py

Offline dry_tokenizer.py uses an already available matching tokenizer export
and the pinned Strata frontend. The four-arm reducer requires the same role's
payload across cache modes and the same record, reference pair, prompt length
and branch position across styles. It retains a missing-sample failure and
rejects raw SSE tampering.

## 2048 request contract and run bounds

long_contract.py independently checked the frozen 2048 A and B fixture
requests with the real model tokenizer. The same role has identical payload,
rendered IDs and generation limits in both cache settings. Keep A immediately
before B in each separate engine session. The A/B shared prefix is 2033
tokens. At context 4096, a 2048-token prompt plus a 32-token response cap
and an eight-token reserve needs 2088 tokens and leaves 2008 tokens. These
are admission bounds for prompt geometry only.

    python -B long_contract.py --measure PUBLIC_MEASURE41.py --tokens TOKENIZER_EXPORT --frontend STRATA_TERMINAL DEPS --fixtures ARCHIVED_2048_FIXTURES --output NEW_2048_CONTRACT.json
    python -B audit.py --measure PUBLIC_MEASURE41.py --output NEW_2048_RESULT.json long-pair --off OFF_EVIDENCE --on ON_EVIDENCE --contract NEW_2048_CONTRACT.json

The historical 2048 cached-off A ran 168.12 seconds, returned both codes in
order, hit its 32-token cap and failed strict formatting. The archived
2048 comparison lacks a cached-on B response and independent physical
retirement evidence for the long probe. The archived 4032 cached-off A
contains both codes with explanatory text and fails strict formatting too.
The 128/512 queue evidence cannot authorize or characterize the longer
request. To collect a 2048 pair, use the existing sole main controller with
fresh single-window ownership, an unchanged wide provider, its original
health, queue and retirement gates, and no competing requests. Set a deadline
that can contain both A and B, startup and normal retirement using actual
host margin. A 168-second single request does not substantiate a full-arm
bound or a reuse speed estimate. A timeout is incomplete evidence and leaves
the controller responsible for verifying retirement. This package contains no
device or service action.
