# Ordered joint graph request overlay

Call `render_requests(files)` from `transform.py` after the existing ordered
renderer and before staging or freezing task hashes. It returns a fresh staged
file map. The local command uses batch and microbatch 64, and it retains the
original owned engine and Strata API readiness checks, service retirement and
outer fault gates. The overlay is for a request window rather than the serve
suite. The request HTTP calls go to the owned engine completion endpoint.

The repeated fixture is the exact 60-token MOE53 repeat. The ordinary English
fixture is tokenized once by the same resident engine before the first timed
request and must match all 46 IDs verified with the original vocabulary. Both completions use raw token IDs,
one active request slot, no prefix cache, temperature 0, and two sampled
tokens. The second sampled token requires one real decode. Server timings
must account for every prompt token, report zero cached tokens, and return two
tokens before the metrics file is produced.

Read `run/tokenizer` for the natural prompt and tokenization receipt.
For `repeat-1` and `natural-1`, read the request, raw response, and
`boundary.json` under `run/cases/<case>`. The latter specifies half-open
ranges `[log_start, log_end)` in `run/service/llama-server.log`.
Each SHA-256 field hashes the byte prefix ending at the stated offset.
The consumer checks hashes and line boundaries against the retired log and
excludes startup, inter-request and retirement activity from request counters.
The recorded monotonic interval spans the entire local completion HTTP
exchange. Prefill time comes from the engine response.

Run `python3 -B test_prompts.py` for the disconnected request/negative tests.
Pass the path to an existing m43ord01 stage archive as the only argument to
also verify the transform on that real input without starting the stage.
