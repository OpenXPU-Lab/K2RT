# MOE53 repeated-text graph evidence

Run `python3 -B verify.py records.json` to reproduce `result.json` and
`python3 -B negative.py` to exercise six rejection cases. Python's standard
library is sufficient. `records.json` contains selected source fields and trace
lines, plus SHA-256 hashes of the source bytes referenced at extraction time.
The source paths in that table are relative to each local archive. Queue base
addresses, handles, process IDs, network ports and machine paths are omitted
or masked. The scripts do not use the device, model, or network.

With the private captures available locally, run `python3 -B extract.py WORK`
where WORK contains the original k2rt-main41 directory, then
`python3 -B compare_original.py WORK/k2rt-main41`. This checks the paired summary
and verified accounting against independent reconstruction. Both the original
SHA values and the sanitized data are preserved. The prompt digest hashes one
decimal token per line with CRLF and a trailing line ending, matching its
staged identity. The public source can store the same token sequence with LF.

## Single paired request

Both arms use the 60-token repeat of "The sky is blue.", context 4096,
batch and microbatch 64, one request slot, four threads and an empty prompt
cache. Both emit token 561 (" The"). Model receipts agree between the two
arms. These runs check receipt identity without rereading the complete weight
files for hashing. The raw server timings and their rounded log counterparts
agree.

| Phase | CPU | Hybrid |
|---|---:|---:|
| Process start to API ready | 5.414925 s | 50.087911 s |
| Request prefill | 6855.736 ms | 5600.440 ms |
| Client-recorded request wall | 6858.027383 ms | 5602.785982 ms |

Application startup is independently subtracted from the monotonic startup
and API-ready stamps. Wall time is preserved from the client measurement
because the archive supplies elapsed time without independent request endpoint
stamps. The seventeen provider layers account for 33 routed layer-rows and
1192 submissions before the listener, then 961 layer-rows and 24140
submissions after the listener. There are 70 and 262 explicit waits,
respectively. Traffic during the request is 7,950,400 B H2D and 59,360,576 B
D2H. The separate allocator/startup uploads, startup callbacks, and request
totals reconcile to the successful provider-close counters.

The original queue records yield 9448 and 15884 submissions on PD0 and PD1.
All 16 queues are NORMAL with zero pending and running at both boundaries.
Each endpoint has zero SSE error status. The release record binds the exit
receipt, both child processes exited normally, and the exit shows no compute
holders with both shared lock identities recorded.

## Grouping, resources and scope

The real request uses 428 M4, 179 M8, 43 M16, and 17 M32 groups. The 17
M32 groups occupy 16 tiles, with two shared experts in the layer-7 tile.
Recomputation uses the logged ordered Top8 IDs for each original row,
stable regrouping, and the inverse permutation. It checks all tile launch
counts against the trace and reconciles tile widths, waits, traffic and H
status. The widest real callback has 56 rows. The provider trace contains no
invalid H rows, dispatch failures, or retire failures. The route records
verify row identity and order. They do not serialize coefficient or full
logit arrays, so the archive gives no independent bitwise coefficient or
logit comparison.

HBM sampled peaks are 3,295,281,152 B and 5,591,662,592 B against 8,455,716,864 B
of reported capacity per domain. Allocator pool sums are 3,292,528,640 B and
5,588,910,080 B. The logged multirow workspace end is 106,704,384 B of
218,103,808 B per domain. A sample peak is bounded by sample cadence.
Process and request comparisons cover one paired repeat-body diagnostic
with one sampled token. This fixture makes same-expert grouping observable
and cannot establish a general workload speedup, exact whole-model
equivalence, or an isolated incremental M32 timing gain.
