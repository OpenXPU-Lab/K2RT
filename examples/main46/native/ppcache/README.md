# Consecutive GDN batch state caching

Apply overlay.py to the owner produced by the existing token-cache
overlay. Set K2RT46_GDN_CACHE_UPLOAD=1 as before. With the additional
K2RT46_GDN_CACHE_BATCH=1, matching state can skip the initial R and S
uploads for a multirow call. Omit the new variable for the original
token-only behavior. Build both modes into the same provider.

The cache is owner-local and keyed by layer and provider generation.
A hit compares complete incoming history and state against the last
successfully downloaded bytes. No caller pointer is retained. The
existing Sequence, cookie, next_step and parity are carried through
unchanged. Only a successful call publishes. A pre-state report or
transaction failure invalidates all owner entries before retirement.
Neither ABI nor kernel commands, fixed images, reduction order,
status readbacks, output publication or host GGML cache layout change.

A layer on another domain or a later layer with its own state cannot
replace the first layer's private epoch. A saved prefix, fork, or
different sequence will miss if any state byte differs. Identical
states are safe for deterministic recurrence under identical weights,
math and owner generation. Open a new owner after changing projection
plan, device binding, model epoch or process. Transfer only normal
GGML R/S through the API, never an old Sequence or snapshot.

Run test.sh against the staged Native17 header tree, the active
token-cache owner include, and its corresponding GDN source directory.
The synthetic mock exercises both cache modes, odd and even retained
parity, new host addresses with equal bytes, changed state under the
same pointer, reviving an older prefix, foreign PD and layer, a new
owner generation, injected status and pre-state report failures. It
runs GCC O0 and O3 with UBSan. Native17 command issue and output checks
in this test are mocks. Device precision and the achieved H2D savings
require the matched on-card workload and successful receipts.
