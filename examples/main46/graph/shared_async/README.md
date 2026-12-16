# Overlap CPU routed MoE with the device shared expert

This optional graph overlay follows the public MAIN46 GDN/wide graph and unified
HC40/QSA graph. It changes the engine only. Keep the existing Native17 runtime,
unified provider, image pins, weights and device budget. The existing provider
must export the synchronous `k2rt46_hc_shared_host_v1` API. That API must continue
to pass every device operation to its owning worker and return after the full
F32 result has been read back. The overlay never invokes Native17 directly.

The default is synchronous. Set `K2RT46_HC_SHARED=1` and
`K2RT46_SHARED_ASYNC=1` on the engine process to enable the experimental path.
The supported configuration has a single active CPU-backed GGML graph. Only
non-replay, non-training, unadapted M1 graphs with standard routing and eligible
CPU-routed layers use the new nodes. K2RT routed experts and cropped prefill use
the original HC/shared path. Keep all other flags equal in a paired comparison.
The public Strata launcher removes inherited K2RT variables. For a disposable
copy of that launcher, apply `python3 -IB apply_launcher.py PATH/TO/local41.py`
and retain its neighboring modules. The overlay fixes HC40, GDN cache and both
QSA flags for the hybrid arm while allowing only the overlap flag to vary.
Use it with the unified provider described above. The launcher for the base
MAIN46 provider alone does not provision those capabilities.

## Build and check

Build the public unified graph as described in its handoff. Keep the staged
llama.cpp source and its CMake directory. Apply this overlay to a disposable
copy of that source and configure the build directory for that same copy.

```sh
bash examples/main46/graph/shared_async/build.sh \
  "$STAGED_UNIFIED_LLAMA_SOURCE" "$CONFIGURED_BUILD" "$FORMAL_HC_POST_SO" "$NEW_OUTPUT"
```

The build validates the staged ABI markers, preserves the pinned formal CPU
library, checks dynamic dependencies, and runs an actual four-thread GGML
graph against a synthetic ABI. The test makes CPU and helper work wait for
one another, evaluates two dependent operators with one helper, reuses the
graph for fresh inputs, and checks the one-time synchronous fallback. It needs
no model, SDK, provider binary, or device.

## Thread and failure contract

The launch node snapshots 8 KiB of F32 input into graph-owned storage and puts
a ticket beside the copied activation. CPU MoE only sees the activation view.
The join node depends on the full launch result and the CPU MoE result and
checks the ticket, layer and output finiteness before the original ggml_add.
A graph-local helper thread is created on the first admitted launch and reused
until graph completion. Only one helper job can be outstanding. A process-wide
lease excludes concurrent graph scopes when overlap is enabled.

The helper can borrow the original Runtime only if its mutex and an open
session are available. An unsubmitted job may fall back to one synchronous
call. A provider error after submission does not retry. A queued job's
deadline is checked at the join; an expired call has unknown owner state and
forces process failure so the controller must verify retirement from fresh
evidence. The graph scope drains a missing join before failing. Owner calls
never run on the GGML worker or helper itself.

`account_shared_async.py --graphs N SERVER_LOG` checks the exact 23-layer
sequence per complete M1 graph against the supplied physical HC40 count.
It rejects unsubmitted fallback and abandoned jobs for measurement. The
recorded CPU interval runs from graph launch to entry at the join. The ABI
interval includes the host call, even when its device owner queues work.
Their intersection is a host observation. Model equivalence, device counters,
timing and live recovery require separate acceptance.
