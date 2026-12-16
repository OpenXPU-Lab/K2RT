# Transactional GDN replay

This module borrows an already-open Native17 session on its opening thread. The owner supplies a GDN Plan and registered weight/state/scratch arena views per layer, actual capacities, a positive generation ID, a callback that reads the current generation, and a retirement callback. Build each Plan from the trusted 30-layer inventory with operators/w5/plan.py. The executor imports only Native17 and the existing compiler command types. It uses the Plan interface as supplied by the owner.

    layers = [LayerBinding(layer_id, layer_plan, pd, arenas, resident_io)
              for layer_id, layer_plan, pd, arenas, resident_io in bindings]
    executor = GDNExecutor(native, layers, caps, generation=generation,
                           current_generation=read_generation, retire=retire_generation,
                           first_step=0, parity=0)
    with executor.begin(generation, token_index) as token:
        x, callback_results = initial_x, []
        for bound in layers:
            if bound.resident is None:
                y = token.run(bound.layer, host_x=x)
            else:
                y = token.run(bound.layer)
            callback_results.append(y)
            # The owner supplies any intervening model operations and
            # preserves provisional Y before its scratch slot is reused.
        token.commit()

The bindings must be ordered by layer ID. Register all allocations, upload immutable weights and initialize current history and recurrent state before construction. Establish physical apertures, attested binding identities, value domains and external isolation in the owner. prepare uses each layer's two fixed parity tuples with graph_prepare. The executor verifies that preparation leaves device execution counters unchanged. Replay uses the original tuple objects through Native17.execute and the existing graph_execute ABI, with one terminal wait per layer and no cross-PD command. Layers can be assigned to either PD when their own views and kernels are on one domain. A resident input is already in the supplied X view and no Host upload is issued. The explicit Host boundary requires finite FP32 bytes and returns Y bytes. Resident mode returns the registered Y view.

Token results are provisional until commit, and a resident result view remains valid only until its arena is reused. No partial token is published. A successful commit exchanges the global history/state parity only after every layer successfully executed in order. state_views(layer) reports the committed views. Failure leaves old state current and withdraws the staged token. The supplied retire_generation(generation, exception) callback must quarantine or retire the original session generation before it can be reused. The executor never opens, closes or allocates a session. It rejects duplicate executions, wrong step/generation, stale graph bindings, foreign-thread calls and reentry. A transaction left without commit raises and retires the generation.

## Validation and traffic

Before each layer, the executor clears every registered status view to zero. After replay, every 64-byte record must contain the little-endian U32 value 1 followed by fifteen zero U32 words. Hosts also verify Native17 launch, wait, transfer and owner state counters. Strict mode downloads and verifies finite FP32 words across next history, next recurrent state and Y. This is the default for both boundary styles. With the public 30-layer plan it adds 66,109,440 B per token beyond the 132,096 B status readback, for 66,241,536 B total D2H. Status clearing writes 132,096 B H2D. Using explicit Host X for all layers adds 245,760 B H2D.

The owner may provide ResidentIO(x, y, verify=validate_attested_status) only when a device-side check for finite next history, next state and Y is already available for the exact generation, token, parity, layer, PD and views. The callback receives NumericCheck with these fields. It must read and authenticate the device's 64-byte records, raise on incomplete or invalid coverage, and return the actual positive multiple of 64 transferred D2H through Native17. The executor checks that byte count and rejects any callback submission, wait, upload, allocation or binding. There is no unchecked resident mode. The existing graph does not itself supply a combined finite-state and finite-Y attestation, so use strict mode unless the owner has separately established such a device contract.

## Host test

    bash test.sh K2RT_ROOT [MAIN46_OVERLAY_ROOT]

The tests run against the real Native17 Python graph serialization and replay functions with host-only functions at the C boundary. They prepare and replay both states across all 30 inventory layers, exercise Host/resident boundaries, cross-layer PD assignments, and inject status, NaN, stale allocation, generation, counter and graph errors. No device admission, SDK, remote operation or device file access is part of the test.

## Serial arena placement

[placement.py](placement.py) adapts a sequence of plans to the reusable
[serial layout compiler](../../../../compiler/v04/residency.py). Use the
owner's usable per-PD budgets after reserving code and guards. The example
assumes Host boundaries and a completed layer before reusing any scratch.
Weights and both state parities have distinct persistent spans. Resolve
logical allocation IDs through Native17 when binding actual device handles.

    entries = [(i, int(i >= 22), plans[i]) for i in sorted(plans)]
    layout = placement.placement(entries, budgets)
    # The owner reserves and probes layout.required[pd] bytes per active PD.
    layers = placement.bind(entries, pools, caps)

For the 30-entry inventory using W13/EW Out on L2/34/38, this needs
650,960,896 and 503,504,640 bytes including 4,566,272 and 4,569,088
reusable scratch bytes. These sizes exclude code, allocator rounding,
additional endpoints and guards. Two state transitions through all layers
were checked at the host Native17 boundary (656 launches, 60 waits).
The service does not allocate these pools. Physical aperture validation,
kernel and graph handle capacity, placement against other resident operators
and issuing the whole plan on hardware remain the owner's responsibility.
