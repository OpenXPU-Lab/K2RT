# GROUP56 with Dense 1.1 and 1.2

Source-only addition to group56-source.tar.gz (355a3e727b7f27d22a3cf6e59648688b608360152c1b8a70aa49d78d8f3fe4d0). Unpack next to graph/public, preserving group56/roots56/public. Keep the upstream front and Common notices (graph/public/LICENSE.llama and public/LICENSE.kunlun). Same 374 corrected kernels and Common as GROUP56. No new device program, host staging, stream or wait.

## Integration

Apply queue and bridge, then optional scratch, then optional model with the corresponding include files and Dense sources. In a disposable source tree run the following **instead of** graph/public/overlay.py.

    python3 -IB roots56/public/overlay.py "$gg" "$dense_src" "$duo_include" "$graph_public"

The first two directories are writable copies. The other two are read-only. The fourth argument can be omitted with this directory layout. The script checks specific anchors and ABI features. Freeze and verify parent inputs in the build controller. Use matching headers, native library, ggml-kunlun and Common from one build. No mixing group.so with the original Dense owner. K2RT remains the single device owner.

    bash roots56/public/build.sh "$k2rt" "$kl" "$layer56" "$project" "$queue" "$duo_include" "$front_tar" "$empty_out" d "$layer56b" "$layer56c" "$layer56d"
    bash roots56/public/mock-api.sh "$k2rt" "$kl" "$layer56d/native" "$empty_out/dense" "$layer56/out"
    bash roots56/public/sim.sh "$gg" "$empty_out/dense" "$k2rt"

Use absolute paths in build.sh and a clean output directory. The simulation uses the rendered d frontend and needs q4-activation-share.inc from that same frontend. Builds select a (original 1.1), b (1.2 native with original frontend), c (1.2 plus scratch), d (1.2 plus scratch plus model). Use the corresponding native mock source directory as argument 3 of mock-api.sh. The build checks the backend, not llama-server or a full model. Parent scripts own deployment, security checks, full llama build and per-arm qualification.

## Contracts

* Existing switches and arithmetic. K2RT_KL1_GRAPH=1 with the verified PCI, common Q4 and activation sharing enabled, K2RT_KL1_GROUP unset or 0 by default. Modes capture and duo are opt-in. PD0, F32 input and output, Q4_0 V7 K2048, M1…512. K4096 declines before attempting a group. Preserve original PP, F32 SwiGLU and Down arithmetic. No KV cache operations are moved.
* Dense 1.1 and group 1.0 keep the original 24-byte table and 256-byte view. An arena requires Dense 1.2 with group 1.1 (32-byte table). The same getter negotiates by minor range and capacity. The legacy run entry still rejects arenas. A non-scratch frontend calls only group 1.0. No extra workspace is allocated for any combination.
* GGML X and Y carry base, entire logical size and relative offset. Base already excludes the 256-byte front guard. The owner checks the selected shape bytes, alignment, overflow and pairwise overlap. run_roots additionally checks owner/id and the exact live root extent inside the original mutex, independently for X and each Y. All-zero tokens denote caller-owned external views and are rejected on any overlap with a live root. External storage is a trusted borrow. A caller must never strip tokens to pass retired ranges, and must retain external buffers. No identification of arbitrary dangling pointers is promised.
* Adopted weights keep the same Common object. Verify the model token and cached alias before dereference, then recheck generation, uploads, layout and physical packed span at submission. Weight data and W8 side scales stay outside live scratch. No borrowing past the graph callback. Owner failure after acceptance is sticky and never replays a partial pair. Root drain and guard handling remain with the parent.
* With held Common mutex the native entry requires an actual first handoff or DUO increment and exactly one or two workspace calls. The proof log counts accepted groups, model-backed projections, root-backed input groups and root-backed output projections. An unsuccessful lookahead can still capture the first projection. It may add a decline but never a false pair. A real prepare fallback or an unsupported graph is not a GROUP56 speed result.

## Review

Retain the original owner, generation, health, kernel, input and output checks. Load roots56.py in the same controller as group56 (graph/public/replay.py), scratch56 and model56. After closing each arm, with the raw stderr lines, call

    proof = roots56.review(record, lines, mode, group56, scratch56, model56,
                           mib=budget, model=True, fallback=(tag=='l'))

Use the requested integer mode 0/1/2. Record 0 MiB and model=False if the corresponding features are off. Check group56.verify([off,capture,duo],fallback=(tag=='l')) for each unchanged configuration. Compare complete logits, IDs and environment against the independently closed baseline. Review requires actual PP and M1 capture, plus GU and KV for duo, on supported mixed workloads. Report insufficient coverage separately if graph order precludes a pair. Never force adjacency. Missing proof logs cannot qualify new enabled runs. Use the original review for older receipts.

    python3 -IB roots56/public/test_receipt.py full56p2.json full56t2.json full56l2.json

This reads original baseline receipts. Its positive mixed examples and 132 mutations are synthetic tests in memory only. No device performance or numerical parity is claimed from these tests.
