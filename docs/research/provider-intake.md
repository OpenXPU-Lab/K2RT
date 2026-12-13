# Integrating a measured provider

This is the main-branch process for a new compute implementation. The isolated performance branch owns kernel design and component measurements. The platform integrates reviewed source, lowers operations, manages resources and runs application comparisons. A branch handoff confers no execution rights.

1. Supply a commit, license and third-party inventory, target revision and toolchain IDs, independent build hashes and a review of the actual external, embedded or generated images. List shape, stride, pitch, alignment, scratch, code and scale layout, overflow limits, synchronization and error behavior. Keep restricted binaries, inputs and machine logs outside Git.
2. Exercise each implementation against an independent reference, including tails, invalid inputs and stale buffers. Preserve failed runs. Keep measured launches, transfers, waits, per-domain peaks and output digests with the timing window. Use different samples for calibration and holdout.
3. Declare trusted lowering callbacks and span checks as [RegionProvider](../../compiler/admission.py) records. Bind each image to its reviewed hash. Decode calibration keys into immutable operations and views. The catalog checks the full calibration digest against a source pin, matches its images, verifies complete repetitions and enforces one arithmetic contract. It does not load code from observations. The executable loader separately verifies the actual image catalog.
4. Register admissible regions with the [portfolio](../../compiler/portfolio.py). Charge setup, live state and movement once. Represent a format change or transfer with a measured edge tied to the boundary value. Compare whole-plan cost under each requested contract. Failed numerical validation prevents promotion even when the route wins on time.
5. Verify command hashes and capacity plans, then compare the complete graph with the incumbent under a guarded exclusive device window. Check source and destination identities, exact task deltas, reference outputs, lease retirement, post-run health and failure cases. Repeat under an independent workload. Confirm the public commit's remote CI before announcing it.

## First integration

[W8 row planning](../../compiler/v04/row_policy17.py) searches partitions of an operator using the existing region registry. The two-digit profile has single, pair and quad implementations. Only the pair is calibrated under the three-digit contract. An unmeasured domain or shape is rejected. Per-tile prices divide four-row windows into equal complete repetitions including launches and one final wait. These prices estimate relative costs within a region. They cannot predict an entire request or be compared across precision modes as equivalent arithmetic.

The [shared arena pass](../../compiler/v04/shared17.py) removes duplicate immutable weights and relocates surviving views. The row catalog charges zero **additional** allocation against this preplanned representation. The arena, scratch, live-through tensors and copy endpoints remain subject to full-graph checks. The [measured request](shared17.md) combines prefill, terminal projection and decode providers under an explicit composite contract. Dynamic work assignment is currently at ready-request boundaries. Cross-engine overlap and graph-wide work stealing cannot be inferred from these measurements.

[Framework evidence](../../compiler/platform/README.md) separates resident from cold request costs. A disjoint input set exposed an FP32 rejection shared by both measured placements. The resulting crossover has diagnostic status only. The earlier [scheduling study](dispatch16.md) gives the background on StarPU locality and measured algorithm selection.

## Host verification

```sh
python3 -B -m unittest compiler.test_admission compiler.v04.test_row_policy17 compiler.v04.shared17_test
python3 -B -m examples.reuse13.multi17_replay --profile docs/research/rows17-paired.json --profile docs/research/rows17-three.json
python3 -IB tools/replay_shared17.py
python3 -B compiler/platform/replay_fw17_rejection.py --self-test
```

These commands verify records and rejection controls. Fresh hardware acceptance also requires the independently retained inputs and reviewed SDK environment.

The published catalog adds host checks after the hardware windows. Offline reconstruction matched the command digests, placements and decisions for the four-row diagnostic and both three-digit graphs. In particular the row profile covers contiguous output panels only. Before opening a hardware session, the public runner also checks the measured native library, XRE mapping, PCI device IDs, driver revision and grant mapping. The component and full-graph native libraries were separate builds. A different build requires a reviewed calibration and a fresh hardware comparison. The stronger host admission, inherited-lock and teardown paths have host tests. A fresh run of those final host changes on hardware is pending.
