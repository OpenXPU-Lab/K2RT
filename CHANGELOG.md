# K2RT v0.6.0-rc.1

This source candidate adds owner-local dataflow across CL and SDNN. The Rust core, versioned C ABI and public single-engine calls remain available.

- Keep intermediate products and activations on the card. Restore dynamic scales on the SIMD path and share encoded tiles across compatible projections. [Run a graph](examples/dataflow/README.md) · [Measured scope](docs/research/flow11.md)
- Select exact compact reductions from the actual packed operands. [Limits and timings](docs/research/reduce11.md) · [Two-reader controls](docs/research/fanout11.md)
- Check aligned program size before native registration. An oversized experimental program triggered an SSE exception and was retired. The release provider passed post-recovery device regression. [Admission](docs/research/cl-limit.md)
- Keep small-message SSE and EDMA costs separate. [Transport](docs/research/transport.md)

Evidence covers one K200. The release excludes the vendor SDK, compiled device programs and restricted model assets. The general graph path and device execution remain experimental. [Build](docs/install.md) · [Source and evidence](docs/research/performance.md)

# K2RT v0.5.0-rc.1

This source candidate integrates ordered K32 matrix products with native graph replay on one logical K200. The public host library still builds offline. Hardware execution requires a compatible SDK, admitted images and external device leases.

- Merge compatible products, reuse activations, place local allocations and choose domain count by execution objective. [Architecture](docs/architecture.md)
- Compact A4/A8 tiles, exact FP16 scale folding and a separately admitted FP32 scale plane. The provider adds a synchronous graph cycle in its 1.2 symbol group.
- Measure changed-input requests, resident graph throughput, small transfers and real application outputs. [Matrix evidence](docs/research/packed.md) · [Applications](docs/research/application10.md) · [Transport](docs/research/transport.md)
- Reproduce the published measurements with the scripts in tools. [Installation](docs/install.md)

The results cover specific shapes and one K200. Integer application chains use explicit host postprocessing. The direct transport setting stayed disabled for the new latency sweep. The historical undefined-instruction incident remains open.

## Previous release v0.4.0-rc.2

Version 0.4.0-rc.2 corrected the local 256 KiB copy scope in rc.1. Both input seeds ran on **PD0 only**. The timing values and inter-domain results are unchanged. Offline replay now validates the copy domain, shape and forward/reverse SDNN path sweep. New negative controls reject misattributed domains and unequal matrix work.

### Included since v0.4.0-rc.1

- Rust ownership and versioned C ABI, logical-card planning and per-domain execution.
- Typed lowering, native KL1 and selected IREE HAL integrations, tensor operations and framework adapters.
- Experimental native SDNN and CL kernels, software-managed L3 placement, communication planning and measured dual-domain paths.
- CPU verification, independent C callers, guarded vendor SDK reduction and public measurement replay.

[Hardware support and exclusions](docs/research/hardware.md) · [Measurements](docs/research/performance.md) · [Installation](docs/install.md)

## Known limits

Some integrations cover selected operators only. The measured route and workspace policies require explicit calibration. Cross-domain CL pointer access is disabled. The public distribution excludes vendor SDKs, device imagery, external model checkpoints and private laboratory recordings.

## Provenance

The development workspace began with a reservation for architecture review. The implementation accumulated in the working tree across internal milestones. The initial release imported the reviewed source into the public history. Private setup instructions and site-specific evidence remain in the development archive. No retrospective commits were generated for the internal milestones.
