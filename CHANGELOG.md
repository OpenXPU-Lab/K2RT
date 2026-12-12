# K2RT v0.4.0-rc.2

This candidate corrects the local 256 KiB copy scope in rc.1. Both input seeds ran on **PD0 only**. The timing values and inter-domain results are unchanged. Offline replay now validates the copy domain, shape and forward/reverse SDNN path sweep. New negative controls reject misattributed domains and unequal matrix work.

## Included since v0.4.0-rc.1

- Rust ownership and versioned C ABI, logical-card planning and per-domain execution.
- Typed lowering, native KL1 and selected IREE HAL integrations, tensor operations and framework adapters.
- Experimental native SDNN and CL kernels, software-managed L3 placement, communication planning and measured dual-domain paths.
- CPU verification, independent C callers, guarded vendor SDK reduction and public measurement replay.

[Hardware support and exclusions](docs/research/hardware.md) · [Measurements](docs/research/performance.md) · [Installation](docs/install.md)

## Known limits

Some integrations cover selected operators only. The measured route and workspace policies require explicit calibration. Cross-domain CL pointer access is disabled. The public distribution excludes vendor SDKs, device imagery, external model checkpoints and private laboratory recordings.

## Provenance

The development workspace began with a reservation for architecture review. The implementation accumulated in the working tree across internal milestones. This release imports the reviewed source in a new public history. Private setup instructions and site-specific evidence remain in the development archive. No retrospective commits were generated for the internal milestones.
