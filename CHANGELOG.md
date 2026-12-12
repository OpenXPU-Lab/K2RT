# K2RT v0.7.0-rc.1

This candidate adds resident tensor graphs with explicit multi-stream ownership, numerical planning and whole-graph measurements on a K200.

- Compile residuals, compact Q4/Q8 projections, tiled online attention, reductions and compact host endpoints. Reuse storage after its last read. [Architecture](docs/architecture.md)
- Execute independent work on two streams per domain. Reject overlapping spans and incomplete fences. [Trained networks and overlap](docs/research/networks12.md)
- Cache exact-reduction proofs over immutable packed bytes and retain ordered execution where the proof fails. [Planning](docs/research/reduce11-planner.md) · [Residual graphs](docs/research/residual12.md)
- Compare SSE and staged EDMA using fixed payloads. Respect packet boundaries, leases and intermediate consumers. [Communication](docs/research/latency12.md)

The host library builds offline. Hardware execution needs external vendor components, explicit image admission and a device lease. The packaged evidence covers one card, short D32 attention and small trained classifiers. Long-context attention, arbitrary graph coverage and full framework integration remain open. [Build and reproduction](docs/install.md)
