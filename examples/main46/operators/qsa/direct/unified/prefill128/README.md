# Wide QSA prefill

This source increment enables the 8-row, 32-key QSA tile to serve up to 32 live query rows and 128 sequence cells. It uses successive row and key tiles and the existing FP64 normalization-mass merge. The physical KV aperture can be larger. Upstream CPU attention handles sequences above the bound and unsupported contracts. The two device images, owner ABI, HC and GDN paths remain unchanged.

On a disposable HC40 Joint source stage, run graph.py with the graph source root. The base source is the public QSA direct overlay. Enable K2RT46_QSA_DIRECT=1, K2RT46_QSA_DIRECT_CHUNKS=1 and K2RT46_QSA_DIRECT_WIDE=1 only for the separately qualified wide graph. Preserve the eight-row baseline executable.

The 128-token cold run with batch and microbatch set to 32 produced five graph calls per layer. The scheduler selected 32, 32, 32, 28 and 4 rows, with peak visibility of 32, 64, 96, 124 and 128 cells. Each layer required 4, 8, 12, 16 and 4 panels respectively. The ten layers executed 440 prompt panels and ten warmup panels. Decode beyond 128 cells stayed on the CPU. The strict retrieval test failed. See the m43qpf02 ledger in the unified example.
