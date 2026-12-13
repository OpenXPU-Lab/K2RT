# K2RT research guide

[Architecture](../architecture.md) · [Device reproduction](../reproduce-device.md) · [Version history](../../CHANGELOG.md)

Use the [v0.8.0-rc.1 tree](https://github.com/OpenXPU-Lab/K2RT/tree/v0.8.0-rc.1/docs/research) for the source candidate. The links below follow the checkout. Compare timings within a common input, precision contract, residency and synchronization interval.

按主题查阅本次检出的研究文档。复现发行版时使用对应标签，比较性能时核对输入、精度、驻留条件和计时区间。

## Applications and graphs

- [Compact multirow projections and split encoding on K200](graph21.md)
- [KL1 resident projections and placement](graph20.md)
- [Calibrated KL1 prefix attention](attention20.md)
- [Shared projection weights for KL1 prefill and decode](shared17.md)
- [SD1.5 full-graph qualification](sd15-full13.md)
- [Stable Diffusion 1.5 W53 provider comparison](sd14.md)
- [Whole-graph performance on one K200](networks12.md)
- [Packed matrix validation with application inputs](application10.md)
- [vLLM CPU W8A16 的显式退场与按需 scale 表](vllm15.md)
- [MiniCPM5-2B 在 vLLM 0.25.1 的在线对照](vllm14.md)

## Planning and providers

- [Integrating a measured provider](provider-intake.md)
- [KL1 resident request selection](portfolio-compare.md)
- [Single-domain XDNN W8A16 in the Portfolio](w8-portfolio22.md)
- [W22 W8A16 执行位置审计](w8-audit22.md)
- [Planning across providers and physical domains](dispatch16.md)
- [Measured precision and placement choices for the folded model](fast16.md)
- [Which providers took over the graph?](provider14.md)
- [Caching the exact Q4 reduction proof](reduce11-planner.md)
- [K200 full-graph results and implementation reuse](scale13.md)

## Native math and dataflow

- [Direct math reuse on KL1](math-reuse13.md)
- [Original community Q4_0 kernels on K2RT](q414.md)
- [Ordered matrix execution on a logical K200](packed.md)
- [KL1 dataflow references and research gaps](dataflow.md)
- [Resident dataflow on a K200](flow11.md)
- [Strict SSE completion at a KL1 graph boundary](flow16.md)
- [Reusing one encoded activation for two projections](fanout11.md)
- [Exact compact K32 reductions](reduce11.md)
- [Community FlashAttention on K200](flash14.md)
- [Community FlashAttention in a two-block Transformer](flash15.md)
- [Mixed-precision residual graph on K200](residual12.md)
- [Dual-domain Q8_0 and signed 4-bit full-model inference](block15.md)
- [Paired SDNN projection in the full Q8_0 graph](paired15.md)

## Memory and transport

- [K200 storage hierarchy and interconnect](hardware.md)
- [K200 measured performance](performance.md)
- [KL1 CL kernel code size](cl-limit.md)
- [Direct SSE in a full KL1 graph](direct15.md)
- [Bounded polling for synchronous KL1 Direct SSE](sse14.md)
- [Host preparation during same-card peer copies](sse13-overlap.md)
- [K200 peer transfer completion and lease lifetime](transport.md)
- [Same-payload HBM packet completion](latency12.md)

## Kernel studies

- [Compact M28 slice accumulation on KL1](hpc-compact-contract.md)
- [M28 signed-digit GEMM on KL1](hpc-dense.md)
- [KL1 nearest-even activation encoding and W17 projection measurements](hpc-exact.md)
- [Four-row W8 projection on KL1](hpc-four.md)
- [Stream16 single-row activation encoding](hpc-m1-split.md)
- [Single-row decode projections on KL1](hpc-precision.md)
- [Contiguous M28 projections on KL1](hpc-prefill.md)
- [Compact splits and striped merges on KL1](hpc-segments.md)
- [KL1 vector arithmetic, packing and paged reductions](hpc-vector.md)
