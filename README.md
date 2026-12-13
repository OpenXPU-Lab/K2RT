# K2RT

**A general-purpose compute stack for Kunlun KL1 accelerators, developed by OpenXPU-Lab.**

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Build](docs/install.md) · [Hardware](docs/research/hardware.md) · [Measurements](docs/research/performance.md) · [Release notes](CHANGELOG.md)

K2RT gives applications a single logical K200 card. On supported operations, the runtime places tensor shards in separate memory domains, schedules work and joins the results. A compiler can emit an ordered plan or use a supported IREE HAL path. Applications keep their tensor semantics and precision requirements. The runtime owns device resources and reports unsupported requests explicitly.

**v0.8.0-rc.1** is a source release candidate. The host library builds without a vendor SDK. Running on KL1 needs a compatible Linux driver, the appropriate vendor components and admitted device programs. Hardware evidence covers one K200. Treat other KL1 variants as unverified.

## Measured planning on main

[Whole-graph KL1 results](docs/research/graph20.md) cover shared W8 storage, multirow and grouped products, parallel encoding and placement. On a 28-token input with five decode steps, median resident request time fell from 3.121 s to 0.829 s with identical FP32 output words. [Paged attention](docs/research/attention20.md) is verified separately. These are bounded experiments on main.

[Single-domain XDNN W8A16](docs/research/w8-portfolio22.md) now participates in measured Portfolio replay. The two K200 domains were tested separately. Legacy retained the single-request lead. Live mixed-provider execution still needs whole-graph validation.

[Compact multirow projections and split encoding](docs/research/graph21.md) reduced median resident request time from 838 to 761 ms and from 701 to 631 ms on two short inputs in a fresh comparison. This route requires explicit selection.

[Provider intake](docs/research/provider-intake.md) now binds reviewed images and shape-specific measurements to operator regions. [Shared W8 storage](docs/research/shared17.md) cut sampled peak HBM from 5.094 to 2.704 GB with bitwise agreement on the control. A separate three-digit prefill contract reduced median resident request time from 4.149 to 3.087 s. The faster two-digit prefill and a [PyTorch resident-wave configuration](compiler/platform/README.md) failed independent numerical gates.

[Graph scheduling](docs/research/dispatch16.md) places work using measured costs, independent memory budgets and explicit dependencies. In an eight-output Q4/Q8 graph, placement and activation reuse reduced resident execution from 4.963 to 3.072 ms. The [request planner](docs/research/portfolio-compare.md) compares whole implementations under the arithmetic contracts accepted by the caller. [Stream16](tensor/kl1_stream16/README.md) keeps K32 scales and reuses paired activations. A separate [strict Direct experiment](docs/research/flow16.md) verifies transfers at graph boundaries. These paths require matched assets and explicit admission.

## Earlier provider measurements

[Paired K32 execution](docs/research/paired15.md) replaced all 254 single-row projection dispatches per step on a 42-layer workload. Greedy decode rose from 1.40 to 2.83 tokens/s against the ordered Q8 route, with higher memory use, changed floating-point results and lower throughput than the folded INT8 route.

[Direct block-scaled projections](docs/research/block15.md) and [guarded Direct SSE](docs/research/direct15.md) now run through complete dual-domain graphs. Both remain opt-in. Smaller weights and faster individual transfers failed to reduce request time in these comparisons. The [resident FlashAttention graph](docs/research/flash15.md) tests paired INT8 activation rows on a separate two-block workload. The [vLLM comparison](docs/research/vllm15.md) covers worker-owned teardown and concurrent output checks.

The [resident graph comparison](docs/research/provider14.md) exercises an eight-role MAC pipeline, measured algorithm selection and diagonal depth products. Together the native providers replaced all 256 matrix products per decode step on two domains and preserved the last-row FP32 logits bit for bit. For a 42-layer network with 28 input and six generated tokens, resident-request latency fell from 656.65 to 617.52 ms. Prefill keeps the vendor matrix provider. These paths are opt-in and keep the three-plane weight representation.

The [W53 integration](docs/research/sd14.md) reproduced all 20 diffusion steps and the historical PNG in 12.05 s end to end, within the historical timing range. The [vLLM comparison](docs/research/vllm14.md) measures two real serving implementations with a common CPU frontend. K2RT retains accelerator offload for FC and gated MLP. Its eight-request throughput still trails the old ABI.

- [Community Q4 programs](docs/research/q414.md) and [FlashAttention with a resident consumer](docs/research/flash14.md) have device evidence at the subgraph level.
- [Direct SSE](docs/research/sse14.md) uses a separately tested, temporary driver. The standard runtime keeps the existing transport.

## v0.8 application baselines on K200

The [matrix compiler](compiler/v04/wide.py) can join three activation panels in one vendor call while retaining the original reduction and existing resource owner. On a resident 2B Transformer, the 28-input, six-output request fell from **747 to 628 ms** with identical last-row logits. Decode stayed near 15 tokens/s. [Measured schedules, precision modes and padding](docs/research/scale13.md)

[ResNet-50](examples/vision13/README.md) reached 54.7–56.1 images/s by overlapping JPEG preprocessing with execution. Single-image latency increased. [SD1.5](docs/research/sd15-full13.md) completed a pair of 20-step images in 26.06 s across two domains. These examples use different host and device boundaries.

Explore the [original community Q4 packer](docs/research/math-reuse13.md), [historical framework adapters](examples/reuse13/README.md), [paged attention](examples/paged13/README.md) and [communication measurements](docs/research/sse13-overlap.md). These paths have separate admission and precision requirements.

## Earlier graph work

[Compile a tensor graph](compiler/v04/program.py) with fan-out, residuals, compact projections, tiled attention and reductions. The [runtime](runtime/program.py) places live tensors, validates disjoint work on independent streams and returns compact results with explicit status. The [hardware matrix](docs/research/hardware.md) separates device evidence from experimental paths.

On one K200, a two-block image Transformer sustained **10,326 images/s** with two streams per domain, compared with **9,551** for the same work interleaved on one stream per domain. The vision network reached **9,660 images/s**. These are batched, prepared-input measurements on small trained networks. [Full denominators, latency and memory](docs/research/networks12.md) · [Reproduction](examples/networks12/README.md) · [Communication](docs/research/latency12.md)

## Earlier resident dataflow

The [native compiler](compiler/v04/dataflow.py) now keeps matrix outputs, activation tiles and dynamic row factors on the device across CL and SDNN commands. [Runtime](runtime/dataflow.py) supports a single terminal wait per active domain, different weight formats and independent readers. The [worked example](examples/dataflow/README.md) includes linked-program checks and a full classifier test.

A captured A4W4 projection took **64.33 µs** on two domains with a proven exact reduction, down from 124.03 µs. That measures a resident product. The [full graph table](docs/research/flow11.md) includes input packing, transfers, waits, result assembly and the separate cost of session preparation. [Proof and limits](docs/research/reduce11.md) · [Two-reader test](docs/research/fanout11.md) · [Transfer controls](docs/research/transport.md)

## Packed matrix baseline

The [packed matrix path](examples/packed/README.md) shares one activation across compatible output projections, retains weight codes and scales, and chooses a different domain schedule for resident throughput and requests that cross the host boundary. The provider can upload, dispatch, wait and read back in one call. The compiler admits separate FP16-scale, compact activation and FP32-scale images.

On one K200, an A8W4 M1/K2048/N4096 projection took **125.0 µs** per operation in an eight-repeat resident graph. A changed input from signed row codes through the complete FP32 output took **265.1 µs**. The small A8W8 batch selected one domain for request latency and two for resident throughput. [Compare timings and precision](docs/research/packed.md) · [Application checks](docs/research/application10.md) · [Transfer completion](docs/research/transport.md)

## Start on a CPU host

Prepare the [host environment](docs/install.md) on Linux x86-64 with AVX and F16C, Rust and Cargo 1.85.1, C11 and C++17 compilers, Bash, CPython 3.10–3.12 and NumPy from `requirements-host.txt`. Run the following in the checkout.

```sh
cargo build --release --offline --locked
bash tools/verify_public.sh
python3 -IB tools/replay_public.py --self-test
```

The first command builds `target/release/libk2rt.so`. The second exercises Rust ownership and links four C programs to the library. The third recalculates measurements from sanitized integer counts and timings. These checks require no accelerator. For a first hardware run, follow [the guarded vendor reduction procedure](docs/reproduce-device.md). It is separate from the native kernel path.

## What runs where

| Layer | Public entry | Scope in this candidate |
| --- | --- | --- |
| Runtime | [Rust](runtime/lib.rs) · [C ABI](include/k2rt.h) | Versioned function tables, bounded views, queues and explicit ownership through retirement. |
| Compiler | [Lowering](compiler/v03/lower.py) · [Commands](compiler/v04/commands.py) · [IREE](compiler/iree_platform) | Typed operators, checked shapes, placement and native command emission for supported graphs. General KL1 code generation remains partial. |
| Native Math | [Tensor library](tensor) · [KL1 provider](backends/kl1/v04) | Integer matrices, packed formats, reduction and vector kernels. Precision, scale ordering and reduction order are part of the contract. |
| Memory | [Arena](runtime/native_arena) · [Placement](compiler/v04/placement9.py) | Domain-local HBM, bounded views and reuse. Explicit L3 workspace selection is experimental and opt-in. |
| Logical card | [Card planner](runtime/card) · [Transport](runtime/transport) | Supported products and row workloads can span two PDs. Direct peer DMA has separate admission requirements. The [measured route planner](runtime/transport/fabric9.py) is experimental. |
| Frameworks | [Adapters](frameworks) · [Examples](examples) | PyTorch, ONNX Runtime, GGML and other integrations cover selected operations. OpenCL C and Triton support restricted import patterns. |

### What the hardware experiments changed

* A 128 MiB transfer in each direction reached **107.53 GB/s aggregate** at the median of three concurrent trials. With 4 KiB in one direction, driver staging took **17.18 µs** versus **602.19 µs** for direct DMA. One route cannot serve every packet size well.
* Two independent domains reached **160.76 INT8 TOPS** on a resident matrix workload. Repacking through the on-chip shuffle path can dominate the same computation when weights are streamed. [See the workload definitions and limits](docs/research/performance.md).
* The transfer engine exchanged HBM and L3 data across domains. A compute kernel reading remote L3 directly faulted. K2RT keeps allocation ownership and transfer dependencies explicit. [Capability matrix and failed controls](docs/research/hardware.md).

These are bounded experiments. Peak device rates, model throughput and full framework compatibility require separate evidence.

## Development

Start with the [architecture](docs/architecture.md), [release policy](docs/releases.md) and [contributor guide](CONTRIBUTING.md). The public tree contains source, selected redistributable fixtures and sanitized measurements. Supply model files, vendor SDKs and device tools separately.

K2RT originals are licensed under [Apache-2.0](LICENSE). Bundled components retain their respective terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
