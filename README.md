# K2RT

[简体中文](README.zh-CN.md)

K2RT is a general-purpose compute platform for Kunlun KL1 accelerators. Applications see one logical K200 card. The compiler plans work across its two physical domains (PDs), and the Rust runtime manages buffers, queues and completion through a versioned C ABI.

[v0.8.0-rc.1](https://github.com/OpenXPU-Lab/K2RT/releases/tag/v0.8.0-rc.1) · [Architecture](docs/architecture.md) · [架构](docs/architecture.zh-CN.md) · [Examples](examples) · [Research](docs/research/README.md)

## Start on a CPU host

On Linux x86-64 with AVX and F16C, use Rust and Cargo 1.85.1, C11 and C++17 compilers, Bash and CPython 3.10–3.12. From the checkout, build the library and verify the C interface and published measurements.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-host.txt
cargo build --release --offline --locked
bash tools/verify_public.sh
python3 -IB tools/replay_public.py --self-test
```

The build produces `target/release/libk2rt.so`. Try the [dataflow example](examples/dataflow/README.md), or follow the [offline install](docs/install.md) and [KL1 device setup](docs/reproduce-device.md) guides.

## From graph to hardware

```mermaid
flowchart TD
  A[Frameworks and applications] --> B[Compiler and unified planner]
  B --> C[Provider selection]
  C --> D[Native math and KL1 commands]
  C --> E[Host operations]
  D --> F[Rust runtime and C ABI]
  F --> G[PD0 · HBM and L3]
  F --> H[PD1 · HBM and L3]
  G <-->|Explicit transfers| H
```

- [Framework adapters](frameworks) connect selected PyTorch, ONNX Runtime and GGML operations. The [compiler](compiler/v04/commands.py) lowers supported graphs into typed commands.
- The [unified planner](compiler/portfolio.py) compares eligible implementations by compute, setup and movement cost. [Providers](compiler/admission.py) declare supported shapes, memory layouts and numerical contracts.
- [Native Math](tensor) supplies packed matrix products, reductions and vector operations. The [KL1 backend](backends/kl1/v04) submits device work.
- The [runtime](runtime/lib.rs) exposes [C function tables](include/k2rt.h). [Card scheduling](runtime/card) distributes work across domain-local HBM, with explicit L3 workspace and [transfers](runtime/transport) for supported routes.

## On one K200

**SD1.5** generated two 512 × 512 images in **26.06 s** with one request per PD, compared with **46.82 s** in sequence on PD0. Both runs used 20 Euler steps and timed the batch through the last PNG. [Pipeline and measurements](docs/research/sd15-full13.md)

**On main**, compact projections and split encoding reduced median resident request time from **837.66 to 760.80 ms** on input A. The 42-layer Q8_0 graph used 28 prompt IDs and five decode steps, with three runs per route after weight upload. [Graph comparison](docs/research/graph21.md)

## Develop with K2RT

[OpenXPU-Lab](https://github.com/OpenXPU-Lab) · [KL1 driver](https://github.com/OpenXPU-Lab/kunlun-kl1-driver) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
