# K2RT

[简体中文](README.zh-CN.md)

[MAIN46 grouped prefill, native KL1 weight layouts and GDN device components](examples/main46/README.md)

[MAIN45 Linux inference with a dual-PD Q6_K head, Fold43E and HC_POST](examples/main45/README.md)

[MAIN43 resident experts and Linux deployment](examples/main43/README.md)

[MAIN42 local service and validation](examples/main42/README.md)

K2RT is a general-purpose compute platform for Kunlun KL1 accelerators. It gives applications one logical K200 card and a choice of implementations for the work they submit. The compiler plans where tensors live and how operations run. The Rust runtime keeps memory and device programs alive until the work that uses them completes. · [MAIN41 local deployment and measurements](examples/main41/README.md)

[Source candidate v0.8.0-rc.1](https://github.com/OpenXPU-Lab/K2RT/releases/tag/v0.8.0-rc.1) · [Architecture](docs/architecture.md) · [Examples](examples) · [Measurements](docs/research/README.md)

## Generate text from GGUF

The [KL1 inference example](examples/gguf38) runs TinyLlama 1.1B Chat and Llama 2 7B Base Q4_0 with a pinned community llama.cpp graph. The K2RT adapter selects resident Q4 products and verifies device KV writes. Prompt processing and decode use the same weight objects. The [PD0 comparison](docs/research/gguf38.md) separates full-model timings from placement diagnostics and documents the remaining host work.

## Executable low-bit regions on main

The [mixed graph planner](docs/q4-resident.md) can bind a compact Q4_0 gated MLP, existing XDNN W8A16 sessions, M28 / M1 projections and native attention. It compares admitted plans across named tensor boundaries and charges persistent buffers, KV pages, workspace and explicit transfers. The [GGUF descriptors](compiler/lowbit/README.md) cover seven formats. IQ3 and IQ2 have no device route in this integration.

The [device endpoint API](docs/device-endpoints.md) lets synchronous regions share a live tensor or select an explicitly priced transfer. The host planner distinguishes M=1, 4, 8, 16 and 32. Only M1 H3584 I18944 has a Q4_0 execution adapter. W4-Gg is a separate derived panel description with no device offer.

On one real Qwen2.5-7B-Instruct layer-0 row, the combined Q4_0 MLP took **3.711 / 3.707 ms** from graph submission through completion on PD0 / PD1, tested separately. The corresponding host requests took **4.673 / 4.684 ms** with weights resident. A second test ran the measured MLP through Portfolio and passed its HBM output directly to a native residual add on the same owner. Only one MLP offer qualified. [Timing boundaries and reproduction](docs/mlp37.md) · [Build requirements](docs/q4-resident.md#build-and-admission)

## One card, two memory domains

Each physical domain (PD) has its own queues, address ranges and memory budget. A single allocation belongs to one PD. A tensor that can be partitioned can use space on both. The [card planner](runtime/card) tracks the largest contiguous allocation separately from the capacity available to shards.

For a group of projections that read the same activation, the [matrix planner](compiler/v04/auto_card.py) can group compatible products and split the output columns across PDs. It weighs the extra input copy and output assembly against parallel compute. Independent requests can instead run as replicas, each with its own weights and scratch space.

```mermaid
flowchart TD
  A[Framework adapter or application] --> B[Typed graph and numerical contract]
  B --> C[Compiler and scheduler]
  P[Provider implementations and measured costs] --> C
  C --> R[Rust runtime and versioned C ABI]
  R --> D0[PD0 · local HBM and L3]
  R --> D1[PD1 · local HBM and L3]
  D0 <-->|Explicit copy and completion| D1
```

## Try the host runtime

On Linux x86-64, use Rust and Cargo 1.85.1 and a C11 compiler. From the checkout root, build `libk2rt.so` and link the [C planning example](runtime/card_caller.c). This example uses two simulated domain descriptions and runs entirely on the CPU.

```sh
cargo build --release --locked --offline
cc -std=c11 -Iinclude runtime/card_caller.c -Ltarget/release \
  -Wl,-rpath,"$PWD/target/release" -lk2rt -o target/card-plan
./target/card-plan
```

Look for `PASS card topology`. The example calls `discover`, `plan` and `validate` through the [card API](include/k2rt_card_plan.h). It checks that a 1024 × 4096 × 4096 product gets two shards, then changes the device generation and checks that the old plan is rejected. The two shards produce 16 MiB of output to gather. To integrate your own caller, obtain the table with `k2rt_card_planner_v1` and supply the domain descriptors for your session.

For the full host suite, follow [installation](docs/install.md) to prepare AVX/F16C, C++17, Bash, CPython 3.10–3.12 and NumPy. Run `bash tools/verify_public.sh` and `python3 -IB tools/replay_public.py --self-test`.

## How a graph runs on main

**Compiler and unified planner.** The [compiler](compiler/v04/program.py) represents typed operations, tensor views and dependencies. The [Portfolio registry](compiler/portfolio.py) can offer several implementations of the same region. Shape, layout, precision and target determine which qualify. The [scheduler](compiler/dispatch.py) accounts for setup, conversion, transfers and live memory before choosing placements. A faster kernel can lose if its output requires an expensive conversion.

**Providers and Native Math.** A [provider](compiler/admission.py) binds supported operations to a specific implementation and its execution requirements. Choices include [native kernels](tensor), XDNN operators and adapters for existing packed weights. In the [packed matrix path](examples/packed/README.md), several products can reuse one encoded activation while retaining separate weight codes and scales. Reduction order and scale precision are part of the choice.

**Runtime and memory.** The [Rust owner](runtime/lib.rs) exposes [versioned C tables](include/k2rt.h) for resources and queues. A view keeps its parent allocation live. On supported paths, weights stay in HBM and the planner can assign temporary tiles to explicitly managed L3. The [transport layer](runtime/transport) tracks copies between owners. Consumers wait for completion before using a replica, and scratch becomes reusable after the last reader finishes.

**Framework entry points.** Use [PyTorch PrivateUse1](frameworks/torch/README.md) for native tensor storage, the [ONNX Runtime custom operator](frameworks/onnxruntime/README.md) for a pair of quantized projections, or the [GGML backend](frameworks/ggml/README.md) for supported subgraphs. Each example defines the tensors that cross the framework boundary.

## Run on K200

Start with a compatible vendor Linux driver and XRE. The [SDK check](docs/reproduce-device.md) also uses XDNN. Set `XRE` and `XDNN` to the component directories and `DEVICE` to a reserved, idle XRE ordinal. The first command only compiles and links. The second submits a 32 × 4096 FP32 row reduction and checks the output, guards and resource release.

```sh
python3 -IB tools/reproduce_device.py --build-only --xre "$XRE" --xdnn "$XDNN"
python3 -IB tools/reproduce_device.py --run --device "$DEVICE" --xre "$XRE" --xdnn "$XDNN"
```

For native execution, build the [KL1 provider](backends/kl1/v04/README.md) and follow the [dataflow example](examples/dataflow/README.md) with device programs approved for your target. The [OpenXPU-Lab driver patches](https://github.com/OpenXPU-Lab/kunlun-kl1-driver) are optional and enable specific same-card SSE-DMA experiments.

## Applications and versions

**[v0.8.0-rc.1](CHANGELOG.md) · Independent image requests.** The source candidate includes the host runtime, card planning, native math and application examples. In the [SD1.5 replicas example](examples/sd15/replicas/README.md), two 512 × 512 images took **26.06 s** with one request per PD and **46.82 s** in sequence on PD0. Both used 20 Euler steps. The [measurement](docs/research/sd15-full13.md) covers one paired comparison from launch to the last PNG. Each request used a fresh Python process. Both placements reproduced the reference images for their seeds.

**Main · A resident Transformer request.** The unified planner and [provider registration](docs/research/provider-intake.md) are under active development. In a [42-layer Q8_0 comparison](docs/research/graph21.md), compact projections and split encoding reduced median request time from **837.66 to 760.80 ms** on input A. Each route ran three times with 28 input tokens and five decode steps, excluding startup and weight upload. FP32 logits matched the device control bit for bit.

**Research candidates.** [Paged attention](docs/research/attention20.md) and [strict direct transfers](docs/research/flow16.md) have separate experiments and execution requirements. The [research guide](docs/research/README.md) groups the measurements by workload, memory placement and arithmetic.

[Contribute](CONTRIBUTING.md) · [OpenXPU-Lab](https://github.com/OpenXPU-Lab) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
