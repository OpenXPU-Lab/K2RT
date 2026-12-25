# K2RT

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Install](docs/install.md) · [Model guide](frameworks/ggml/model/STANDARD.md) · [Quality reports](quality/README.md)

K2RT is a compute runtime and compiler for Kunlun KL1 accelerators. The compiler places tensors and schedules work across a card's memory domains. The Rust runtime owns allocations and queues, exposes a [C API](include/k2rt_core.h) and tracks when resources can be reused.

**Source distribution.** The public tree includes host checks and reproducible summaries. Device builds require compatible external drivers, libraries and approved device programs. Model files, private launch permissions and proprietary binaries are supplied separately.

## Choose an entry point

| Task | Start here | Scope |
| --- | --- | --- |
| Run a tensor graph | [Compiler IR](compiler/ir), [Registry](compiler/REGISTRY.md), [Rust runtime](runtime) | Typed views, placement, dependency order and resource ownership |
| Use a framework | [PyTorch](frameworks/torch/README.md), [ONNX Runtime](frameworks/onnxruntime/README.md), [GGML](frameworks/ggml/README.md) | Each adapter lists the operations it can execute |
| Load a GGUF model | [Model frontend](frameworks/ggml/model/STANDARD.md) | Select the GGML graph or a compatible K2RT Stack executable |
| Run a split Qwen4 model | [Strata](runtime/strata/README.md), [resident expert build](native/kl1/iq/resident/REBUILD.md) | External engine, separate main and PLE files, explicit layer and format checks |
| Evaluate a change | [Quality](quality/README.md), [operator evidence](runtime/kl1/README.md), [search](search) | Compare matching artifacts, inputs and numerical contracts before selecting a default |

## What runs on the card

K200 PD0 ran all 42 MiniCPM5-2B or 22 TinyLlama transformer layers, including Q4_0 projections, attention and KV updates. The CPU handles embedding lookup and the GGML Q6_K output head. Stack 1.3 ran up to 512 positions with the short client and 1,024 with the [long client](runtime/kl1/README.md#long-prefill). For each fixed prefix, batches of 128 and 129 produced matching hidden and score digests. CPU-only GGML and Stack differed on every score row.

Run these commands from the repository root to check the published summaries without loading a model.

```sh
python3 -IB quality/check.py mini-summary
python3 -IB quality/check.py wide-summary
python3 -IB quality/check.py triad --published quality/k2rt_quality/wiki-triad.json 8d2d1ea802cc881af9c53acad133618d0ad473a99f45a79ff8e6378b3ad63d94
python3 -IB quality/check.py mini-summary --stack quality/k2rt_quality/mini-stack.json 8621c3c7419bb35204723f81097b7e714fdc448e474b013fc53850bab5e47881
```

The first two commands check the Mini CPU quantization comparison and the fixed prefixes. The third checks the [three-model GGML results](quality/README.md#三模型-wikitext-2-实测). The corrected community and K2RT GGML routes returned identical scores on all 1,874 blocks.

The last command checks a separate MiniCPM5-2B Q4_0 evaluation on all 559 WikiText-2 blocks. Perplexity was 16.58559 on CPU with 512-row batches and 16.57725 on K200 Stack with four 128-row batches. Stack predicted 64,773 of the 142,545 targets correctly. The aggregate does not measure agreement between backends.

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

Follow [installation](docs/install.md) to build the current source kit and prepare the host toolchain. Run `bash tools/kl1/test_source_kit.sh` for host regressions in a Git checkout, or `python3 -IB tools/reproduce_device.py --self-test` for the SDK-free reference check.

## Run on K200

Start with a compatible vendor Linux driver and XRE. The [SDK check](docs/reproduce-device.md) also uses XDNN. Set `XRE` and `XDNN` to the component directories and `DEVICE` to a reserved, idle XRE ordinal. The first command only compiles and links. The second submits a 32 × 4096 FP32 row reduction and checks the output, guards and resource release.

```sh
python3 -IB tools/reproduce_device.py --build-only --xre "$XRE" --xdnn "$XDNN"
python3 -IB tools/reproduce_device.py --run --device "$DEVICE" --xre "$XRE" --xdnn "$XDNN"
```

For native execution, build the [KL1 provider](backends/kl1/v04/README.md) and supply device programs approved for your target. The [OpenXPU-Lab driver patches](https://github.com/OpenXPU-Lab/kunlun-kl1-driver) are optional and enable specific same-card SSE-DMA experiments.

[Contribute](CONTRIBUTING.md) · [OpenXPU-Lab](https://github.com/OpenXPU-Lab) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
