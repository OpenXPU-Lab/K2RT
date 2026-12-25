# K2RT architecture

## Decisions and execution

| Boundary | Implementation | What it decides |
| --- | --- | --- |
| Application | [GGUF](../frameworks/ggml/model/STANDARD.md), [Torch](../frameworks/torch), [ONNX Runtime](../frameworks/onnxruntime) | Validate model metadata, input order and output rows. GGML and native Stack have different KV owners. |
| Compiler | [IR](../compiler/ir), [Registry](../compiler/REGISTRY.md), [dispatcher](../compiler/dispatch.py) | Specify views and dependencies. Choose an admissible implementation and include conversions, memory and transfers. |
| Runtime | [Core directory](../include/k2rt_core.h), [arena](../runtime/native_arena/arena.cpp), [reservations](../runtime/reservations/reserve.py) | Negotiate typed tables within one loaded runtime, manage allocations and charge cooperating clients for the full reservation. |
| Execution | [KL1 providers](../runtime/kl1/README.md), [Stack](../runtime/kv_cache), [resident experts](../native/kl1/iq/resident/REBUILD.md) | The owner checks geometry and lifetime before submission and keeps resources until completion. |
| Evaluation | [Quality checks](../quality/README.md), [search](../search) | Match observed output, scope and artifact identity. Promotion needs separate evidence of correctness and speed. |

For a controlled Stack request, `frontend.prepare` produces the invocation.
Run the inspected binary's plan command and keep its exact output. The
[command binder](../compiler/kl1_model_routes.py) compares the plan and
approved package, then returns the command, environment changes and ticket.
`run_model` uses that binder under a controller-supplied card lock and checks
fresh free pages including headroom beyond the arena. The caller still owns
the lock, worker identity, mapped libraries, monitoring, drain and exit.
Uncertain completion keeps the reservation. Calling the raw CLI or C ABI
directly bypasses this cooperating launcher.

Stack 1.3 exposes `run_io`. Compiling capture support makes this ABI
available. Execution with zero masks uses ordinary projections. For the
last prompt row, `last` can narrow the final feed-forward computation.
`full-last` keeps the final device batch at full width and sends its last
hidden row to the CPU head. The receipt accounts for both widths. An old
client with the same Dense library can still lack this protocol.

Historical examples below retain the limits of the specific runs they describe.
For current build and dispatch contracts consult the linked implementation guides.

## Resident operators and mixed graphs

[Executable regions](q4-resident.md) connect the Portfolio registry to native owners. A logical tensor may cross a graph frontier only with a compatible physical representation or an explicit, measured transition. The [low-bit budget](../compiler/lowbit/capacity.py) tracks HBM and software-managed L3 separately per PD. Persistent owners remain charged until retirement. [Numerical acceptance](../compiler/lowbit/acceptance.py) separates quantization quality, activation error and device implementation error.

## Measured region planning

The [portfolio](../compiler/portfolio.py) matches operations and views against provider evidence. A [dependency scheduler](../compiler/dispatch.py) accounts for engine availability, explicit copies and separate budgets for each resource pool. The generic scheduler accepts any number of named domains. Only the K200 adapters have device evidence. Policy, costs and measured boundaries · Arithmetic contracts

## Provider boundaries

Keep implementations that already work. Match numerical contract, layout, actual device, artifact and owner before comparing time or memory. The [matrix planner](../compiler/v04/auto_card.py) scores eligible whole-request layouts after optional row joining. The community Q4 adapter supplies packed bytes to the same owner. The framework adapters exchange approved host buffers only where that ABI permits it. The diffusion pipeline runs in isolated processes with fenced scratch. Provider selection is local to these families. Cross-owner raw pointers, automatic loading of unreviewed images and implicit CPU substitution are unsupported.

[简体中文](architecture.zh-CN.md)

## Resident tensor programs

[Program](../compiler/v04/program.py) describes physical views, typed operators and their explicit dependencies. Row slices extend the lifetime of the parent. Equal-sized fully defined scratch buffers can share a slot after the previous last read. Constants, guards, outputs and per-operation status remain protected. Matrix products consume compact activations. Single-consumer checks permit a tiled attention producer to emit A8 directly when the requested rounding and layout match.

[ProgramSession](../runtime/program.py) groups independent graphs by domain. Each group is placed once in an explicit workspace or ordinary memory. Main and auxiliary commands use the same owner and disjoint ranges. A graph with auxiliary work admits only launches and terminal fences. The provider checks ranges before dispatch, rejects outstanding work at entry, and drains each active stream independently. Unresolved resources stay with the owner. This path currently requires external image admission and trusted compiler plans.

[Wave selection](../compiler/v04/waves.py) ranks validated variants subject to storage and latency requirements, including the cost of the final partial batch. The application adapter supplies network topology. The compiler and runtime contain no classifier-specific shapes. Full graph evidence

## Earlier ordered chains

[Chain lowering](../compiler/v04/dataflow.py) partitions independent row tiles. Each tile keeps its producer, encoded activation, status or scale record, and all terminal readers on one owner. Matrix commands consume compact K32 codes directly. A fixed edge returns signed codes after an explicit power-of-two shift. A dynamic edge normalizes each row and schedules an FP32 SIMD multiply after each consumer. Compatible readers share the encoding. If their contracts differ the compiler rejects this plan.

[Runtime](../runtime/dataflow.py) binds pinned CL and SDNN programs under the same Rust owner, with a single ordered stream per active domain. Registrations distinguish engine, symbol, digest, PC and argument layout. Independent domain submissions interleave. Only the terminal waits precede readback. A request uploads input codes and downloads physical score rows plus status records. The conformance pass also checks intermediate bytes outside timing. A runtime error invalidates the session and a failed close retains the lease.

This path uses the native planner. IREE does not yet lower arbitrary graphs to these edges. The compiler needs validated images from the caller. There is no assumed coherence across domains, no simultaneous CL and SDNN execution guarantee, and no switch to a host encoder on failure. Scope and reproduction

K2RT is a programmable computing stack for the first-generation Kunlun K200. It gives applications a logical card, typed tensor operations and an explicit device execution interface. The same ownership model applies to native execution and to the supported IREE HAL path. Placement, precision, data movement and completion are part of the execution contract. [Build and verify K2RT](install.md)

## Ordered packed execution

[Projection lowering](../compiler/v04/packed_graph.py) takes numeric contracts and GGML block inputs. A8W8, A8W4 and A4W4 share the same K32 schedule. The compiler folds factors exactly into binary16 when possible or selects a separately admitted binary32 scale image. Compact input storage uses aligned overlapping L2 windows and non-overlapping L1D destinations. It requires binary16 factors. Incompatible inputs fail before submission.

A card plan groups compatible sibling products and constructs disjoint N slices. Local X storage is reused, allocations are translated into explicit software-managed L3 or HBM arenas, and each stream ends with a wait. The request planner estimates the extra input copy and host endpoint cost. The resident planner targets independent queue throughput. The [runtime](../runtime/packed.py) owns the physical schedule with the existing Rust buffer owner. A single provider call can perform the entire I/O cycle. The grants remain externally managed. Use separate worker lifetimes for changing the resident grant set. The native entry has its own evidence. IREE and framework adapters retain their existing coverage. Results and limitations

## Hardware and execution model

Baidu's Hot Chips 2020 architecture diagram shows two compute units. Each has four XPU clusters with 16 scalar/SIMD cores per cluster, four XPU-SDNN engines, 8 GB of HBM at a quoted 256 GB/s, and 16 MB of on-chip memory. The figure is on PDF page 11, numbered 10 on the slide. These are the vendor's hardware figures. K2RT exposes the two domains as PD0 and PD1 in its low-level interfaces, with each allocation owned by its physical domain. The measured allocator capacities, on-chip address observations and transfer rates have their own scopes. [Baidu architecture slide, Hot Chips 2020](https://hc32.hotchips.org/assets/program/conference/day2/HotChips2020_ML_Inference_Baidu_Kunlun_v5.pdf#page=11) · K2RT hardware evidence

```mermaid
flowchart TD
    A[Application or framework adapter] --> B[Tensor calls or typed graph lowering]
    B --> C[Native submission or supported IREE HAL path]
    C --> D[Versioned C ABI and Rust owner]
    D --> E[Logical-card placement and local buffer views]
    E --> P0[PD0 streams and buffers]
    E --> P1[PD1 streams and buffers]
    P0 <--> T[Explicit tensor transport]
    T <--> P1
```

## Source map and responsibility

| Layer | Entry points | Responsibility |
| --- | --- | --- |
| Runtime | [Rust host library](../runtime/lib.rs), [queue implementation](../runtime/queue.rs), [runtime contract](../runtime/README.md) | Owns allocations, staging memory, backend context and stream lifetime. Tracks accepted work, ambiguous completion and release status. |
| C ABI | [Base types](../include/k2rt.h), [buffer table](../include/k2rt_buffer.h), [dispatch table](../include/k2rt_dispatch.h), [queue table](../include/k2rt_queue.h), [tensor API](../include/k2rt_tensor.h) | Negotiates complete versioned function tables. Exposes opaque owners, bounded views and explicit submission/completion operations. |
| Compiler and execution integration | Typed lowering, KL1 command lowering, [native command contracts](../compiler/v04/commands.py), IREE HAL integration | Validates shapes and layouts, chooses supported operators, assigns storage and emits ordered plans. The backend checks each binding before submission. |
| Native math | [KL1 provider](../backends/kl1/v04/provider.h), [integer tensor operator](../tensor/matmul_integer.c), [matrix packing](../tensor/kl1_matrix), [SDNN research kernels](../tensor/kl1_raw9), [CL controls](../tensor/kl1_vector9) | Runs admitted CL or SDNN kernels and supported vendor library operations. Packed layouts, accumulator type, scale order, rounding and exactness are per-operator contracts. |
| Memory | [Runtime arena](../runtime/native_arena), [provider](../backends/kl1/v04/provider.c), [workspace planner](../compiler/v04/placement9.py), [placement policy](../compiler/v04/policy9.py) | Separates device buffers from host payloads, tracks lifetimes, and admits explicit L3 placement according to capacity and matched cost samples. |
| Dual PD | [Card planner](../include/k2rt_card_plan.h), [card API](../include/k2rt_card.h), [logical backend](../backends/logical), [native graph placement](../compiler/v04/auto_card.py) | Presents one physical card to ordinary callers. Supported workloads may use one domain, split work between domains, or use separate resident replicas. |
| Transport | [Redistribution API](../include/k2rt_redistribute.h), [collectives](../include/k2rt_collective.h), [transport implementation](../runtime/transport), [peer benchmark](../tensor/kl1_fabric9/fabric.cpp) | Moves explicitly sized tensor regions between owners. The standard cross-domain copy uses host staging. Driver-verified direct peer transfers are reported separately as measured capability. |
| Frameworks | [PyTorch](../frameworks/torch), [ONNX Runtime](../frameworks/onnxruntime), [GGML](../frameworks/ggml), [vLLM experiments](../frameworks/vllm), [OpenCL C import](../frameworks/opencl), [Triton import](../frameworks/triton) | Maps supported calls or subgraphs to K2RT and reports unsupported operators at the adapter boundary. The OpenCL C and Triton importers cover specific ahead-of-time kernel patterns. |

## Ownership, ordering and failure

A successful open transfers the backend object to an owner bound to its opening thread, domain, device generation and stream. Buffer IDs belong to that owner. A borrowed device address remains valid only within its allocation and permitted use interval. Other owners and PDs use explicit transfer operations. Successful submission returns a queue tail ticket. Waiting on the current ticket confirms completion for the batch on that stream. A prepared native replay reduces the number of host calls while retaining the original device submission and completion boundaries. [Runtime contract](../runtime/README.md) · [Queue ABI](../include/k2rt_queue.h) · [KL1 provider](../backends/kl1/v04/README.md)

When a callback may have queued work before failing, the owner retains the allocations and staging memory and reports the accepted prefix or ambiguous tail. Draining checks completion on the original owner. A failed batch remains failed after drain, and a close with unresolved completion keeps the owner alive. The device backend validates executable images, their parameter layouts and their memory views within the admitted scope. [C ownership contract](../include/k2rt.h) · [Native device checks](reproduce-device.md)

## Defaults and measured capabilities

- **Default scope.** The source build provides the CPU-verifiable Rust owner and versioned C interfaces. The logical-card interfaces hide domain placement for supported operators. The ordinary native CL bind and the explicit host-staged cross-domain copy remain the baseline interfaces. The SDNN bind and advanced placement experiments use explicit admission and configuration. Device builds require a compatible, user-supplied SDK. [Install guide](install.md) · [KL1 provider contract](../backends/kl1/v04/README.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)
- **Measured scope.** Guarded tests established same-domain CL and SDNN computation, local HBM and L3 access, peer transfer among HBM and L3 endpoints, dual-domain workloads, and scoped workspace allocation. Precision-changing reductions and the failed CL prefetch experiment are recorded alongside successful results. The measurements establish the tested configurations and workloads. Hardware report · Performance report and replay

## Related implementations

Paddle Lite documents a Kunlun XTCL route for K100 and K200 through NNAdapter, with an `xpu1` target. Its adapter builds supported subgraphs through the vendor graph API. The guide gives full coverage of its example list on R200 and partial model coverage on the first generation. This is a vendor graph integration reference for K2RT's supported-operator and data-movement comparisons. [Paddle Lite XTCL guide](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/docs/demo_guides/kunlunxin_xtcl.md) · [NNAdapter XTCL engine](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/nnadapter/nnadapter/src/driver/kunlunxin_xtcl/engine.cc)

`kunlunK200_lib` publishes a standalone C++ device library, native kernels and KL1 benchmarks. K2RT's SDNN research notes credit its Q4 layout and N32 pipeline as design references. K2RT builds its own execution contracts around Rust ownership, typed lowering, a C ABI and explicit dual-PD placement. [kunlunK200_lib](https://github.com/UnagiDojyou/kunlunK200_lib) · [K2RT SDNN research notes](../tensor/kl1_mac8/README.md)
