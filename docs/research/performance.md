# K200 measured performance

## End-to-end comparisons on main

| Workload and scope | Observed result | Evidence |
|---|---|---|
| Eight resident Q4/Q8 projections on both domains | 4.963 ms alternating, 3.867 ms after placement, 3.072 ms with encoder reuse. Planning and uploads excluded. | [Placement and reuse](dispatch16.md) |
| K32 compact projections, three warm greedy requests per route | 2.834 → 6.876 decode tok/s, 1.169 → 1.465 tok/s with prefill. All 2,350,080 FP32 words agree between these two arms. | [Greedy records](../../examples/reuse13/stream16_greedy.json) |
| Automatic whole-request choice | Compare calibrated arithmetic, shape, residency and per-domain limits before binding the selected graph. | [Whole requests](portfolio-compare.md) |
| Strict Direct graph receipts | 616.90 → 605.15 ms median six-result request. Includes confirmation. Experimental driver only. | [Host and Direct](flow16.md) |
| Earlier paired SDNN on every single-row decode projection | 2.825 tok/s, 5.137 s median full request, 5.099 GB sampled HBM. All last rows passed the FP64 tolerance on this trajectory. | [Device takeover](paired15.md) |
| Dual-domain 2B, 28 input positions and five later calls | Compact Q8_0 generated 1.396 decode tok/s. S4 saved 1.125 GB and missed the Q8 accuracy gate. | [Five placements and representations](block15.md) |
| Same folded network and module, six generated IDs | Host 616.06 ms vs guarded Direct 699.17 ms. All 72 last-row captures match. | [SSE and host control](direct15.md) |
| Synthetic two-block classifier on PD0 | Stage waits 3.423 ms vs terminal wait 2.879 ms. Paired activations tested separately on the uncalibrated graph. | [Attention](flash15.md) · [Residual precision](../../examples/reuse13/flash15/RESIDUAL.md) |
| vLLM CPU with FC and SwiGLU on PD1, eight clients | Old ABI 150.34–151.62 tok/s, K2RT 146.58–149.69. Per-client equality failed in one candidate arm. | [Worker comparison](vllm15.md) |

The folded matrix graph, ordered FP32 projection graph and vLLM service use different arithmetic and host participation. Compare rates within each experiment.

## Provider integration on main

[Resident decode](provider14.md) · [Two real vLLM implementations](vllm14.md) · [W53 and SD1.5](sd14.md) · [Q4 device programs](q414.md) · [FlashAttention](flash14.md) · [Bounded SSE polling](sse14.md)

The resident model, HTTP, independent diffusion process and device subgraph clocks have separate denominators. The earlier release measurements follow.

## Larger applications

[Transformer schedule and precision matrix](scale13.md) · [Pretrained ResNet-50](../../examples/vision13/README.md) · [Full diffusion](sd15-full13.md) · [Community Q4 adapter](math-reuse13.md) · [SSE and EDMA](sse13-overlap.md). The Transformer record separates resident and process timing. Each vision series includes JPEG decoding and ranking. Diffusion measures independent cold-start requests through PNG output.

## Whole graphs and scheduling

[Trained networks](networks12.md) cover useful and padded throughput, wave latency, separate placement controls and matched stream counts. [Mixed Q4/Q8 residual graphs](residual12.md), [proof planning](reduce11-planner.md) and [same-payload communication](latency12.md) have different timing boundaries.

## Resident dataflow

The current [full-chain comparison](flow11.md) separates input packing, device requests, synchronization, preparation and explicit transfers. [Two-reader reuse](fanout11.md), [exact matrix reductions](reduce11.md) and [confirmed SSE completion](transport.md) use separate controls. Earlier packed measurements below describe the v0.5 series.

Direct HBM peer copy reached a median **107.53 GB/s aggregate** with 128 MiB in each direction. At that packet size, the one-way medians were **62.85 GB/s** from PD0 to PD1 and **80.69 GB/s** in reverse. The 4 KiB comparison favored staged transfers on latency. Packet size, destination tier, concurrent callers and resident compute materially changed the observed results. [Public measurement data](public-measurements.json) · [Hardware evidence](hardware.md)

## Matrix graphs and complete requests

[Matched resident and request measurements](packed.md) include per-domain schedules, activation layout, panel and eight-role controls, input updates, terminal fences and logical FP32 outputs. [Application checks](application10.md) cover two integer networks and captured projection inputs. [Small transfers](transport.md) compare coalescing and host dispatch separately. The larger sweeps below retain their original timing scope.

## Cross-domain transfers

All rates use decimal GB/s. Packet sizes use binary KiB and MiB. Peer timing runs from the first host copy call entering to the last copy call returning, with successful completion corroborated by the driver for the direct path. The independent readback and guard checks run after this interval. For duplex tests, the numerator adds the effective bytes in both directions once each. Each row below is from three measured rounds with one caller in each active direction. [Public measurement data](public-measurements.json)

| Direct HBM path | Bytes per direction | Median GB/s | Observed GB/s range | Median interval |
| --- | ---: | ---: | ---: | ---: |
| PD0 → PD1 | 128 MiB | 62.85 | 56.67–73.30 | 2.136 ms |
| PD1 → PD0 | 128 MiB | 80.69 | 74.81–89.36 | 1.663 ms |
| Duplex, aggregate | 128 MiB | 107.53 | 84.24–114.01 | 2.496 ms |
| PD0 → PD1 | 64 MiB | 56.90 | 38.39–59.25 | 1.179 ms |
| PD1 → PD0 | 64 MiB | 46.06 | 42.24–74.38 | 1.457 ms |
| Duplex, aggregate | 64 MiB | 69.14 | 60.69–101.91 | 1.941 ms |

The directional ordering reversed between the 64 MiB and 128 MiB samples. These are short observed series on the tested stack. The fastest round and the median both describe host-visible useful payload, with no bus-level counters in the numerator. [Public measurement data](public-measurements.json)

### Small packets and staging

The direct path requires a positive multiple of 4 KiB. The 4-byte case used explicit host staging and took a median 18.65 µs over five measured one-way rounds. The 4 KiB route sweep returned the following medians, with three rounds for EDMA or explicit relay and five for direct. EDMA staged payload in driver-managed host memory. The explicit relay measured the device-to-host and host-to-device copies and their waits. [Public measurement data](public-measurements.json)

| 4 KiB path | PD0 → PD1 | PD1 → PD0 | Duplex |
| --- | ---: | ---: | ---: |
| Driver EDMA | 17.18 µs | 17.25 µs | 56.47 µs |
| Explicit host relay | 22.08 µs | 21.86 µs | 43.48 µs |
| Direct SSE-DMA | 602.19 µs | 462.91 µs | 381.15 µs |

At 8 MiB for PD0 → PD1 in the same route sweep, direct reached 14.67 GB/s, driver EDMA 2.90 GB/s and explicit host relay 1.51 GB/s. These results establish both a small-packet latency counterexample and a larger-packet throughput advantage for the tested direct route. [Public measurement data](public-measurements.json)

### Transfers involving L3

Each row uses direct peer copy, 512 KiB per request and three measured rounds per direction or duplex series. The tiers refer to actual runtime allocations at the source and destination of each call. For a duplex HBM → L3 case, each direction has its own HBM source and L3 destination. [Allocation controls](hardware.md#memory-ownership-and-capacity-evidence) · [Public measurement data](public-measurements.json)

| Source → destination tier | PD0 → PD1 | PD1 → PD0 | Duplex, aggregate |
| --- | ---: | ---: | ---: |
| HBM → L3 | 0.80 GB/s | 0.79 GB/s | 3.17 GB/s |
| L3 → HBM | 0.57 GB/s | 0.57 GB/s | 1.49 GB/s |
| L3 → L3 | 1.08 GB/s | 0.71 GB/s | 1.97 GB/s |

### One engine per source in the measured driver

When each caller transferred 8 MiB, the median payload rates below count all calls once over their joint host interval. The one-caller controls come from the route sweep. The two- and four-caller cases used three rounds each.

| Callers per direction | PD0 → PD1 | PD1 → PD0 | Duplex total |
| --- | ---: | ---: | ---: |
| 1 | 14.67 GB/s | 16.43 GB/s | 19.65 GB/s |
| 2 | 10.83 GB/s | 12.50 GB/s | 15.43 GB/s |
| 4 | 8.29 GB/s | 8.77 GB/s | 19.19 GB/s |

The source-side lock serializes callers of the direct driver route. Larger contiguous transfers were more promising than additional callers. For example, the single 32 MiB case from PD0 reached 28.60 GB/s, compared with 8.29 GB/s across four 8 MiB requests with the same total payload. These measurements exclude any application work needed to pack noncontiguous buffers. They do not prove the physical fabric has a single lane.

## Read, copy and computation measurements

The read sweep used 256 MiB per active PD and a validated per-worker summary. Its numerator is configured logical input bytes. The result validation checks summaries and guards, with physical HBM transaction bytes outside the measurement scope. Medians below exclude the first launch of each six-round case. Copy and operand columns in other rows use separate byte conventions. [Public measurement data](public-measurements.json)

| Read path | PD0 | PD1 | Two domains, both launch orders |
| --- | ---: | ---: | ---: |
| Eight active DMAIN workers, 2 MiB per packet | 138.22 GB/s | 150.35 GB/s | 288.52 / 282.94 GB/s |
| 32 active CL read workers, 8 KiB per packet | 88.60 GB/s | 88.63 GB/s | 177.51 / 177.47 GB/s |

On PD1 with four clusters and 16 active cores per cluster, a validation launch preceded five timed launches with one tail wait. The synchronous CL copy measured 144.38 GB/s of logical GM reads plus writes, or 72.19 GB/s of copied payload. Independent FP32 add and integer XOR achieved 54.89 and 54.83 billion lane operations per second. The dependent versions achieved 37.92 and 37.90. Architectural LM operand rates count three 32-byte operand spans per vector instruction. These results include the configured program structure and host launch/completion interval. [Public measurement data](public-measurements.json)

The same-domain 256 KiB vendor XDNN copy controls gave warm effective-payload medians of 6.16 GB/s for HBM → HBM, 6.08 for HBM → L3, 6.22 for L3 → HBM and 6.29 for L3 → L3. These are PD0 results only. Each path has six warm observations from two input seeds. The 256 KiB local-copy experiment did not sample PD1. They include host submission and wait. [Public measurement data](public-measurements.json)

At `M=32`, `K=1024`, four clusters and two result slots, the resident SDNN dual-domain tests reported 160.76 TOPS for INT8 × INT8, 170.42 for INT8 × INT4, and 175.21 for INT4 × INT4. The INT16 × INT16 case used 16 columns and reported 48.03 TOPS. These rates count two logical operations per multiply-accumulate. They use the span from the earliest timed host submission until the later completion. Each case had eight measured launches per active PD. Resident panels are reused across 256 repeats. [Public measurement data](public-measurements.json)

On PD0, the same four-cluster `K=1024` INT8 × INT8 work measured 84.98 TOPS with resident operands and 1.74 TOPS with full reload. The targeted path comparison retained the logical matrix work and measured 45.68 TOPS for repeated MAC lock/configuration with L1 inputs resident, 3.36 when re-shuffling weights from L2, 2.23 when also reloading weights from GM, and 1.77 when reloading both operands. These are whole-path changes, with individual instruction or engine costs unresolved. [Public measurement data](public-measurements.json)

For the three 32-launch scaled matrix cases, the ordered pipeline was 2.20–2.66× faster than the baseline. Tree reduction was 3.66–4.72× faster under its own numerical contract. It changed 2,736–3,198 FP32 output words of 4,096. The tree relative L2 differences were about 1.04–1.42 × 10⁻⁷. The ordered variant owns the exact-order results. Reassociation changes the floating-point reduction order without changing the stored input type. [Public measurement data](public-measurements.json)

## Contention and placement

The same-PD tests compared each workload with two bracketed solo samples. The numerator is the sum of matching solo medians and the denominator is the joint host critical interval. CL copy plus CL SIMD measured 1.01–1.02× on this ratio. SDNN plus CL copy reached 1.72–1.74×, and SDNN plus CL SIMD reached 1.88×. With all three workers present the ratio was 1.42× in both start orders. SIMD elapsed time grew to about 2.11× its solo median. These are host timing relationships. Per-engine utilization and the contribution of readback interference remain unresolved. [Public measurement data](public-measurements.json)

With 32 MiB of direct HBM payload per direction, two idle observations spanned 44.49–64.39 GB/s. With concurrent SDNN reload on both domains, two observations were 41.95 and 51.67 GB/s. The host compute intervals covered the peer interval in both loaded observations. The spread in the idle and loaded results limits the evidence for a stable slowdown estimate. Multiple-callers tests also showed that adding callers to one direction did not consistently improve the useful rate. [Public measurement data](public-measurements.json)

The same three projections ran on both kernels, with (M,N,K/32,mode) equal to (1,512,64,18), (4,512,16,16) and (32,128,2,19). Each timed batch launched the sequence eight times followed by a single wait. Each arm ran four batches. On the eight-role flow9 kernel the hot workspace speedups were 1.04× and 1.02× across domains. With setup and the first batch included, the policy chose main memory for one batch and workspace for four or 64. The panel8 control selected workspace at all three counts. All three decisions evaluate buffer staging plus the first interval plus (batch count − 1) times the hot median. The four-batch estimate uses a modeled hot cost, and 64 extrapolates beyond the four observed batches per arm. The estimates exclude context open and close, image binding, graph preparation and readback validation. [Public measurement data](public-measurements.json)

## Recalculate the published numbers

From the source root, run `python -B tools/replay_public.py --self-test`. It verifies the dataset digest, derives the reported rates and timing ratios, and exercises counterexamples for a missing direct acknowledgement, a duplicate lane, an inverted interval, a changed copy domain and a changed matrix dimension. The bundled JSON keeps payload counts and relative host times. The original device recordings and payload bytes are outside this distribution. [Replay tool](../../tools/replay_public.py) · [Public measurement data](public-measurements.json)

## Why data movement dominates a matrix kernel

A single-domain controlled SDNN experiment used M32, K1024, four clusters, two output slots, 256 internal repetitions and eight measured launches. Inputs, reference and result were held constant within each mode. The table divides each batch duration by eight. [Raw integer times for both orders and all four modes](path-sweep.json)

| INT8 × INT8 data path | Forward, µs | Reverse, µs |
| --- | ---: | ---: |
| L1D and L1W resident with repeated MAC lock | 94.013 | 94.047 |
| Repack L2 to L1W using DS each time | 1278.887 | 1278.964 |
| Also reload weights from HBM | 1926.044 | 1970.251 |
| Reload both inputs | 2428.725 | 2448.054 |

Repacking alone added about 1.185 ms per launch. It accounts for about half the additional time between the locked resident and fully reloaded cases. These conditional differences include dependencies and configuration. They are not standalone hardware bandwidths. The useful optimization boundary is the lifetime of a packed tile across operations. Reuse of an L2 allocation alone leaves a substantial cost.

## Planner interface

The experimental [transport planner](../../runtime/transport/fabric9.py) coalesces contiguous ranges and evaluates duplex schedules only for independent transfers. An unbound public dataset can be inspected offline. Runtime route selection requires a verified matching identity, owner, driver state and explicit permission for any host staging. A measured interval excludes the producer wait, verification and resource teardown. The planner does not modify driver settings. [Planner tests](../../runtime/transport/test_fabric9.py)

Run the two offline policy suites from the repository root.

```sh
python3 -B -m unittest runtime.transport.test_fabric9 compiler.v04.test_placement9
```

## Shared storage and region selection

[Full graph comparisons](shared17.md) include the ordered control, independent reordered input and rejected fast variants. [Calibrations](provider-intake.md) cover both domains, with separate holdout shapes. [Framework replay](../../compiler/platform/README.md) includes a numerical rejection on disjoint inputs.
