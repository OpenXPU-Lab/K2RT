# K200 storage hierarchy and interconnect

## Application and reuse evidence

| Interface | K200 evidence | Limit |
| --- | --- | --- |
| [Joined plane GEMM](scale13.md) | 96-row XDNN and 32-row controls, guarded buffers and FP64 comparison | Unit-scale intermediate with no live output maxima |
| [16-token physical pages](../../examples/paged13/README.md) | D32 noncontiguous pool through 16,384 tokens | Shared pool, component only |
| [External Q4 packer](math-reuse13.md) | Original host code feeding K2RT GEMV and GEMM | No new device image or memory owner |
| [Peer completion](sse13-overlap.md) | 2,016 Direct completions matched in the accepted window | Driver ACK required, no new kernel module deployed |

## Native mixed-stream evidence

| Path | K200 evidence | Limit |
| --- | --- | --- |
| Independent streams | [Graph comparisons](networks12.md) on both PDs, separate explicit waits, complete changing-input outputs and isolated SDNN/CL controls | Disjoint operands only. Concurrent work is inferred from time saved. No per-engine active-cycle counter |
| Online tiled attention | Causal and noncausal CL trials, independent packed sequences and optional direct A8 output | D32, at most 32 physical rows. Packed single-head. No long-context claim |
| Live storage | Independent PD workspaces and reused temporary slots with protected boundaries | Explicitly allocated, separate address spaces |
| Compact mixed precision | [Residual graph](residual12.md) uses A8/W4 and A8/W8. Exact shared-scale eligibility checked per operand | Equal K32 scales and proof required for the shared route |
| SDNN → CL → SDNN | Changed inputs and complete outputs on both domains, including a classifier and non-aligned terminal widths | Ordered dependencies on one stream per PD |
| CL activation tile | Fixed shift, dynamic row exponent, A4/A8 layout conversion, nonfinite and geometry controls | Explicit precision contract, bounded K32 geometry |
| FP32 SIMD restoration | One multiply after each dynamic consumer, checked against full references | General subnormal arithmetic remains unqualified |
| Shared-scale accumulation | Three MAC formats with matching per-column scales and exact integer bounds | Captured nonuniform Q4 does not qualify |
| Ordered tree alternative | Captured A4W4 operands passed the column proof and hardware comparison | Shape and actual bytes matter |
| Dual-domain execution | Row-local chains and separate column stripes | Distinct allocations. No remote address assumption |
| CL code size | [Reported SSE size exception](cl-limit.md) and pre-registration rejection | 16 KiB ceiling after alignment, independent of the image cache |
| Direct SSE | Driver-confirmed calls, direction and coalescing controls | Higher small-message latency than EDMA here |

[Chain measurements](flow11.md) · [Reduction checks](reduce11.md) · [SSE completion](transport.md)

## Memory domains

The evaluation used one K200 card with two execution and allocation domains, labeled PD0 and PD1. We exercised local compute and memory on each domain and checked cross-domain transfers in both directions. The recorded hardware scope is one card and its tested software configuration. The [measurement data](public-measurements.json) contains only the inputs to the public calculations. [Timing and throughput results](performance.md)

## Integrated native matrix scope

| Capability | Qualified scope | Boundary |
| --- | --- | --- |
| Ordered K32 reduction | A8W8, A8W4 and A4W4 with FP16 factors | FP32 factors exercised with A8W8 and A8W4. No blanket mode claim. |
| Compact X | Aligned group windows in L2, unchanged L1D stride, all three modes | FP16 scale plane only. |
| Multiple roles | DMA in, DS, MAC, EW, row shuffle and DMA out under cluster synchronization | No simultaneous CL SIMD throughput claim. |
| Residency | Local L3 or HBM views held across graph calls | K-local SRAM is populated by each launch. No implicit shared addresses. |
| Application scheduling | Independent N shards and one final wait per active domain | Separate transfer policy for dependent graphs. |

[Admission and shape limits](../../tensor/kl1_flow9/README.md) · [Matched device evidence](packed.md)

## Memory ownership and capacity evidence

| Resource | Evidence | Scope |
| --- | --- | --- |
| HBM | The runtime reported 7.875 GiB per domain. Allocator accounting and readback distinguished the two domains. | Allocator-visible capacity. This measurement leaves the total physical capacity and reservations unspecified. |
| L3 | The runtime reported 16 MiB per domain. Guarded allocations were independently written and read back on each domain, including reuse after retirement while another allocation remained live. | Explicit L3 allocation and access. The controls did not sweep the full reported capacity. |
| CL local memory, LM | A historical no-stack control copied the full 16 KiB interval. The per-core size also appears in SDK documentation. | A verified usable interval in that program. Stack, spills and local operands consume LM in ordinary compiled kernels. |
| CL shared memory, SM | SDK documentation lists 256 KiB per cluster. | Documentation value. A separate experimental alignment fault limited the executable evidence to qualified layouts. |
| SDNN L1D, L1W and L1E | Historical physical readbacks show effective alias periods of 512 KiB, 2 MiB and 256 KiB. | Per-cluster address behavior for the tested engines and access patterns. Per-core access rights and concurrent allocation limits remain unmeasured. |
| SDNN L2DW, L2E and L2R | SDK headers list 128 KiB per cluster for each named space. The tested paths used a 64 KiB input panel and a 16 KiB output tile. | Tested footprints and documented sizes. The L2 input selectors are routing choices, with physical independence and all three capacity boundaries unmeasured. |

The historical SDNN comparison used 14 readbacks with the same baseline, 16 rows and 3,840 meaningful words per row. For L1D, a low-offset write changed 256 expected output words. The write at 512 KiB changed 2,816 words at the front of the same output mapping. For L1W, the write at 2 MiB reproduced the entire readback from the zero-offset write, with all 61,440 meaningful words cleared. For L1E, a write through the last 16 KiB below 256 KiB produced 4,096 direct sign-flip witnesses. Writes at 256 KiB and 272 KiB affected two distinct wrapped intervals. The replay independently recomputes alias periods from these public offsets, lane ranges and counts. [Sanitized L1 observations](public-measurements.json)

## Execution paths used in the study

- **CL movement and SIMD.** Guarded native kernels moved data from global memory through LM and back. The compute controls compared a dependency chain with independent FP32 adds and integer XOR. Host submission and completion time includes the whole kernel launch interval.
- **SDNN matrix path.** The input DMA loads panels from global memory. DS rearranges activations and weights into L1D and L1W. MAC accumulates into L1E. EW, RS and output DMA convert, arrange and return the output through the L2 output spaces.
- **Software-managed L3.** Separate tests placed guarded buffers in HBM and L3. Same-domain native copies used HBM–HBM, HBM–L3, L3–HBM and L3–L3 endpoints. The L3 workspace policy uses measured setup and replay costs from the same graph and device configuration.
- **Cross-domain movement.** Tests exercised HBM to HBM, HBM to L3, L3 to HBM and L3 to L3 through the peer-copy API. Each endpoint was owned for the entire transfer. Each measured direct call had matching driver completion evidence before final validation and release.

On the tested direct path, the driver used the source domain's SSE-DMA engine. A lock serialized requests from the same source at that engine. Two source domains could issue in opposite directions. Experiments with multiple callers per direction measured submission and contention against this arrangement. The same public API also supported a driver-staged EDMA route through host memory. An explicit host relay served as a separate comparison and timed both copies. The data distinguishes all three paths by how each completed transfer was verified. [Transfer observations](public-measurements.json)

The observed external PCIe link was Gen2 ×8. Its encoding implies a 4 GB/s theoretical payload ceiling in each direction before protocol overhead. The verified 128 MiB peer-copy rates exceeded even the 8 GB/s sum of both directional ceilings. Together with the direct completion evidence, this rules out carrying the entire measured payload over that external link. Control still originates on the host. The internal physical routing, transaction mix and instantaneous throughput were outside the measurement scope. [Transfer timings](performance.md#cross-domain-transfers)

## Verification and limits

The private fabric replay covered 15 windows, 110 cases and 303 rounds. It matched 170 output observations to 42 retained, distinct output byte sequences. The public replay checks the accounting, packet alignment, relative clock order, task deltas and per-round direct completion counts in the sanitized data. The original payloads, full driver logs and device identities remain outside this distribution. [Public data](public-measurements.json) · [Replay tool](../../tools/replay_public.py)

The first device trial of a CL prefetch candidate timed out with one issued task and zero completed outputs. Five later cases did not start. Static review located an extra fence on the single-tile path, where the candidate issues no next-tile read. The retained outcomes do not establish the faulting instruction or the cause of the timeout. Both prefetch variants were retired. The synchronous controls remain the basis for the published CL figures. [Counterexample and arithmetic checks](../../tools/replay_public.py)

## Transfer engines and compute addresses

| Operation | Observed result | Runtime consequence |
| --- | --- | --- |
| Same-card SSE GM-to-GM transfer | Independent allocations, matching driver completions and full payloads in both directions for HBM and L3 | Eligible only for a separately granted endpoint pair and proven driver route |
| Local CL copy using 16 KiB in HBM or L3 | One active core, four 4 KiB tiles, full output matched on PD0 | Local positive controls |
| CL on PD0 reading a PD1 L3 source with local output | The same image reported exception bit 27, RBRESP, with SDK status −714. Both domains held distinct sources and matching low-address ranges, including a destination sentinel. | Quarantined. No remote pointer lowering. Remote HBM loads remain unknown. |
| Cross-domain event wait | The inspected XRE compares stream and event owners before queuing | Use an explicit completion handoff. No cross-domain hardware event claim. |

The physical card negotiated PCIe 5 GT/s ×8 during these measurements. The 8b/10b line limit is 4 GB/s in one direction before packet overhead. The verified large transfers exceed even the sum of those two external directions. The recorded source-domain SSE driver branch did not stage the payload in host memory. This excludes an external round trip of the entire payload. It does not measure control traffic or identify the precise internal interconnect.

The direct driver path serializes each source DMA engine. Its completion poll may sleep for 10–1000 microseconds between checks. The measured short-packet penalty includes this software path. There is no counter attributing the entire delay to a particular stage. The inspected historical BKCL build targets AArch64 and cannot be loaded by the tested x86-64 process. That build's ring operations also call the peer API.

Both fault experiments were retired. After recovery, both domains completed the [public reduction](../reproduce-device.md) with the same verified digest. Recovery does not establish a fix.
