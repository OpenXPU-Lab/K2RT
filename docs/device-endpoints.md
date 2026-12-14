# Device endpoints and measured routes

[中文](device-endpoints.zh-CN.md) · [Existing Q4 and mixed adapters](q4-resident.md)

## What can run

The host compiler selects and executes synchronous regions. An admitted implementation
can consume its predecessor's live endpoint on the same PD without copying. This is a
host-side contract. It does not establish K200 throughput, hardware overlap, dynamic
migration or a general zero-copy path for every provider.

| Interface | Boundary and evidence |
|---|---|
| [Graph](../compiler/platform/mixed35.py) with an EndpointLease | Selects priced regions and transfers. Runs a preflight on the selected route before the first submission. |
| [Native IO](../compiler/platform/native_io36.py) | Uses the existing Native upload/download ABI for HBM. Requires matching Linux native, owner and XRE mappings and real byte counters. |
| [Explicit transfers](../compiler/platform/resident36.py) | H2D, D2H, local D2D and cross-PD D2D. The caller supplies an admitted service and a completion fence. No implicit host relay. |
| Prepared native regions | A matching physical view, one owner/session/PD, no embedded copies or diagnostic readbacks. Legacy M28/M1 validation downloads remain on the original route. |
| Q4_0 and W8A16 | Existing host-facing boundaries remain FP32 and FP16 respectively. Explicit movement and any required conversion must be priced separately between regions. |
| W4-Gg, IQ3, IQ2 | Descriptions only. No device offer or default tariff. |

## Wiring a provider

1. Register all existing physical allocations on a single-threaded
   [EndpointLease](../runtime/endpoints36.py). The owner attests the live session,
   allocation handle, generation, capacity and access. Use one canonical identity per
   physical allocation. Import initialized data only after the owner verifies it.
2. Give Graph the lease, a resident-state digest, ordered pool indices per PD
   (HBM, then L3) and the full reservation. The Q4 helper `resident_graph` adds the
   registered device allocations to the budget's existing KV and other state. Freeze
   the inventory before construction. Include persistent native code and non-endpoint
   scratch in the budget. A changed inventory requires rebuilding the graph.
3. Describe each device frontier with `EndpointStorage` and a fixed `EndpointSlot`.
   Use the same named slot for direct handoff. Matching dtypes alone cannot link
   independent owners. Each invocation obtains a fresh write ticket.
4. Use `graph.endpoint_scope(..., slots=(inputs, outputs))` to bind an exact price.
   Stable geometry includes pool, offset, extent, capacity, backing aliases, shape
   and layout. Physical handles and content versions are verified at execution.
   Register a device-only callback with `register_endpoint_region` or one explicitly
   priced movement with `register_endpoint_transfer`. A transfer preserves layout.
   A cast or repack requires its own admitted computation.
5. Compile the route and check the external evidence in `Program.execute`'s admission
   callback. A digest identifies a record. The controller must verify its provenance.
   A region gets named reads and writes, returns a proof digest, and must pass its
   synchronous fence. A transfer reports exact direction, byte counters and proof.
   A D2D report with host traffic fails. Providers must report actual traffic.
6. The lease prevents aliasing and holds uncertain executions. Confirm drain before
   recovery. Writes remain invalid, and unverified inputs must be re-established.
   Never release a borrowed physical allocation twice. A failed release requires
   independent release confirmation. Diagnostic device snapshots are excluded from
   priced routes.

## Shapes, prices and derived weights

[MLP.describe](../compiler/lowbit/mlp35.py) keys M=1,4,8,16,32 separately. Only M1
can prepare or run the existing H3584 I18944 path. The [measurement record](../compiler/lowbit/cost36.py)
includes the ordered weight identities, group size, representation, arithmetic and
activation scope, engines, PDs, placement, hardware, implementation, pool limits,
resident set and exact graph scope. `select(..., lookup_price=...)` accepts matching
whole-request trials. Cold routes additionally require measured setup. Prepared
routes exclude setup. Legacy scoped prices remain available on the old interface.

Use component intervals for reads of weights and scales, activation encoding,
DS reordering, SDNN MAC, EW scale restoration, RS, partial writes/reads, CL Sum,
launch, waits, movement, gathering, preprocessing and upload. A fused interval can
carry multiple labels. The planner scores outer wall time and amortizes setup once.
Overlapping observations are never added twice. Unobserved costs remain unknown.
A W8 bandwidth number cannot price a W4 request.

[DerivedPanel](../compiler/lowbit/w4gg.py) binds the quantizer digest, original dense
or GGUF source, group size, scale type, layout, arithmetic and ordered partition.
It cannot be used as a GGUF type. The G128 B example uses signed N32 groups, two
full-row A8 planes and a separately rounded FP32 sum of the scaled integer dots
before multiplying by the group scale. The proposed final reduction starts at
positive zero in increasing group order. At M1 K256 N512 the codes and scales
require 65,536 and 2,048 bytes. Q, parameters and partials require another 4,608,
64 and 4,096 bytes. This excludes guards, code, final output and original input.
These are byte counts only. No G128 reduction, execution or speed is certified.

## Host checks

```sh
python3 -B -m unittest runtime.test_endpoints36 compiler.platform.test_resident36 compiler.platform.test_native_io36
python3 -B -m unittest discover -s compiler/lowbit -t .
```

The [route test](../compiler/platform/test_native_io36.py) exercises the Native
host ABI with a host fixture, including a cost crossover between two resident
regions and a competing whole region. The [transfer tests](../compiler/platform/test_resident36.py)
exercise all four movement types. Synthetic times are restricted to tests.
