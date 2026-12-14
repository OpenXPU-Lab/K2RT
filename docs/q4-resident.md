# Q4_0 resident execution and mixed graphs

This is an opt-in source integration for KL1. The public host suite runs offline.
It includes no device image, vendor library, weights, hardware grant or preapproved
end-to-end price. The controller that owns a device window must supply these
independently.

## Execution boundaries

| Region | Implementation | Evidence boundary |
|---|---|---|
| M1, H3584, I18944 gated MLP | ACT37 at both widths, original N64 and Sum, FP32 SiLU × Up, 1D N64d for Down | [13-launch reference](../tensor/kl1_hpc_mlp32/pairs.json) on each PD separately |
| Same Gate + Up, K3584 | Original max/main/residual or ACT37, one encoding for both projections | [Matched seven-launch subgraph](../tensor/kl1_hpc_mlp32/gu34.json) |
| Original Gate + Up followed by extended Down | `community` encoder contract, opt-in | Host integration. Requires new full-chain device acceptance |
| Single-domain W8A16 | [XDNN owner binding](../compiler/platform/w8_binding22.py) | Whole FP16 activation group, no host correction in this graph adapter |
| M28 / grouped M1 / attention | [NativeRegion](../compiler/platform/mixed35.py) | Existing prepared device views and admitted images, explicit owner checks |
| Q4_K / IQ3 / IQ2 | [Typed layouts and planning](../compiler/lowbit/README.md) | No executable provider added for these formats. IQ entries are descriptor-only |

The shape restriction belongs to this particular implementation. Applications
provide typed operators and tensors. The shared registry has no model identity.
The MLP runs on one PD. The split plan in the research package does not enable
two simultaneously executing domains.

## What was measured

All figures below are medians in microseconds with resident weights on synthetic
inputs, from graph submission to completion. Each PD used four measured pairs in
both orders combined. Guard downloads and staging were outside that interval.

| Comparison | PD0 | PD1 |
|---|---:|---:|
| Complete ACT37 graph, nine waits | 4016.7145 | 4002.9050 |
| Same graph, one wait | 3720.7945 | 3709.2965 |
| Gate + Up only, original encoder | 1956.9575 | 1956.6705 |
| Gate + Up only, ACT37 | 1971.1635 | 1962.6195 |

Original encoding won seven of eight subgraph pairs. One order on PD1 slightly
favored ACT37. The upstream layout API rejects K18944. Its 288-word peak array
cannot safely hold 296 peaks rounded to 304. No unmodified upstream full-MLP
time exists for this comparison. See the [upstream audit](../tensor/kl1_hpc_mlp32/UPSTREAM.md).
The new host cycle uploads 28,800 bytes and downloads 14,464 bytes per request,
including output poisoning and status checks. It has a separate cost identity.
Do not add component medians to price it or extrapolate token rates.

## Build and admission

Use Linux x86-64, Python 3.10+, the [host dependencies](../requirements-host.txt)
and the [native backend prerequisites](../backends/kl1/v04/README.md). From
the checkout, stage a distinct ABI in a new directory outside the source tree.
Use your licensed XRE headers and shared object and a compatible Rust owner.

```sh
python3 -B -m backends.kl1.v04.stage_mlp35 "$STAGE"
sh "$STAGE/src/backends/kl1/v04/build.sh" "$XRE_INCLUDE" "$XRE_ELF" "$OWNER_SO" "$STAGE/lib"
python3 -B -m unittest discover -s compiler/lowbit -t .
python3 -B -m unittest backends.kl1.v04.test_stage_mlp35 runtime.test_q4_mlp35 compiler.platform.test_mixed35
```

The ordinary 16-argument ABI stays unchanged. The isolated build has a
17-argument, 600-byte graph command, a versioned ABI marker and an allocation
aperture probe. The staged tree supplies the C build. Use the public checkout
as Python import root. Never point ordinary v04 workers at this sidecar.
Use a clean loader environment. Before opening the owner, the session checks
the three supplied file hashes, mapped file identities and selected symbols.
In an approved worker only, set `K2RT_V04_ENABLE_SDNN`,
`K2RT_V04_RESIDENT_IMAGES` and `K2RT_V04_MIXED_ENGINES` to `1`.

Build or obtain the exact independently admitted payloads from the pinned
[community source](../tensor/kl1_hpc_mlp32/UPSTREAM.md),
[ACT37](../tensor/kl1_hpc_w13_act37/build.sh), [1D wrapper](../tensor/kl1_hpc_mlp32/oned.xpu)
and [SiLU](../tensor/kl1_hpc_silu_f32/build.sh). `runtime.q4_mlp35.program(pd,
gate_encoder=...).images` gives the required role names, loader lengths, SHA-256,
symbols, engines, entry offsets and launch geometry. Supply the exact upload
bytes including padding. A new binary needs separate admission. This package
does not compile or upload arbitrary images on demand.

## Framework entry

The following is the integration boundary inside a trusted application worker.
`weights` is an ordered tuple of three [Weight](../compiler/lowbit/formats.py)
descriptors for Gate, Up and Down. Each source buffer starts at file offset zero
or uses a descriptor rebased to its tensor window. The SHA covers exactly that
tensor. The packer reads 32 rows per tile, permutes signed nibbles and keeps
the original binary16 scale words. W/S total 114,573,312 bytes. The 24 guarded
data buffers total 140,487,680 bytes. The planner conservatively reserves
205,520,896 bytes including allocation rounding and the code pool. The sampled
peak of the previous complete graph was 143,654,912 bytes. This implementation
requests no L3. Account for other users of each tier, KV pages and transfer
staging in `Budget.state`.

```python
from compiler.lowbit import mlp35
from compiler.portfolio import Limits, digest

def serve(weights, sources, budget, hardware, capabilities, stack, images,
          grant, lookup, admission, validate, resident_key, inputs, request_count):
    spec = mlp35.MLP(weights)
    candidate = spec.prepare(sources, grant=grant, images=images,
                             gate_encoder="act37", **stack)
    limits = Limits(hardware, capabilities, frozenset((digest(spec.op),)),
                    budget.limits, request_count)
    program = mlp35.select(spec, (candidate,), limits, budget,
                           resident_key=resident_key, lookup=lookup)
    step, = program.steps
    offer, = program.plan.offers
    if admission(program.workload, offer, step) is not True:
        raise ValueError("unadmitted MLP")
    with step.binding as session:
        session.verify_storage()
        for row in inputs:
            result, audit = program.execute({"x": row}, admission=admission, validate=validate)
            yield result["y"], audit
        session.verify_storage()
```

Consume or close the generator in the same owning thread. The caller retains
the exclusive grant until worker retirement and health verification, including
on failure. A retained session needs controller intervention. Do not continue
on another provider after a failed dispatch.

- `stack` supplies native_path/native_sha256, owner_path/owner_sha256 and
  xre_path/xre_sha256. `grant` supplies pd, ordinal, generation, pci and model
  from the live controller. A Python dictionary alone does not authorize access.
- `sources` maps g, u and d to the corresponding byte buffers. FP32 host rows
  are little-endian bytes. Never substitute FP16 or a per-shard activation scale.
- Supply measured capabilities including kl1.cl, kl1.sdnn, mlp35.sd17 and the
  relevant pd0 or pd1. To compare both encoders, explicitly allow both
  `CONTRACT` and `COMMUNITY_CONTRACT` from runtime.q4_mlp35 on the same MLP
  descriptor, prepare each with its own images, and pass both candidates.
  Only the selected session opens. The pricing key includes the selected
  hardware, resident set, stack, operator, weight identities, command stream,
  fences, cycle I/O and numerical contract.
- `lookup(scope)` returns a verified [Cost](../compiler/platform/mixed22.py)
  or None. Setup accounts for cold packing, registration and upload. Each
  trial measures disjoint execution, conversion, communication and synchronization
  costs, or the single inclusive end-to-end interval. Keep the hardware and
  activation distribution in the externally reviewed profile. Include the
  caller's real request count. A missing price produces no route.
- A separate calibration controller can use `sample_request` with a known
  same-contract output SHA. It checks immutable storage and guards outside
  timing. Retain complete readbacks, status, driver counters and reverse-order
  trials before admitting a price. An interval alone cannot admit a provider.
- `admission` verifies the chosen workload, receipt, actual stack, owner and
  live scope. `validate` checks every logical tensor, storage and physical
  value at each frontier. Both callbacks must return True. Production controllers
  must also enforce external locks, quotas, generation tracking, fault handling
  and clean retirement. No automatic retry or CPU tensor fallback is provided.

## Multi-provider applications

Use [mixed35.Graph](../compiler/platform/mixed35.py) with named inputs, ordered
nodes and output names. For graphs containing Q4, use `mlp35.resident_graph`
and list every co-resident Q4 provider. This mode sums their arenas. Reserve
other owners, KV and transfer staging separately. `Provider.register` binds
a scoped price to a Q4 node. Use `register_w8`, `register_native`,
`register_attention` and `register_native_host_transfer` for other regions.
M28 and M1 require owner attestation of both packed weight planes.
Attention requires live prefix verification. Device placements include an
owner and a physical pool. Different addresses require explicit movement.
Host management does not count as CPU tensor work. Layout and precision changes
require distinct measured operations. No implicit FP32 to FP16 bridge is
offered. Mixed branches can remain at different precisions.

The planner minimizes setup plus upper-median service time times requests across
compatible frontiers. Execution is synchronous at region boundaries. There is no
claim of concurrent mixed-engine scheduling. The [offline integration test](../compiler/lowbit/test_mlp35.py)
exercises W8 and Q4 branches with host doubles. A real mixed graph and the
hybrid full MLP still require dedicated device windows.
