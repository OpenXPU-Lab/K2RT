# GGUF low-bit planning contracts

This offline planner describes weight layouts, numerical contracts and per-domain memory for a chain of GGUF projections. It uses the shared Portfolio registry to compare compatible, complete regions. Each caller supplies its own implementations, evidence and prices. Importing the planner does not register providers or access a device.

## Executable Q4_0 integration

Use [mlp35](mlp35.py) and the [native session guide](../../docs/q4-resident.md) for deployment contracts, host verification and measured boundaries. The projection planner described below remains a separate descriptor and evidence interface. The 17-argument ABI belongs to the isolated MLP implementation. It does not widen the ordinary 16-slot binding contract.

## Data contract

A caller reads the GGUF header, checks file bounds and supplies a little-endian [Weight](formats.py) for each tensor. Use the tensor type ID, never a file-wide quantization label. The input is a contiguous matrix with K as the fast dimension. The absolute byte offset includes the GGUF data base. The SHA-256 names the original tensor bytes. No complete dequantized weight image is required.

| Tensor type | Type ID | Values/block | Bytes/block | Values/scale |
|---|---:|---:|---:|---:|
| Q4_0 | 2 | 32 | 18 | 32 |
| Q4_K | 12 | 256 | 144 | 32 |
| IQ3_XXS | 18 | 256 | 98 | 32 |
| IQ3_S | 21 | 256 | 110 | 32 |
| IQ2_XXS | 16 | 256 | 66 | 32 |
| IQ2_XS | 17 | 256 | 74 | 16 |
| IQ2_S | 22 | 256 | 82 | 16 |

IQ3 and IQ2 are descriptor-only. They support tile and capacity inspection and synthetic geometry tests. Their providers cannot carry native entries or reviewed prices. Use `image_sha256=None` when describing a format without an image.

`Provider.tiles(layer, shard)` yields row byte ranges in the source file. For raw residency with `space="resident"`, each range is relative to the start of a tightly packed shard with a potentially shorter row stride. Both preserve the original block bytes. A 64-byte aligned allocation does not align every 98-byte block. K cuts through blocks are rejected. An implementation must handle unaligned blocks and partial tile counts without touching adjacent data.

## Derived weight panels

By default only original compressed blocks occupy HBM. A provider using a derived representation must declare the same [PanelLayout](capacity.py) as the layer. Use a versioned layout name that includes all packing and scale conventions. Each named component has a fixed size per original GGUF block and receives independent allocation alignment per shard. Supply any other overhead separately. This contract predicts storage only. The original file ranges remain readable, but a derived panel cannot use the raw resident stride or reconstruct discarded metadata.

For example, Q4_K source blocks occupy 144 bytes per 256 values. A signed four-bit panel with two separate FP32 coefficients per K32 uses `PanelLayout("q4_k.n32.s4.coeff.f32x2.v1", "Q4_K", (("W", 128), ("C", 64)))`. At K=3584 and N=256 this occupies 688,128 bytes. Set `Layer.keep_raw=True` to also reserve the 516,096 original bytes, for a total of 1,204,224 bytes before scratch. The same source and shard map can share each identical layout across layers, including distinct activation precisions. Keep distinct activation encodings, intermediate workspaces and prices separate. A changed layout or retention policy invalidates previous cost keys.

A reversible Q4_K panel can instead store 128 bytes of signed codes, 32 bytes of half scale and offset codes, and 4 bytes of shifted base factors. This example needs 587,776 bytes at the same shape. Both half factors are multiplied by 1024, so their original binary16 magnitudes must each be at most `0x53ff`. Even one `0x5400` is out of range. Scan the original tensor once, in file order, with [ScaleBounds](scales.py).

```python
from compiler.lowbit.capacity import PanelLayout
from compiler.lowbit.scales import ScaleBounds

panel = PanelLayout(
    "q4_k.n32.s4.s_minus_t.f16.d_dmin.x1024.f16.v1", "Q4_K",
    (("W", 128), ("S", 32), ("D", 4)),
    scale_limits=(0x53ff, 0x53ff), required_scale_subnormals="preserve",
)
bounds = ScaleBounds.scan(weight, chunks)  # original tensor bytes, no GGUF header
```

Pass `panel` to both the layer and provider and `scale_bounds=bounds` to the layer. The scanner checks length and tensor digest and rejects nonfinite scale words. A manually constructed summary requires independent provenance. The bounds follow the order of the stored half fields, independent of the activation domain. If the candidate is ineligible, evaluate another layout with its own budget and quote. A reversible representation still requires separate proof of packing, reconstruction and owner lifetime. Sharing the same W/S/D bytes across M1 and multirow projections does not confer the same arithmetic contract.

A staged encoder and product still need separate binding and completion evidence. The current single-entry descriptor cannot authorize such a chain. Numerical contracts must preserve each required rounding boundary, including any signed dot, row sum and affine correction. An approximate result cannot satisfy an exact request on the basis of matching top-1 outputs.

## Provider boundary

- [Precision and Provider](provider.py) separate dense input/output types, internal activation encoding, product, accumulator, scale, rounding, K partial dtype and reduction order. Use versioned identities including group size, zero handling and any quantization rules. A format tag alone cannot select arithmetic.
- Set the required keyword `scale_subnormals="preserve"` for original binary16 scale semantics. This includes both Q4_K factors. A separate `"flush-signed-zero"` contract is only for explicit comparisons. An implementation must prove its declaration on the target device before any live admission. Test signed zeros, both signs of the smallest and largest subnormal, the first normal and independent scale/minimum perturbations.
- FP32 source magnitudes have an independent [input domain](activation.py). Set `Layer.input_range` to a proven bound or an envelope scanned from the exact offline input and `Provider.activation_domain` to the implementation limit. Unknown bounds prevent FP32 selection. The two unsigned magnitude words exclude the sign bit and zero has a separate flag. For example, `0x2a26fb9c` is normal binary32 but falls below a `0x2b800000` minimum. Preserving half scales cannot widen that domain. A finite predecessor output alone does not establish closure. Revalidate bounds if input contents change.
- A recipe identifies a loader, dot implementation, tile geometry, image digest, required capabilities and grouping of decode, scale and dot. Grouping expresses fusion eligibility. The arithmetic contract controls where scales are actually applied. In particular Q4_K requires the minimum correction as well as the multiplicative scale.
- [Entry and Binding](binding.py) distinguish the original machine code (`Provider.image_sha256`) from the exact upload including any padding (`Provider.upload_sha256`). For reviewed replay and resident comparison, supply both digests and an explicit `Provider.entry`. Omit the entry and upload digest together for geometry simulations only. Both hashes belong to the cost key. Check the two byte sequences with `check_payload` against independently pinned digests. The caller must verify that the upload is an authorized transformation of the original. No padding convention is assumed.
- The owner-local binding uses the **upload** digest, exported symbol, engine, launch PC, cluster/core counts and ordered argument kinds. The launch PC may differ from the ELF symbol address. Each shard PD is its owner here. A resident conflict excludes the offer. Two selected steps with incompatible bindings for the same owner and symbol invalidate the plan. Use distinct exports and independent prices for coexisting variants. A future executor must verify the actual binding in the current owner generation with `check_bound` and apply mixed-engine restrictions. These offline checks neither load images nor validate live handles.
- [Capacity](capacity.py) keeps independent HBM and software-managed L3 budgets per domain. The resident partition must cover every block once. The current layer contract permits one slice per participating domain and one split axis. `paged_kv` counts K, V and metadata separately and rounds up the last page. Model persistent tables, other live tensors and temporary workspace with `Span` half-open intervals. Set `allocation` on multiple spans only when they refer to the same physical allocation on the same PD and tier with equal size and alignment. Names are diagnostic. An explicit allocation counts once across overlapping lifetimes.
- [Planning](planning.py) fixes the weight placement for a workload. `Candidate.placement(work)` reports the ordered shard geometry and dense buffer spans. N partitioning preserves full K on each shard and assembles its outputs in logical N order. K partitioning reserves a full-N partial per shard and transfer storage for each remote partial. Reviewed K replay requires a `KReduction` with the requested reduction rule, partial dtype, destination, and PD order sorted by logical K start. This describes a serial left fold and does not establish equivalence to an unsplit summation. Declare additional scratch for tiles, codes, scales and transport staging. The planner assumes distinct allocations for outputs and transferred buffers.
- `select` uses a [Portfolio Registry](../portfolio.py) and returns descriptions only. Adjacent dense views must agree in type and location. A candidate changing location must include the transport capability and its completion cost. Unsupported graphs fail closed. No CPU tensor fallback is defined.

## Shared resource inventory

Use the same `Budget` for all candidates that compete for the same inventory. `Workload.budget` includes its declared graph state and one resident reservation per exact weight partition and physical layout. A graph provider can use `Budget(pools, spans)` directly when it owns its projection or fork/join schedule. Share a packed weight allocation across segments through a verified allocation identity and keep separately encoded activation workspaces distinct.

```python
from compiler.lowbit.capacity import Budget, Pool, Span

pools = (Pool(0, 1 << 20, 4096), Pool(1, 1 << 20, 4096))
state = (Span("persistent table", 0, "hbm", 2048, 0, 3, 64),)
budget = Budget(pools, state)
usage = budget.footprint(
    Span("packed weights first use", 0, "hbm", 4096, 0, 2, 64, allocation="weights"),
    Span("packed weights second use", 0, "hbm", 4096, 1, 3, 64, allocation="weights"),
    Span("product work", 0, "l3", 512, 1, 2, 64),
)
```

The ordered `usage` tuple goes in `Offer.peak` and `budget.limits` goes in `Limits.budget`. Both use `(HBM, L3)` for each PD in the declared pool order. These are logical byte counts. Allocator success and the safety of any alias require independent evidence.

## Cost and admission

The cost key binds the program, original block layouts and hashes, shape, device environment, capabilities, residency, scratch, communication, numerical rules and implementation. Use an independently established hardware identity including SDK and driver build. Pool byte limits filter comparable choices without changing the measured operation. Keep batch size in M. The request count amortizes one-time setup for serial repetitions only.

A Quote covers the entire region, including activation preparation, conversions, transport, dispatch and completion. Use separate setup time for nonrecurring work. Synthetic quotes are accepted only in simulation. Reviewed replay requires an externally approved digest of every complete quote including its receipt. This interface does not verify the underlying evidence or authorize a device. No reviewed prices ship here. Future integration requires independent artifact checks, full numerical and guard readback, physical execution and lifetime evidence, and same-contract full-graph comparisons.

## Upstream design review

Reviewed llama.cpp at [792fcf4](https://github.com/ggml-org/llama.cpp/tree/792fcf4e7501972b595d3aeeb85153f9926f6aef). No CUDA implementation or table data is vendored.

1. The [MMQ dispatcher](https://github.com/ggml-org/llama.cpp/blob/792fcf4e7501972b595d3aeeb85153f9926f6aef/ggml/src/ggml-cuda/mmq.cu#L38-L68) chooses a specialization by weight type. The [function selection](https://github.com/ggml-org/llama.cpp/blob/792fcf4e7501972b595d3aeeb85153f9926f6aef/ggml/src/ggml-cuda/mmq.cuh#L851-L862) pairs separate IQ3 loaders with a common Q8 dot implementation and write-back. That design motivates separate loader and dot identities. Neither a CUDA instruction nor a particular activation format is required on KL1.
2. The [IQ3 tile loaders](https://github.com/ggml-org/llama.cpp/blob/792fcf4e7501972b595d3aeeb85153f9926f6aef/ggml/src/ggml-cuda/mmq-load-tiles.cuh#L1339-L1472) reconstruct signed grid values within a tile. XXS uses 8-bit grid indices, a sign codebook and a factor of (2s+1)/4 times the base scale. S uses 9-bit indices, direct signs and (2s+1) times the base scale. Eight K32 groups share a K256 block. Applying a single scale after a K256 sum would generally change the result.
3. The [IQ3_XXS vector dot](https://github.com/ggml-org/llama.cpp/blob/792fcf4e7501972b595d3aeeb85153f9926f6aef/ggml/src/ggml-cuda/vecdotq.cuh#L1235-L1268) uses integer division at a different point from MMQ. For a group sum of 570, scale nibble zero and unit base scales, the arithmetic gives 142 versus 142.5. This is an arithmetic counterexample, not a device benchmark. Require separate rounding identities unless equivalence has been established.

## Offline regression

From the K2RT root, run the following using Python 3.10 or newer.

```sh
python -B -m unittest discover -s compiler/lowbit -t .
python -B -m unittest compiler.test_portfolio
```

[Planning tests](test_planning.py) include a synthetic seven-matrix chain. Each matrix is 4096 × 4096, M is 8, and N is evenly split over two domains. With 8,193 KV positions in 128-token pages, 512 bytes each for K and V per position per domain, 16 metadata bytes per page and 64-byte alignment, the calculated per-domain reservation is 23,527,424 bytes of weights and 8,523,840 bytes of KV. Including dense I/O and staging, HBM peaks are 32,182,336 and 32,149,568 bytes, with 4,096 bytes of L3 scratch each. These are sizing examples under the stated assumptions. No model or physical device was run.

## Native96 callback planning

Use [native96](native96.py) with the existing compiler and an independently
verified checkout. Compare the deployment manifest to `fingerprint()` when
admitting an immutable process. Pass the approved digest to `Bindings`.
Never approve the live inventory solely because it can be read.

```python
from compiler.lowbit import native96
from compiler import kl1_iq_program, kl1_top8

compiler_inputs = native96.Bindings(approved_source_digest)
inputs = compiler_inputs.inputs(work=native96.workload(comparison),
                                comparison=comparison, **owner_fields)
program = kl1_iq_program.compile_block(**inputs)
```

The parent authenticates the comparison, owner fields, registration and
slices. The same input map works with callback preflight. An absent program
retains the original path before claim. A borrowed arena has no isolated
review request. For offline ranking import `iq` from `search` and call
`kl1_top8.prioritize(iq, requests, evidence, spent)`
only with complete callback evidence for that cohort. Stream equivalence
does not transfer a permit, an expert measurement or a deployment decision.
This emitter still accepts IQ2_S to IQ2_S, IQ2_S to IQ3_XXS and IQ3_XXS to
IQ3_XXS. IQ3_S has separate arithmetic and admission checks.

## Native17 prefill partitions

[iq_prefill](iq_prefill.py) preserves the original Native17 ticket arithmetic.
`plan(rows, minimum)` considers adjacent 16-row intervals of one complete
Top8 callback, with natural 32-row groups and a tail. Input is a sequence of
1 to 4096 rows with eight distinct IDs in 0 through 255 per row. The result
is a logical partition for host replay. The peak and launch formulas apply
to that original implementation only. Supply `tuple((t.first, t.rows) for t
in tickets)` to the gathered host batch while retaining the original slot
order. Recheck real weight inventory and capacity in the runtime. No
runtime scheduler, backend priority, price or device permit is installed.

## Single-expert IQ streams

[The Native17 chain](iq_chain.py) validates three tensor ranges, extracts
complete M4 and M8 runs from the original row and rank order, and returns
every unclaimed slot to the parent. Its command stream covers the two
projections with the original SwiGLU stage between them. The parent owns
all 19 guarded views and authenticates the model slices, code and setup.

The offline adapter `search.iq_receipts.accept` uses the original chain
verifier for the precision and paired envelopes. Supply a separately
approved source identity and authenticated index. Only a complete pair
with an independent hardware witness table can pass `project`. Feed its
comparison and `native96.workload(comparison)` to the existing
`compiler.kl1_iq.compile_region` with a lowering callback that invokes
`iq_chain.emit_chain`. This emits typed commands only. The original owner
must still validate, claim, execute and drain. Single-expert eligibility
is insufficient for a whole Top8 callback.
