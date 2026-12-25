# Native17 resident provider

This is the original 17-layer IQ3_S WSD session with its M1, multirow
and Q6_K head entry points. No process, runtime or scheduler is added.
The owner validates all Top8 routes, uses up to eight contiguous rows per
batch, groups four hits on an expert, verifies each batch and commits the
output only after the final success. Caller input buffers stay immutable
until return. Close the session on failure. See [rows46.h](rows46.h).

[plan.inc](plan.inc) and the Q6_K head constants in [owner.inc](owner.inc)
belong to the original model. Asset names and layouts are part of the ABI.
Do not use a new model, mixed layer, different image, native M32 policy
or Native96 program with this plan. The separate IQ2_S and IQ3_XXS
support files needed by the translation units add no layer to the plan.

See the [independent rebuild guide](REBUILD.md) for the source inputs,
retained assets and exact preflight commands.

## Build in an authorized Linux checkout

With an authorized Q414 library, run
`python3 -IB backends/kl1/v04/abi17.py --headers "$D/q414-source"`
from the public root. This creates the three checked headers used by
the [standalone link](REBUILD.md#link-only-with-a-retained-q414-library).
The original staged Q414 tree also satisfies that interface.
Use a verified PIC archive of the common native weight packers including
WSD. The archive contract is the one in
[the shared build](../../build.sh). Its [packer inputs](../../packers/README.md)
are all under native/kl1. Do not also compile wsd43.cpp into this library.
Retain the original contraction, rounding, and layout requirements for the
archive. The public v04 header cannot stand in for Q414.

Running `bash build.sh Q414_SOURCE PIC_WEIGHT_ARCHIVE NEW_OUTPUT` checks
the ABI headers, the C interface and the original process-local mock owner
at O0 and O3 with UBSan. It uses no SDK session, images or model.
Appending `NATIVE17_SO M4_IMAGES` also checks provider symbols, stages
the four original image loaders and links libk2rt46.so. The host tests
cover both domains and a failing second batch. They do not test real
weights, driver compatibility, hardware performance or model quality.
A rebuild requires fresh build and asset identities before use. The
original controller retains all deployment and execution decisions.

## Source lineage

The frozen inputs at 10c47a73 are the shared main41 adapters, main43
routing and WSD, main45 owner and main46 row ABI. The resident, dispatch,
moe45, owner and Q6 units include the original stage and integrate
transformations. The build consumes these sources directly. Preserve
the repository license, [third-party notices](../../../../THIRD_PARTY_NOTICES.md),
ggml license and
W13 notice.

Keep the [source attribution and component notices](../THIRD_PARTY_NOTICES.md)
with this code.

