# Host binding for IQ expert graph results

This host interface connects an expert nomination to a parent-owned graph result in [K2RT](https://github.com/OpenXPU-Lab/K2RT).
It contains no scheduler, model, weights, device implementation, target controller or private frontend. Nothing here grants execution permission. A component nomination does not grant a whole callback a price or a hardware qualification.

## Reproduce

Run from a K2RT checkout containing the public MAIN58 natural IQ replay and the IQ58 Registry. Either overlay the two directories on the checkout or invoke the script by its path in an extracted archive.

    sh native/kl1/iq59/test.sh "$PWD"

For a separate checkout use the path to the extracted test.sh followed by the absolute path of the checkout. Requirements are a POSIX shell, Python 3.10+ with the standard library, and a C++17 compiler. Only the small host test is compiled. No SDK, container or accelerator is required. The tests are sequential. The reference run used one CPU and a 384 MiB memory cap.

## Data flow and trust boundary

1. A trusted caller authenticates the existing resident component comparison and a separate parent registration. This registration must commit to the model, all three tensor identities and immutable spans, layout, operator policy, owner and backend. Protected layers come from the existing graph owner. Include the entire original layer set. Do not infer rights from a layer number or routing fingerprint.
2. compiler.kl1_iq_lease.lower uses the existing compile_region, place and Plan.invoke. It only lowers an M4 expert w4 nomination for a callback. The caller supplies an independently approved set of host keys. Its only output is a descriptor or a miss. The public test constructs its own synthetic host policy for three formats. It checks an unpriced group proposal separately with kl1_iq_group. No timing is transferred to the synthetic callback.
3. The 96-byte descriptor consists of eight little-endian uint64 fields (layer, callback rows, expert count, GU type, Down type, generation, reservation, incremental bytes), then the 32-byte commitment to the parent, workload, study, math contract, plan and recipe. This digest is a lookup key. The authenticated catalog must supply a separate expected descriptor. Never trust two copies from the requester. Accounting excludes the parent's reserved prefix. The exact reservation still has to fit the IQ58 Registry plan for the live IDs.
4. Binding::open checks that catalog entry against the current lease and authenticated views. The parent supplies serialized live, hold and drop callbacks. The table and weights must be immutable until all references and pending execution have drained. Change the generation when any weight, topology, backend, numerical policy or protected set changes. Never reuse generations. Drop only releases a reference. Actual resource destruction belongs to the owner after a fence.
5. Keep an Attachment in the existing graph result. Require reusable in addition to the original graph predicate. Supply the current binding object, descriptor, token and actual weight views. During a rebuild call reset_after_drain after synchronization, then attach after the original protected branch and before constructing CPU experts. False preserves the original graph. True constructs one node using only activation, IDs and coefficients. A partial construction failure stops that graph. The parent validates its own plain operator contract before calling attach. Restrict this route to unscaled, unclamped, post-weighted normalized Top8 SwiGLU with no adapter, cache, training, transform or precision override. Unknown shapes and policies retain the original implementation.
6. On evaluation the existing Registry checks the entire callback and all active slices. Its blocks keep the original contiguous row ranges. The supplied host provider must preserve row and slot order, scatter expert results before reduction and apply the original coefficients and fold order. The provider returns zero on success, one only for a guaranteed pre-submit rejection and any other value for a terminal error. The CPU callback is lazy and must use independent scratch. No late retry, partial output publication or use after invalidation is permitted. Stop requires a fresh binding. Do not attempt asynchronous dispatch through the synchronous host API.

## Evidence and limits

The public test drives the actual compiler and IQ58 host Registry. It verifies M4 policy selection, synthetic M5 registrations, cache lifetime, pointer swaps, reversal of natural slots, protection, lazy fallback, poisoned bindings and cold reconstruction. Order markers are synthetic. They do not verify numerical equivalence, real frontend integration or accelerator performance. Host-only reformulation of the MAIN59B/C attachment and lease logic keeps graph construction and CPU evaluation as caller callbacks. This package does not patch process_ubatch or include any private frontend source.

## Provenance and licensing

### Failure tests

The serialized callback test covers nested entry, retirement during an offer or a CPU fallback, revocation, thrown or unknown status, an incomplete output and a failed fallback. All eight checks require the prior output to survive unchanged. A failed binding stays closed. The [two-slot handoff](handoff/README.md) separately tests draining the outgoing result when the graph switches output slots.

### Source

New code is original K2RT host integration under Apache-2.0. Keep the project's root LICENSE, NOTICE and THIRD_PARTY_NOTICES.md. The registration logic uses the project's native/kl1/iq58/iq_route.hpp directly. Public component evidence, its provenance and verification remain under examples/main58/natural_iq and examples/main57/iq. No external library code, private data or third-party assets are bundled.

Reference input file identities (SHA-256) for the tested checkout are listed below. Dependencies are read from the checkout. The public replay also verifies its own upstream evidence pins.

    20018a60b43c72e657604da649f47b255209ce7d60b64c1a6f8fd5c3e6f092f8  native/kl1/iq58/iq_route.hpp
    a96fda41ffb0c3764b574ec0b27f13c4c5c980a220e93c645acc24ad6acfbbfe  compiler/kl1_iq.py
    9663b58ac8e2de538202d019afeb97b86e107d18b68ceeb4137c5b528b0ff966  compiler/kl1_iq_group.py
    f9b8b2d090f1e95ce74cdb02ebf87f61b70fc14201e216f593f54b4ca99bfc6e  compiler/kl1_resident.py
    4eafcf9301ad6ab4257c2cd84d370486ab1de08e74499367eff66bfed81cceb4  compiler/portfolio.py
    a8741081b926f33ecd8df324ab743cbc15c51207d50b90e08e7e921508434619  examples/main58/natural_iq/replay_natural.py
