# MAIN46 native deployment selector

The selector emits one observed deployment composition for the existing
public Strata orchestrator. It uses the existing routed layer set, row ABI,
Q6_K head, GDN commands and image bindings. Device allocation and submission
remain in the existing owner.

- auto uses the published rollback when the request and owner budgets fit.
  It selects the existing CPU arm when rollback is unavailable or exceeds
  its row, HBM or program limit, and when native numerical admission or strict retrieval qualification is unavailable.
- joint-auto ranks the paired GDN and GDN-cache recipes only for the reviewed
  two-request fixture. It requires equal prompt counts and sample hashes,
  then compares complete request wall time. All other prices are reported as
  observations of their named fixtures.
- An explicit recipe selects one existing composition. Arbitrary flags,
  per-layer image substitutions, unlisted wide QSA, standalone normal10 and multirow HC do not
  enter this deployment policy. Strict retrieval remains unqualified.

## Input and deployment

The input JSON has three fields. recipe is auto, cpu, joint-auto or an exact
recipe identifier in native_schedule_policy.py. request contains rows,
visible_keys, physical_slots, strict_retrieval, workload and
native_numeric_admitted. Use workload unspecified for general requests.
paired-short-fixture means only the published two-case GDN-cache comparison.

inventories maps each candidate identifier to an admitted build and resource
record. Give per-PD two-element arrays loaded_slots, free_slots, usable_hbm
and resident_hbm. free_slots is usable program capacity for this deployment
before its bindings. usable_hbm is available after other reservations.
The selector compares both the measured HBM floor and the deployment
reservation and uses the larger requirement. An inventory also carries
admitted and SHA-256 engine (libllama.so.1), cpu_backend, provider,
native_runtime, provider_config, model_receipt and typed_plan. A recurrent
recipe requires the exact typed native/gdn/images.json digest. A reviewed
owner supplies the provenance and numeric admission. The selector does
not attest those claims.

Use an isolated copy of baseB plus publishB. From its repository root run:

    sel=examples/main46/native/selector
    python3 -B "$sel/selector_env.py" REQUEST.json > selected.json
    python3 -B "$sel/selector_env.py" --install examples/main42/strata/local41.py
    bash "$sel/test.sh"

The first two commands only generate files. For an authorized window, pass
K2RT46_SELECTOR=/absolute/path/selected.json to the existing controller with
the emitted engine_arm, layer CSV and rowwise option. It keeps the usual engine
profile, provider model.path and weights receipt. The hook rehashes the
engine, CPU backend, provider, Native17, model.path and weight receipt, and
injects only the selected flags. CPU uses the existing CPU arm. Make any
composition change before opening the owner. Retire failed stateful work
without retry in the same generation.

## Scope and tests

QSA is admitted only for an observed tuple of query rows, visible keys and
physical slots. Its owner remains PD0. Indexing, cache management and HC POST
remain CPU operations. The emitted 40-layer table separates recurrent,
routed, shared, HC and attention scopes. The selector reuses residency.Stage
for the fenced GDN serial memory envelope. The actual owner retains its
three typed arenas, state generations, physical aperture and numeric checks.

test.sh compiles the actual typed GDN layout under UBSan and compares its
layer, arena and region extents with the public deploy metadata. Python
checks budgets, physical KV and numeric restrictions, paired full-request
selection, denial of unpublished compositions and launch identity checks.
This suite opens no device. It does not provide performance or quality
evidence beyond the pinned historical ledger.

## Extended explicit profiles

Use ordered-512 or lane-512 only for an independently admitted provider.
These options require an observed query width, physical cache size and
visible peak triple. They select the retained QSA tile ABI. The latter uses
43 and 41 registrations. It requires the digest of lane302.json in place
of the original images.json. Regenerate it from the final compiled source
table with python -IB inspect_lane.py path/to/gdn46_data.inc and compare
the bytes with the committed JSON using LF endings. Layer 8 and layer 17
keep the eight-lane reduction, and the plan returns each layer's exact
kernel sequence and offsets. The 512 samples diverged at token six across
these two implementations. Neither is auto-selected. Exceeding the sealed
shape or changing the table requires new admission.

The explicit lane-batch-512 profile uses the separately tested GDN batch
cache overlay. Admission still requires the same lane table, program counts
and exact QSA geometry. All runtime objects must come from the approved
batch-capable build. The comparison applies only to the fixed 512 prompt.
