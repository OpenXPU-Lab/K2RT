## Gathered IQ host replay

From the repository root, run
`python -B -m unittest runtime.moe.test_iq_gather compiler.test_kl1_iq_mixed`.

The caller supplies immutable inputs and already selected intervals. The tests
use MAIN56 plan56 directly. Cache lifetime is one synchronous replay, one
weight generation and layer. An expert is retained only across adjacent
windows that both use it. Capacity counts the bytes of active weight pairs,
excluding Python objects, provider scratch and activations. No device
allocation or performance inference follows from these counts.

Providers must validate quantizer-specific domains, arithmetic, model and
weight identities independently. The host checks weight digests, finite
FP32 spans, complete tagged results and original rank order. It cannot
authenticate results returned with false tags. The included synthetic
provider tests data movement and ordering only. It never loads a GGUF.
Proposal keys follow the four-field search interface with deploy disabled.
No installed path is changed. To withdraw, omit this standalone module.

With resident_n32, inventory hashes refer to the original raw matrix
bytes. The backing store is caller-owned. A private N32 copy of each side
is created on a miss, and staging must cover one extra matrix during
conversion. Already expanded WSD is rejected for this path. A host
provider with shared-q8-k-292 receives Q8_K instead of FP32. The caller
supplies the original encoder, whose output is checked for extent,
finite scales, signed code range and 16-value sums. GU reuses the same
immutable encoding at all eight ranks. Down encodes H separately for
every slot. FP32 outputs remain in rank order.

## Bounded residency over a longer caller interval

`runtime.moe.iq_resident.Resident` is an optional synchronous host owner.
Keep one instance on its creating thread. Supply the same immutable Binding
and Batch objects and providers as replay. Each caller interval may span
up to the existing 4096-row batch limit. Project still receives only
the original group widths. Supply at least one complete weight pair.

    bank = Resident()
    candidate = bank.proposal(binding, batch)
    result = bank.replay(binding, batch, fetch, project, combine, encode=encoder)
    bank.clear()

The original jobs are grouped by expert. Current hits run first. Remaining
IDs load in ascending order with least-recently-used eviction. Each group
runs GU including SwiGLU and Down before releasing the borrowed bytes.
The final combine sees eight original ranks. Each provider call must be
synchronous and must release all weight references on return. Providers
must preserve arithmetic independent of job order and group size.
The owner retains previous pairs, even when inactive, until eviction or
clear. Prefix and input may change. Clear before switching generation,
model, layer, artifact, hardware, shape, capacity or representation.
Conflicting pins on the same generation are rejected, including evicted
experts. A provider exception drains installed pairs and propagates.
Invalid preflight leaves the previous cache intact. No automatic retry.

Peak counts installed pair payloads only, including prior pairs. Budget
backing storage, N32 conversion staging, intermediate rows, outputs and
provider scratch separately. Retaining all Down results for an interval
alone takes M x 8 x hidden x 4 bytes. These are host accounting units.
No assumption about device memory capacity follows.

Pass the same `resident=bank` to compiler.kl1_iq_review operation, nominate
and review to include initial LRU order and installed content in the
review. Cold and warm receipts are distinct. Recheck the registered state
at execution time. No offer or authority is created by replay.

## Packed IQ host projection

`HostProjection(binding, library, grids).replay(batch, fetch, cache=None)`
in [iq_host.py](iq_host.py) is the synchronous arithmetic used by the
original CPU comparison. Supply an
independently verified, already loaded test library exporting iq5_host_v2
and the original immutable grid bytes keyed by block size 82, 98 or 110.
The caller owns the library handle and binds the actual artifact to the
binding. The adapter opens no path and registers no device implementation.
The existing gather engine verifies the inventory and fetched bytes before
dispatch. Gate rows precede Up rows. Select raw_down for IQ3_S Down.
WSD requires a separate consumer.

For the M1 reference use widths (1,) with provider-q8-k-292. The shared
path uses shared-q8-k-292, recycles each input row across its eight ranks,
and can retain N32 weight pairs on a caller-owned Resident. Keep the same
owner thread, model, layer, generation, shape and weight layout while
reusing a cache. Rebind the current invocation's inventory and prefix.
Capacity counts resident weight bytes. Temporary activation and output
storage are additional. A failed projection yields no batch output and
a borrowed Resident drops its cache. Reproducing the private C++ check
still requires a separately built host library and pinned grids.

## Read only active compressed experts

For the original GGUF block directory, borrow an open, dedicated binary
cursor from the owner and the live model entry of the verified frontend
result. Keep both the cursor and its file unchanged across replays.
Use the original file SHA-256 as binding.model. Each invocation needs
independent active expert digests for Gate followed by Up, and for Down.

```python
source = GGUFExperts(cursor, info["files"][0])
worker = HostProjection(binding, library, grids)
result = worker.replay(batch, source.bind(binding), cache)
```

[GGUFExperts](iq_gguf.py) parses the directory once. Bind the new inventory
on each callback even when all experts are resident. The reader validates
the file descriptor and original directory identity, then serves three
spans on a miss. Gather checks the exact pair before installing it.
A fully cached callback needs no weight reads. The reader never derives
approval or the expected inventory from fetched bytes. It supports raw
blocks in separate Gate, Up and Down tensors and excludes prediction tails.
The owner retains the original GGUF. Transient read and concatenation
buffers are separate from the weight capacity.

### Optional file prefetch

Use `cache = Resident(prefetch=True)` with the bound GGUF reader above
on a host with POSIX file advice. The default stays off. Once the current
expert is available and before its first projection, the cache checks
the next distinct expert in the same interval. If it is missing, the
reader issues `POSIX_FADV_WILLNEED` for its original Gate, Up and Down
ranges. Hits, repeated runs of the same expert and interval boundaries
produce no extra requests. The first cold expert uses the normal read.

Advice leaves the cursor and resident slots unchanged. The kernel controls
the page cache and may ignore the hints. File cache memory and I/O are
outside the resident byte count. The normal synchronous read and digest
checks still run on every miss. Unsupported advice, a mismatched binding
or a syscall error aborts this explicit mode without retrying. Select it
before collecting the proposal. Its distinct spec remains deploy=false.

Run `python -BS -m unittest runtime.moe.test_iq_gguf` for real file reads
with recorded advice calls and a separate platform-dependent syscall
test. Equal replay output and call counts alone cannot establish overlap
or throughput. These checks exercise the host reader only.
