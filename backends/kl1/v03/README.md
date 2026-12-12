# MiniCPM v0.3 KL1 native executor

`v03.h` is the Linux x86-64 C interface. The executor negotiates the existing Rust buffer ABI 1.0 and takes one private backend per used PD. The provider supplies an already-open stream, its known identity and generation, and the XRE function table. The library resolves no driver symbols, enumerates no devices, and provides no device-opening entry point. The distributed candidate is offline only.

The C executor preflights the whole command array against its PD-local arenas and admitted functions before issuing any launch. Each command resolves 64-bit device pointers to explicit arena offsets and sends 32-bit unsigned shape scalars through XRE's byte setter. All current entries use 4 clusters and 16 cores. Fetch addresses and extents are 64-byte aligned. The raw code file is checked against the compiled candidate table, padded with zeros, uploaded to the correct owner, and read back before registration at PC 0. The 12 pinned raw images come from independently reproduced XtDK builds.

Each same-PD run uses one owned stream and one wait at its tail. A cross-domain dependency waits the source stream, copies through bounded host backing with a device-to-host leg followed by a host-to-device leg, then resumes on the destination stream. The counterpart's numeric address never becomes a kernel argument on the current PD. Each backing allocation must fit a single 4-GiB address aperture. FP32 activation and K/V remain resident except for explicit copies and requested readback.

## Using the interface

1. Create a session with `k2rt_v03_session_create` and transfer each private allocator backend with `k2rt_v03_take_domain`. All calls use its original thread. Keep callback state and libraries live for the life of the session.
2. Decode every TSV with a SHA-256 from a trusted plan manifest. Allocate the exact declared arena capacities once, then call `k2rt_v03_bind` for each used PD/entry pair. The Rust owner retains all arena and code backing.
3. Upload the model spans, token IDs and precomputed RoPE coefficients. Submit an admitted plan, then download the requested logits. Reuse the same session and arena offsets for continuation. Counters count successful transfers and the successful stream waits separately from the legacy buffer upload completion calls.
4. On a backend failure, retain the session and use its report and drain API. Drain attempts completion without replay. A successful drain leaves failures sticky. Close is blocked when launch completion or code-function retirement is uncertain. The historical SDK has no verified matching release primitive for the function type, so a provider without explicit retirement proof cannot consume a bound session. An ambiguous function registration or retirement leaves a permanent retention requirement in that session.

`native.py` offers `Sequence` on top of a caller-supplied session. It checks externally pinned plan and image catalogs, verifies the original GGUF hash, streams source weight spans in 1 MiB chunks to their planned PD destinations, and checks that continuation `P` equals the committed K/V length. It validates token IDs and externally precomputed little-endian FP32 RoPE coefficients. The default path computes cosine and sine rows for the current absolute positions and uses NumPy. After a successful submit and tail it advances the committed length, then reads the last row, all logits, or logits and the declared K/V state, as the selected plan permits. Requests for full rows on a last-only prefill are rejected before any transfer.

## Offline evidence

Run from the v0.3 work directory with a Linux C11 toolchain, `libcrypto.so.3`, and the unchanged archived Rust owner.

```sh
sh backends/kl1/v03/build.sh /archive/libk2rt.so machine/runtime
python3 -B backends/kl1/v03/verify.py . --model /models/MiniCPM5-2B-Q8_0.gguf
```

`verify.py` checks all three native plan profiles against an independent scalar/pointer packing trace, with the actual Rust owner and pinned image bytes. The CPU callback provider checks XRE registration, order, XRE argument bytes, per-run tail waits, transfer data and quarantine. The `--model` run independently compares the full two-PD GGUF upload ledger. CPU arithmetic replay of the target bodies is recorded separately. Physical XRE launch, context switching, device image fetch, completion, cleanup, and performance need a new admitted hardware window.

`archived_xre.h` is an opt-in, directly linked launch-table initializer for a separately admitted provider. It takes the addresses of five public SDK functions without invoking them. The default build excludes it. `check_xre_abi.sh` reads the archive with `tar`, verifies exports and ELF architecture with `readelf`, records relevant host disassembly, and compiles a C11 prototype match object against the vendor headers. The object has function-address relocations only and is never linked into an executable or run. Vendor SDK archives stay external to this source directory.

The archived header defines the registration count in 4-byte parameter words and documents byte copying with a 4-byte-aligned setter offset. XRE 4.31.0 performs that copy synchronously into thread-local storage. Its registration code retains the code address and name pointer. This executor therefore uses static entry strings and keeps all code backing owned by Rust. The archived APIs describe the current PD as thread-local and require explicit streams to belong to that PD. Actual launch, fault-time completion, cross-PD switching and function-retirement proof remain hardware admission items.
