# MAIN42 graph integration and component evidence

Keep CPU routing for these projections. The executed Q5 slice missed the CPU latency target in both pilots. A full shape, a different quantization, or a combined stage requires separate admission. All figures below are for M1 decode. No prefill price or end-to-end throughput gain is established.

## Owner interface

Compile graph42.cpp and dense41.cpp as C++17 against the same 17-argument provider. [graph42.h](graph42.h) exposes an immutable lookup and a synchronous MAIN41 dispatch. For a graph MUL_MAT with one activation row, query using logical K and N, the GGUF type and the actual resident weight layout. Keep the selected descriptor until the owner invalidates that model binding. Resolve all three views through the owner. Use the descriptor's storage sizes, dimensions and byte strides to check each actual view. Retain the supplied write IDs, allocator offsets, generation, access rights and domain. A matching shape alone cannot establish content identity.

```cpp
const auto *p = k2rt42_find_projection_v1(k, n, gguf_type, resident_layout);
if (!p) return K2RT41_UNSUPPORTED;
// The owner has already admitted this image and resolved W, encoded X and Y.
k2rt41_stats_v1 stats{};
stats.size = sizeof(stats);
return k2rt42_run_projection_v1(binding, p, views, 3, &stats);
```

* Pin the model, original byte range and destination checksum during load. Q5 requires the equal-size panel transform. Raw Q5 cannot bind. Install the admitted implementation and numerical contract with the exact manifest digest. Reject wrong grids, ELF or padded images. Shape resolution does not load or register any image.
* Only the owner can resolve physical base plus offset. Validate allocation capacity, alignment of at least 256 B, 36-bit range, one low-32-bit aperture per argument and disjoint physical regions. Check the latest read version and reserve fresh writes atomically. Keep all views alive through completion. Never use the slot index as an allocation handle.
* Unsupported before submission permits CPU routing. Treat bad bindings as errors. On failed submission or wait, invalidate tentative writes and retire the session via the owner. Never replay a state update over an ambiguous write. Check numerical status before committing. The three-view path launches once and waits once. The separate six-view MAC17 path queues two commands before one wait. General multi-stage asynchronous graph scheduling remains with the owner.
* Compare independent CPU outputs, the matched reduction reference, guard regions and rollback. Then time complete calls including encoding, required transfers, queue submission, wait and output consumption. Report weight preparation, memory peak, warm calls and first invocation separately. Test graph-level sequence accuracy and unprofiled throughput before replacing a CPU route.

[slots.txt](slots.txt) is a test fixture with K, N, type, layout, domain, logical pool index, offset, byte count and pool capacity. It contains no live addresses. A mock provider checks 208 PD0 and 173 PD1 slots across 11 shape and format combinations. Each binding has six rejection tests. The test excludes live transfers, SDK behavior and device arithmetic. The original model SHA-256 is `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`. The placement input SHA-256 is `da8f96327511cdb98e162062be05c981436ac142c555add9c27602588f81217e`.

## Workload and remaining gates

[weights.csv](weights.csv) lists logical tensor bytes in the audited plan. Use these as replacement costs. No new pool has been granted. [profile.csv](profile.csv) preserves seven consecutive H5 graph spans in microseconds for one request, 2869 logged CPU nodes per graph. Spans include synchronization, potential faults and scheduler time. Groups marked inferred use neighboring operations. Total is a checksum row. Short-run means are for prioritization only.

| Path | Planned weight MiB PD0 / PD1 | H5 mean ms per step | Evidence and remaining gate |
| --- | --- | --- | --- |
| 30 GDN QKVZ | 257.25 / 182.25 | 32.118 | K2048 N12288. 14 Q5_K, 6 Q4_K, 10 IQ4_XS. First 8192 outputs are QKV, last 4096 are Z. Only a Q5 slice was timed. |
| 30 beta-alpha | 4.25 / 3.25 | 0.921 | BF16 K2048 N64. Validate beta and decay before the state transaction. |
| 30 four-tap convolutions | 2.125 / 1.625 | 0.341 | New raw convolution and tentative history verified offline. Activation and Q/K normalization still cross the CPU boundary. |
| Recurrence and state copy | state below | 6.638 + 2.157 | Recurrent kernel accepts packed QKV, decay and beta. Device state, transactional retry and fused scheduling remain unpriced. |
| 30 GDN Out | 95.5 / 68.9375 | 14.803 | Gated RMS and Z precede K4096 N2048. Keep CPU for all 16 Q5, 7 Q6, 4 IQ4_XS and 3 Q4 projections. |
| 80 block HC pairs plus output HC | 189.836 / 163.352 | 39.092 | Includes norm weights. Q8_0 block projections and new bridge and PRE tested offline. Output HC uses different BF16 shapes. POST stays in the graph. Time includes 81 up, 81 inferred down and HC mix. |
| Shared experts | 70.125 / 57.375 | 15.789 | 40 Q8_0 gate/up pairs K2048 N512, then down K512 N2048. Keep CPU SiLU, multiplication and second encoding until a full chain wins. |
| Router and shared scalar gate | 44.172 / 36.141 | 8.037 + 2.362 | F32, CPU. Routed expert kernels are outside this package. |
| Vocabulary | 0 / 397.8515625 | 26.163 | Original Q6_K K2048 N248320. The diagnostic N128 image passed device precision. The direct full-head image has only offline checks. |

The recurrent state is 2 MiB per layer, plus 98304 B of history. Two copies for 17 and 13 layers cost 71.1875 and 54.4375 MiB per sequence before workspace. Retain the matching old state and history until token acceptance. A recurrent call also consumes a 33024 B input pack and writes 16384 B of Y. The BF16 descriptor covers another 40 QSA K/V and indexer projections. Attention, KV and RoPE remain separate operations.

## Device pilots

[pilot.csv](pilot.csv) contains all eight timed pairs on the same L8 Z slice, rows 8192 through 8703, K2048, step one. Linux i3-9100T, single-thread GGML AVX2 versus K200 PD0. One correctness call and one warmup preceded AB, BA, AB, BA in each window. A denotes CPU. Times are wall-clock medians. Wait includes execution. There is no isolated hardware timer. The two windows were separate campaigns.

| Candidate | CPU µs | K200 µs | Operator µs | Wait µs | H2D / D2H bytes per hot call | Weight upload µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense03 Q5 CL | 87.530 | 4314.955 | 4283.313 | 4275.141 | 2560 / 2048 | 362.987 |
| Dense04 MAC17 and fold | 92.4985 | 1418.4335 | 1346.600 | 1334.0555 | 68096 / 2048 | 1041.061 |

The hot interval starts with FP32 activation encoding and ends after output download. It excludes one-time weight preparation, upload, image binding, correctness readbacks and teardown. Dense04 used 12 launches and six waits across all six calls. PD1 issued zero commands. Allocated HBM was 2 MiB, rising to 2.25 MiB after binding and zero at retirement. All 65536 partial words and 512 output words matched ordered references. Relative to GGML, 338 of 512 final words differ, maximum absolute error 4.76837158203125e-7, relative L2 8.33616e-8. The GGML and ordered output hashes differ. The report hashes in the CSV identify the private raw traces.

### MAC17 capacity

For N512, four SDNN clusters each handle 128 K64 by N32 tiles. The fold assigns one N32 tile to each of 16 of 64 workers. Each of four input rows carries a different K16 segment of K64. Only one quarter of those activation positions carry useful data by construction. These counts describe the algorithm and do not measure hardware occupancy.

For N12288 each layer changes from 16.5 MiB Q5_K to 24 MiB W plus 1.5 MiB metadata. Replacing ten and four layers would add 90 and 36 MiB. A reusable workspace needs 6 MiB of partials, 65536 B of panel X, 2560 B of encoded X and 49152 B of Y before alignment. Larger weights require a fresh pool plan. For the head, full MAC17 expansion would add 121.25 MiB and produce 121.25 MiB of partials over all chunks. Keep the original codes.

The next screen is a real N4096 direct head slice with 6881280 B of raw weights, 2336 B of Q8_K and 16384 B of logits. Compare one-command time and full time against matched GGML before committing to a full-head test. The full head emits 993280 B and needs an independent end-to-end test including any required logits transfer.

## Offline verification

Run `python3 -IB registry.py` and `python3 -IB check_evidence.py` with Python 3.10 or newer. The first checks generated projection definitions. The second checks the public extracts and stage sources. Supply `--conv DIR --hc DIR` to verify both builds of all three extra images. See [stage arguments](stages/README.md) and [build instructions](README.md).
