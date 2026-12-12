# Bounded polling for synchronous KL1 Direct SSE

A temporary driver window compared EDMA staging with Direct SSE plus bounded short polling on one KL1 card. Both routes used the same loaded candidate module, XRE and resident copy worker. Across 18 shapes, Direct SSE reduced median transfer API time by **57.0–86.6%**, with a median reduction of 69.3% across shapes. Its API p95 improved in 17 of 18 shapes. The original module was verified after restoration. [Sanitized per-packet and completion data](sse14.json)

The test covered 64 and 128 KiB per direction, PD0→PD1, PD1→PD0 and simultaneous duplex, with 1, 4 or 16 synchronous packets per direction. All **54 cases, 270 rounds and 2,520 API calls** completed. Direct SSE provided 1,680 matched kernel acknowledgements. The worker and controller verified 1,440 whole allocations, including both 4 KiB guard regions. The candidate's compute queues had zero added entries on both domains.

## Timings

API time runs from the first copy call to the last return in a round. Dispatch time runs from coordinator dispatch to all copy workers joined. The first round of each case is excluded. EDMA ran one block of each shape before the two Direct SSE blocks. That leaves four EDMA samples and eight Direct samples per shape. The p95 below is the nearest-rank percentile and equals the maximum at both sample counts. Duplex sizes are per direction.

| KiB | Direction | Packets | EDMA API p50 / p95, µs | Direct API p50 / p95, µs | EDMA dispatch p50 / p95, µs | Direct dispatch p50 / p95, µs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 0→1 | 1 | 50.96 / 51.16 | 11.96 / 37.88 | 118.09 / 118.18 | 77.69 / 101.23 |
| 64 | 0→1 | 4 | 87.97 / 88.17 | 27.42 / 27.66 | 158.51 / 177.25 | 94.35 / 98.86 |
| 64 | 0→1 | 16 | 248.13 / 248.40 | 90.08 / 116.82 | 315.59 / 317.70 | 158.86 / 596.00 |
| 64 | 1→0 | 1 | 52.75 / 57.77 | 10.94 / 12.26 | 119.78 / 122.48 | 78.33 / 79.76 |
| 64 | 1→0 | 4 | 88.10 / 88.34 | 27.48 / 27.84 | 155.76 / 157.59 | 96.54 / 114.95 |
| 64 | 1→0 | 16 | 248.24 / 250.83 | 89.80 / 90.34 | 317.95 / 319.04 | 155.88 / 157.43 |
| 64 | Duplex | 1 | 103.78 / 116.86 | 26.11 / 122.15 | 218.15 / 270.27 | 149.65 / 211.20 |
| 64 | Duplex | 4 | 130.09 / 168.69 | 50.99 / 64.60 | 252.37 / 336.75 | 155.45 / 233.23 |
| 64 | Duplex | 16 | 290.37 / 303.25 | 124.97 / 162.52 | 415.08 / 489.14 | 221.25 / 266.97 |
| 128 | 0→1 | 1 | 88.16 / 88.32 | 11.82 / 12.08 | 154.31 / 155.84 | 76.77 / 80.62 |
| 128 | 0→1 | 4 | 135.17 / 135.33 | 27.13 / 40.01 | 201.87 / 203.60 | 92.95 / 103.33 |
| 128 | 0→1 | 16 | 291.95 / 295.91 | 89.23 / 90.14 | 357.08 / 360.76 | 156.06 / 183.65 |
| 128 | 1→0 | 1 | 87.98 / 97.79 | 11.96 / 12.29 | 155.75 / 163.23 | 78.87 / 83.75 |
| 128 | 1→0 | 4 | 135.71 / 136.21 | 27.41 / 36.94 | 201.67 / 204.12 | 93.81 / 319.20 |
| 128 | 1→0 | 16 | 291.82 / 292.61 | 89.75 / 101.95 | 349.76 / 360.07 | 157.81 / 185.75 |
| 128 | Duplex | 1 | 188.13 / 216.48 | 25.83 / 37.77 | 241.19 / 399.28 | 106.61 / 200.73 |
| 128 | Duplex | 4 | 163.24 / 208.68 | 53.82 / 54.55 | 277.71 / 317.59 | 141.18 / 396.30 |
| 128 | Duplex | 16 | 316.61 / 325.66 | 126.37 / 133.85 | 371.72 / 378.02 | 200.88 / 360.43 |

Dispatch p50 improved in all 18 shapes, with a median reduction of 49.3% across shapes. Dispatch p95 improved in 15 of 18. The sole higher API p95 was 64 KiB duplex with one packet. From dispatch through post-copy audit, only five shapes improved at p50. That interval includes controller acknowledgement checks and full readback. Driver polling ticks are reported separately from host wall time.

## Polling and restoration

The short route reads completion immediately after submission. While the completion counter is zero, it can relax and recheck through the first 20 µs whenever the scheduler has no pending reschedule. A reschedule request sends the current iteration to the sleep arm. Until 250 µs from the same origin, the short arm requests a 10–25 µs sleep. The long arm requests 10–1,000 µs sleeps and the original 60 s deadline applies. Only completion count one retires the transfer. A timeout or unexpected count leaves completion uncertain, retains the owner and forbids fallback or unloading while that ownership remains unresolved. [Executable policy model](../../tools/replay_sse14.py)

The trial held both device locks and validated the stock and candidate file identities, the loaded build identifiers, device nodes and SDK versions. The controller matched each Direct acknowledgement to the submitted source and destination extents and byte count using a contiguous kernel-log cursor. After all workers and DMA completed, it disabled Direct and short polling, removed the candidate and restored the verified stock module. Both domains returned healthy and idle with the same host boot, SDK and service identity. The interval from prepared artifacts to revalidated stock was 132.0 s, including 119.6 s for the guarded copy trial. Reload reset the module's queue counters. The zero compute issue count covers the live candidate's transfer cases. [Transaction and completion witness](sse14.json)

## Reuse threshold

The synchronous transfer owner and packet plan can be reused for a gated application trial. Start with 64 or 128 KiB one-packet unidirectional copies, or the 128 KiB one-packet duplex shape when both copy sources must start together. Qualify the exact application's transfer geometry, shared completion, CPU budget and dispatch p95. Retain source and destination ownership through the matching completion and verify route restoration under the same exclusive lease. Repeat both directions and collect enough samples to measure the application's dispatch tail.

This window compared two route selections, so it cannot isolate the effect of the 20 µs spin or establish behavior under competing compute. An attribution experiment needs an interleaved Direct-only control with short polling off. The evidence supports a targeted opt-in application trial while retaining EDMA as the default.

```sh
python3 -IB tools/replay_sse14.py --summary
python3 -IB tools/replay_sse14.py
```

## Reproduce the driver source delta

The [source generator](../../tools/sse14_delta.py) contains the edits for six KL1 driver files. It requires an independently authorized 4.33.0 KL1 P2P source snapshot with SHA-256 `ff283e07737fee602b8e82c214699a0370f2456d758c405cbfda1a6137e49355`. The version string alone is insufficient. The generator checks the input bytes and all six source identities before and after editing. It defaults to an in-memory rebuild.

```sh
python3 -IB tools/sse14_delta.py "$authorized_archive"
```

The rebuilt private build input has SHA-256 `c38d53278ad3a6354da1a059e574cb211e09a79ff7836c045229efe2f4c01e43`. Rebuilds on Linux and Windows matched that archive byte for byte. The optional `--output` argument writes a new private file containing the original SDK headers. Keep it outside the public tree. Redistribution rights for those headers, the original sources and compiled modules remain separate. The generator performs no module loading, installation or device operations.

Two builds produced different module digests and the same srcversion. The loaded candidate had SHA-256 `41f64dfdf112df7edbe0f42319e7b1ea3b1f917d5f4dd322e4b6751e5ae80069`. Require a new build identity, health check and rollback procedure for any future trial. The opt-in short wait applies only to the peer route. Uncertain completion must retain the allocation.
