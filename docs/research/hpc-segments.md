# Compact splits and striped merges on KL1

Compact D32 splitting improved two synthetic long-tail workloads by **3.32–3.34×** and **3.79–3.80×** over the existing 16-segment graph. The D128 striped merge preserved every original state and output word, while its complete interval grew in the screened cases. The two studies used independent geometry and byte contracts. [Anonymous trials](hpc-segments.json)

## Compact D32 splits

The split writes one 192-byte state per active head and segment. The merge reads up to 16 states per synchronous request, then reduces in increasing segment order and uses reviewed SIMD multiply and add for the independent output columns. The matched 16-segment variant re-expands to the previous padded scratch layout and matches all original state and output bytes. The 32- and 64-segment paths use each linked path's own byte reference and the same direct high-precision attention calculation.

Both device owners ran each long tail with 24 warm rounds. A uses the existing 16-segment path. B, C and D use the new 16, 32 and 64 segments respectively. The table reports ranges across the two physical owners. Times are medians across warm rounds. The ratio range is the median of per-round A/D times for each of the two actual arm orders on each owner.

| Synthetic workload | A | B | C | D | A/D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,099 positions, one head | 0.986–0.989 ms | 0.932–0.945 ms | 0.499–0.504 ms | 0.296–0.297 ms | 3.322–3.336× |
| 16,381 positions, one head with a second short prefix | 3.770–3.772 ms | 3.546–3.561 ms | 1.808–1.814 ms | 0.992–0.995 ms | 3.787–3.800× |

In two additional six-warm-round PD0 screens, the synthetic four-query/four-head K4096 case favors compact 16 segments over the old four at 3.753→2.716 ms, with order medians 1.381–1.382×. The short Optdigits input favors compact four/eight over the old four on this device, with order-wise A/B 1.419–1.536× and A/C 1.408–1.557×. Compact 16 took 108 µs across warm rounds versus 78 µs for compact four and for compact eight. These two screens remain separate from the dual-owner long confirmation. [Four-head and short-input records](hpc-segments.json)

## D128 striped merge

Each split writes a 64-byte header and four or eight aligned body stripes. Merge workers first read the ordered headers, then their owned contiguous channels, with the same global maximum, normalization and order within each column. A uses the verified ordered QK and SIMD merge; B/C use four/eight stripes. Complete states and output hashes agree for all cases after de-striping. The PD0 pilot ran the actual query/key/value captures for one and four heads and their separate captured holdouts.

| Captured workload | A, previous ordered route | B, four stripes | C, eight stripes | A/C, two order medians |
| --- | ---: | ---: | ---: | ---: |
| One head | 385.6–386.5 µs | 413.1–414.0 µs | 413.6–414.2 µs | 0.933–0.934× |
| One-head holdout | 360.3–361.0 µs | 378.0 µs | 369.5–370.5 µs | 0.974–0.975× |
| Four heads | 1097.2–1097.8 µs | 1216.6–1220.2 µs | 1214.8–1216.4 µs | 0.903–0.904× |
| Four-head holdout | 1098.6–1100.1 µs | 1217.2–1218.3 µs | 1218.3–1218.9 µs | 0.902–0.904× |

The one-head linked replay shows four stripes reduce the maximum merge worker instruction count from 31,607 to 15,192 and reduce total logical merge reads from 73,728 B to 49,152 B. The split requests rise from 712 to 968 because it writes four body stripes and a header. Both dataflows failed the complete-interval speed criterion. These records time split and merge together, so their separate device latencies and the physical bottleneck remain unresolved.

## Measurement and offline replay

Each trial starts at resident graph submission and ends at the terminal host wait. Two CL dispatches occur on one owner. Guard initialization, uploads, readback and oracle comparisons are outside the timed interval. The first round is cold and excluded from timing; warm forward and reverse groups have equal counts. Queue numbers and window-relative `task_issued` counters preserve per-queue attribution. The export verified the original raw counter snapshots, zero active queues at both endpoints, healthy and exclusive ownership, complete waits, guarded bytes and process retirement. `task_issued` counts submissions; completion evidence comes from the wait, idle queue endpoint and retained output. HBM samples are observations at host polling times.

The ledger retains the shape, actual trial order, relative times, observed launch counts, source hashes, protected output digests and high-precision error metrics. It uses anonymous process labels and keeps workload identifiers at the documented fixture level. The local exporter re-read the underlying payloads and recomputed accuracy before writing the ledger. Public replay checks the published digest, exact byte relationships, interval arithmetic, physical queue transitions and both order-specific paired medians. Its confirmation interval uses the existing order-stratified bootstrap.

```sh
python3 -B -m tools.hpc.segments docs/research/hpc-segments.json
python3 -B -m unittest tools.hpc.test_segments
```
