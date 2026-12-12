# Same-payload HBM packet completion

This study holds the total payload fixed per direction and varies the number of sequential calls made by each resident source worker. It uses 64 KiB and 128 KiB per direction with 1, 4 or 16 evenly sized packets. Forward, reverse and duplex are separate cases. Duplex starts one worker per direction and measures their shared critical interval. Transfers use two leased HBM endpoints per direction. [Worker](../../runtime/transport/latency10.cpp) · [Transfer and lease contract](transport.md)

The disabled-direct path uses SDK peer calls with authorized driver-managed EDMA staging, while retaining the existing disabled setting. A separate authorized direct comparison requires one matching SSE success record per call and restores the disabled setting on exit. The controller independently recomputes source, destination and guard bytes before approving the next round. [Public round data](latency12.json) · [Recomputation](../../tools/replay_latency12.py)

## Timing and packet planning

The API interval runs from the first entry into a copy call to the last return in the batch, including any time between successive calls. The dispatch interval starts at software dispatch and ends after every worker joins. The capture interval also includes the controller handshake, both completion fences and the worker's validation readback. The direct driver's host polling ticks remain separate from all wall-clock intervals. EDMA supplies no comparable polling counter in this fixture.

Each complete comparison uses three blocks that rotate both flow and packet order. Each case uses eight rounds. Replaying drops the first round from each worker and pools the remaining 21 samples for the per-flow, per-packet p50 and nearest-rank p95. Per-call clocks and direct polling ticks use their own denominators. Separate route windows retain separate evidence.

`plan_packets` can coalesce routed packets when adjacent source and destination offsets abut within the same two allocations, the route stays the same, and the caller certifies that no completion dependency lies between them. It retains the last boundary and accepts a caller-supplied packet size limit and optional performance predicate. This does not turn an unobserved route into a calibrated choice. [Packet planner](../../runtime/transport/packet12.py) · [Planner tests](../../runtime/transport/test_packet12.py)

## Matched EDMA comparisons

One packet had the lowest API p50 and p95 in five of six matched cases. At 128 KiB per direction in duplex, four 32 KiB packets had a **15.0% lower p50** and **3.0% lower p95** than one 128 KiB packet. Its dispatch p50 and p95 also fell, from 265.114 / 397.186 µs to 257.459 / 316.227 µs. The result supports checking the measured direction and packet count before coalescing a legally mergeable group. [Raw clocks and replay](latency12.json)

| Payload per direction | Flow | One packet API p50 / p95 | Four packets API p50 / p95 | Sixteen packets API p50 / p95 |
|---|---|---:|---:|---:|
| 64 KiB | PD0 → PD1 | 50.948 / 55.018 µs | 88.301 / 97.928 µs | 248.380 / 257.932 µs |
| 64 KiB | PD1 → PD0 | 50.955 / 53.826 µs | 88.141 / 88.535 µs | 247.862 / 252.186 µs |
| 64 KiB | Duplex | 100.168 / 120.816 µs | 123.037 / 137.910 µs | 309.174 / 337.965 µs |
| 128 KiB | PD0 → PD1 | 87.707 / 92.113 µs | 135.167 / 140.316 µs | 291.915 / 299.134 µs |
| 128 KiB | PD1 → PD0 | 87.398 / 88.528 µs | 135.030 / 135.457 µs | 291.854 / 303.144 µs |
| 128 KiB | Duplex | 194.127 / 215.934 µs | **164.935 / 209.461 µs** | 313.086 / 348.782 µs |

The two EDMA windows completed 54 cases, 432 rounds and 4,032 SDK copy calls. The controller independently reproduced 2,304 complete allocation captures. The device compute queues stayed unchanged. [Public round data](latency12.json)

## Matched direct SSE comparisons

One packet had the lowest API p50 and p95 for both sizes in each of the three directions. The p50 for sixteen packets was 21–30 times the p50 for one within the same case. Those are host-visible API times. The SSE log supplies a per-call host polling counter with its own units and denominator. [Raw completion ticks and relative clocks](latency12.json)

| Payload per direction | Flow | One packet API p50 / p95 | Four packets API p50 / p95 | Sixteen packets API p50 / p95 |
|---|---|---:|---:|---:|
| 64 KiB | PD0 → PD1 | 0.665 / 0.916 ms | 3.477 / 3.837 ms | 15.651 / 15.872 ms |
| 64 KiB | PD1 → PD0 | 0.521 / 0.904 ms | 3.534 / 3.913 ms | 15.481 / 15.938 ms |
| 64 KiB | Duplex | 0.595 / 1.025 ms | 3.271 / 3.833 ms | 15.563 / 16.077 ms |
| 128 KiB | PD0 → PD1 | 0.545 / 0.954 ms | 3.368 / 4.034 ms | 15.624 / 16.034 ms |
| 128 KiB | PD1 → PD0 | 0.597 / 0.972 ms | 3.666 / 3.977 ms | 15.553 / 16.055 ms |
| 128 KiB | Duplex | 0.716 / 1.028 ms | 3.643 / 4.065 ms | 15.360 / 15.947 ms |

The accepted direct windows contain 4,032 matched SSE acknowledgements and 2,304 complete allocation captures across 54 cases and 432 rounds. Both windows restored the disabled direct setting. The initial 64 KiB direct attempt held its worker when the kernel log rotated. The controller subsequently accepted rotations only when a unique 64-line anchor and the contiguous previous suffix proved continuity. The direct table uses the complete rerun after verified worker retirement. [Raw timings and counters](latency12.json)

## Qualification smoke

The first disabled-direct window qualified three cases and nine rounds at 64 KiB per direction. The cases used different directions and packet counts, so the smoke checks counter attribution and correctness and leaves comparisons between packet counts to the matched study. [Raw timings and counters](latency12.json)

| Flow and packets per direction | Warm API p50 / p95 | Warm dispatch p50 / p95 |
|---|---:|---:|
| PD0 → PD1, 1 | 50.829 / 50.976 µs | 129.857 / 142.562 µs |
| PD1 → PD0, 4 | 88.278 / 88.375 µs | 154.779 / 156.273 µs |
| Duplex, 16 | 291.369 / 304.646 µs | 459.272 / 459.632 µs |

Each smoke percentile has two warm rounds. The p95 is the larger sample.

```sh
python -IB tools/replay_latency12.py --self-test --table
python -B -m unittest runtime.transport.test_packet12
```
