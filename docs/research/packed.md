# Ordered matrix execution on a logical K200

The workload boundary determines the best schedule. For a 1 × 2048 by 2048 × 4096 A8W4 projection, two domains took **125.024 µs** per projection in a resident replay and **265.053 µs** per request from signed row codes to all FP32 outputs. Those timings have different denominators. For an 8 × 256 by 256 × 2048 A8W8 projection, striping helped resident throughput and hurt request latency. The [compiler](../../compiler/v04/packed_graph.py) now accepts both objectives.

## Controlled comparisons

All runs used one K200, both domains on the same board, XRE 4.33, a Linux x86-64 host, a Cargo release build of the Rust owner, and a double-built native provider. The live controller matched software and boot identity, held the two hardware locks, checked physical queue increments and compared full logical FP32 output digests with independently generated references. No cross-domain transfer or host reduction is needed for these disjoint N slices. Both owners receive a local copy of X. The host stitches disjoint result bytes.

| Test | M × K × N | Mode | One-core panel, PD0 | Eight-role PD0 | Automatic resident | PDs for requests |
| --- | --- | --- | ---: | ---: | ---: | --- |
| wide | 1 × 2048 × 4096 | A8W4 | 495.628 | 230.284 | 125.024 | 0 + 1 |
| q4 | 1 × 2048 × 4096 | A4W4 | 499.726 | 229.827 | 124.597 | 0 + 1 |
| batch | 8 × 256 × 2048 | A8W8 | 83.802 | 35.459 | 22.945 | 0 |
| branch | 1 × 1024 × (3 × 1024) | A8W4 | 211.262 | 94.341 | 52.257 | 0 + 1 |
| tiny | 4 × 128 × (3 × 256) | A8W4 | 23.180 | 11.358 | 11.424 | 0 |
| tail | 5 × 512 × 1025 | A8W8 | 116.306 | 54.010 | 38.065 | 0 |
| wide32 | 1 × 2048 × 4096 | A8W4, FP32 scales | — | 230.310 | 124.972 | 0 + 1 |

Times are µs per logical group of projections. Each sample submits eight copies with unchanged inputs, waits once per active domain, and divides elapsed time by eight. Each configuration used two runs in mirrored order and two distinct input tensors. The first sample per input is excluded, leaving 20 samples per cell. The final output for each input was inspected after replay. The timed region had zero data transfers, registrations or allocations. The resident experiment used padded activation storage. The panel runs keep projections separate. For branch, using the eight-role kernel on separate projections took 112.021 µs on PD0. Fusion then reduced this to 94.341 µs. All automatic resident tests except tiny used both domains. Tail uses M4 + M1 and pads the 1,025 logical columns to 640 + 512. [Resident samples](resident10.json) · [Recalculation](../../tools/replay_resident10.py)

## One changed input per request

Each entry below is a median in µs. The worker alternates two activations, runs the logical graph once, waits, reads every output and assembles logical FP32 rows. It hashes the result outside the timer after **each** request. Split calls use update, run and outputs. Cycle uses one synchronous provider call. The first three columns use prepacked inputs. The last two include CPU packing of signed row-major codes on every request. All columns exclude creating the process, packing weights, opening the session, allocating storage, compiling the graph and quantizing FP32 inputs. These are matrix request times. Application throughput requires the surrounding application.

| Test | Padded PD0, split | Padded two PDs, cycle | Auto, cycle | Auto raw, split | Auto raw, cycle |
| --- | ---: | ---: | ---: | ---: | ---: |
| wide | 384.9 | 288.4 | 241.7 | 319.1 | 265.1 |
| q4 | 369.5 | 262.0 | 237.0 | 323.0 | 268.4 |
| batch | 190.0 | 182.9 | 156.2 | 224.3 | 192.0 |
| branch | 262.4 | 195.5 | 167.4 | 264.7 | 188.0 |
| tiny | 156.1 | 133.5 | 110.1 | 181.5 | 132.5 |
| tail | 204.4 | 193.6 | 149.1 | 246.0 | 194.0 |
| wide32 | 385.8 | 288.8 | 289.2 | 378.3 | 313.7 |

The fixed single and striped tests used forward and reverse process order, reversing the two APIs as well. Each block had 12 requests. We discard the first in each block, retaining 44 per fixed variant and 22 per API for each single-process auto confirmation. The auto runs selected compact layout for the six FP16-scale shapes and padded storage for FP32 scales. All four windows used the same native provider binary. In all, 3,168 requests were checked, with 5,472 physical launches and 4,800 terminal waits. The [samples](requests10.json) include all warmups and provider phase totals. [Replay](../../tools/replay_requests10.py) checks physical bytes and counts.

* **Placement depends on the boundary.** With compact storage and a cycle, batch measured 123.7 µs single and 174.5 µs striped. Tail measured 146.9 and 186.9 µs. The independent auto confirmation for batch was slower at 156.2 µs. Scheduling noise and wait variation are visible. The heuristic estimates time saved on the smaller N stripe against the cost of another activation copy and endpoint setup. It is a starting policy on this board.
* **Activation reuse has two levels.** Fused branches reuse a single X view per owner. In the compact image, aligned group windows overlap in L2. The DS stage expands the group stride when writing L1D. A8 M1/K2048 now needs 9,088 bytes per owner versus 65,536. At fixed dual-domain placement with cycle, wide fell from 288.4 to 242.6 µs. Q4 fell from 262.0 to 236.3 µs. These are separate sweeps with the same logical inputs.
* **Precision has a capacity cost.** For wide, the 4,194,304 weight-code bytes and 524,288 scale bytes stay distributed across the card. FP32 factors add another 524,288 bytes. No full-size weight expansion or residual planes are used. The two scale-plane widths match numerically only for exactly representable factors. [Application precision and saturation controls](application10.md)
* **L3 helps selectively.** For resident wide, a software-managed workspace took 125.024 µs versus 126.102 for identical offsets in HBM. For tail, the times were 38.065 and 39.818. Whole-page allocation, guards and the physical output tail cost additional capacity. No universal L3 advantage follows from this sweep.
* **Remaining limit.** For wide in the raw cycle run, the median of the two 12-request block averages was about 150 µs in terminal waits, 27 in upload, 28 in download and 5 in launch. The wait includes device work still outstanding. Adding a separate estimate of kernel time would double count it. About 38 GB/s of logical W plus scales per resident replay follows from 4,718,592 B / 125.024 µs. Some factors are resident on chip. This quotient cannot measure physical HBM traffic. M1 and ordered per-group scaling leave much less matrix reuse than the [large resident MAC controls](performance.md). Faster DMA alone cannot remove the DS, scale and reduction work.

## Evidence limits and incident log

The first small transfer window stopped when the supervisor generated a different expected byte sequence. The independent replay corrected two missing seed terms and matched all 49,152 saved bytes. The retained worker had already reported completion. It was retired, both domains returned to idle, and replacement runs passed. A separate first attempt to time raw inputs reused a variable name for an integer byte count. It stopped before issuing device work. Both attempts are excluded from rates. The corrected run completed both API orders. The card ended with zero sessions and zero allocated pages, unchanged service identities and no reset.

Kernel qualification applies to these linked images and launch geometries. The legacy undefined-instruction fault remains unresolved. The transfer study ran with direct mode disabled. It establishes no new direct-interconnect ceiling. The programmable matrix pipeline uses SDNN DMA, shuffle, MAC, EW and row rearrangement engines. Concurrent CL SIMD and SDNN scheduling and a fully resident attention chain need separate evidence. [Transfer study](transport.md) · [Community designs and open work](dataflow.md) · [Reproduction](../../examples/packed/README.md)
