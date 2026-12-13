# Direct SSE in a full KL1 graph

An opt-in K2RT provider ran the existing dual-PD folded MiniCPM5-2B graph on one KL1 K200. Each Direct arm completed 1,404 verified SSE copies and 1,656 Rust-owned host bridges. In a same-window A/B/B/A comparison, the median six-token request was **699.17 ms with guarded Direct versus 616.06 ms with the host bridge**, a 13.49% increase. The four arms produced bitwise-identical logits and the controller restored the stock module after draining the owners. [Replay evidence](direct15.json)

## Same-window comparison

The controller ran Host → Direct → Direct → Host without changing the candidate driver, provider ELF, graph, weight and reference digests, or the two-lock window. Each arm used a fresh process and produced three six-token requests. The Direct arms used the streamlined broker and short polling. The Host arms used the provider's Rust-owned download/upload bridge with Direct disabled. Both Host arms had zero Direct acknowledgements. Each Direct arm had 1,404 matching acknowledgements.

| Order | Route | Request wall time, three six-token generations | Median request | Median decode, five tokens |
| ---: | --- | --- | ---: | ---: |
| 1 | Host bridge | 627.31, 620.39, 623.72 ms | 623.72 ms | 325.12 ms |
| 2 | Direct | 707.19, 694.20, 704.76 ms | 704.76 ms | 402.16 ms |
| 3 | Direct | 704.15, 694.01, 686.85 ms | 694.01 ms | 394.70 ms |
| 4 | Host bridge | 611.72, 607.36, 603.17 ms | 607.36 ms | 309.47 ms |

The pooled medians use six requests per route. In both adjacent comparisons, the Direct arm's median request took longer. The result covers this graph with per-edge confirmation. Per-call H2D and D2H counters each track exactly the payload diverted to Direct against the adjacent Host arm. The Host route's 3,060 bridge commands come from the lowering plan. The Host arms measured bridge bytes and did not collect the experimental bridge-call counter.

All 72 NPZ readbacks from the four arms contain the same FP32 payloads as the 18 archived host-bridge reference readbacks for their respective generation and step. Each arm checked 2,350,080 values, two allocation-guard passes, owner close and the same compute counts of 20,808 and 6,156. After all four arms drained, the stock module, idle state and service identity were verified. The measured interval from prepared snapshot to stock verification was 127.60 s.

## Original and streamlined controllers

| Arm | Request wall time, three six-token generations | Median request | Median decode, five tokens |
| --- | --- | ---: | ---: |
| Historical fold with host bridge | 618.77, 625.57, 624.83 ms | 624.83 ms | 325.49 ms |
| Direct with original controller | 766.62, 761.27, 760.07 ms | 761.27 ms | 451.43 ms |
| Direct with streamlined controller | 699.46, 700.62, 701.13 ms | 700.62 ms | 398.25 ms |

Both Direct runs use the same native ELF, exact command digests and candidate driver. Each Direct run completes 648 PD0→PD1 edges at 8 KiB, 630 PD1→PD0 edges at 4 KiB and 126 PD1→PD0 edges at 112 KiB. Direct copies account for 22,339,584 B of 260,315,136 B of logical cross-domain payload. The bridged remainder is 237,975,552 B. The two compute domains complete 20,808 and 6,156 tasks respectively in each run. The sum of SDK peer-call intervals is 11.78 ms in the first trial and 11.62 ms in the streamlined trial.

For each Direct run, all 18 FP32 logits arrays match the archived host-bridge fold bit for bit. That covers 2,350,080 values per run. Across the 18 calls, each selected token and ordered top five match the reference. Maximum relative L2 versus the numerical reference is 0.000552. Each run passes the two allocation-guard checks and closes its owner successfully.

The streamlined controller retained both acknowledgement gates. It reused open route-attribute descriptors, skipped redundant empty log reads after broker events and buffered its private journal. The observed median request decreased 7.97% between the Direct windows. The request boundary includes the per-edge protocol and excludes model loading and the driver switch. The older host-bridge run supplies an output reference and a historical timing point. Its provider ELF and module window differ, so those three timings cannot isolate the transport's effect.

## Completion and lifecycle

The default provider leaves the experimental Direct entry disabled. The experiment uses a separately built provider, an exclusive two-lock window and the same process's existing Rust-owned buffers. The provider checks both grants, proves both domains idle at the copy edge and chooses Direct only for qualified aligned extents on this card. The separate host bridge handles unsupported graph shapes. The experimental counters use a versioned private provider symbol. [Provider implementation](../../backends/kl1/v04/provider_direct.inc)

| Message | Required state |
| --- | --- |
| `START` | The owner supplies the next ordinal and both owned extents. The controller checks the route and drains any earlier log activity. |
| `READY` | The controller has accepted the next edge with no unresolved Direct activity. Only now can the owner submit it. |
| `RESULT` | The synchronous SDK returned. The owner awaits the controller before exposing the target to its consumer. |
| `COMMIT` | The controller observes SDK success and exactly one kernel-origin completion matching both extents, direction and byte count. |

The controller continuously checks kernel-log sequence continuity. A gap, duplicate, unsolicited completion, wrong extent, SDK error or missing acknowledgement before the deadline blocks the next consumer and preserves the owner and its buffers. Safe retirement checks the final kernel-log drain, owner exit and idle queues before disabling Direct and short polling and restoring the stock module under the same locks. The portable broker model implements the authorization and completion rules over checked log records. An adapter supplies the authenticated exclusive window, real log cursor, timeout policy and resource retention. [Protocol model](../../runtime/transport/direct15.py)

The public replay uses separate de-identified broker submissions and kernel acknowledgements. Stable per-window extent IDs preserve matching across repeated edges. Kernel sequence numbers are relative to each window. The dataset retains both copies of the receipt fields and numerical digests. The private raw logs, addresses and FP32 arrays remain with the authorized test environment.

## Separate Direct-only pilot

The same driver candidate ran a Direct-only ABBA/BAAB pilot with short polling off and on. All 48 cases and 432 rounds passed, with 576 Direct acknowledgements, 2,304 complete allocation captures and stock restoration. Each shape and arm has 32 warm samples. Across 64/128 KiB single-direction copies the short-poll API p95 was 12.43–24.39 µs. Duplex API p95 was 37.23 µs and 39.94 µs. The two host API intervals overlapped in 20/32 and 29/32 short-poll duplex rounds respectively. [Driver pilot, source reconstruction and replay](https://github.com/OpenXPU-Lab/kunlun-kl1-driver/blob/331ee02ec04f3ed16bee4a4055b29cd0bf82c569/SSE14.md)

```sh
python3 -IB tools/replay_direct15.py
python3 -IB tools/replay_direct15.py --self-test
```

The replay checks log-to-edge attribution, byte and route totals, generation counts, numerical receipts and restoration order. It runs the broker's successful completion and negative controls for a stale or duplicate ACK, mismatched extent, missing completion, sequence gap, SDK error and attempted retirement after a fault. With local authorized readbacks, `--compare-npz DIRECT_DIRECTORY HOST_BRIDGE_DIRECTORY` recomputes the raw FP32 payload digests.
