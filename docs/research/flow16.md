# Strict SSE completion at a KL1 graph boundary

Flow16 completed the folded MiniCPM5-2B Q8_0 graph on both physical domains of one KL1 K200. In one Host → Direct → Direct → Host window, the median six-token request was **605.15 ms with strict Direct and 616.90 ms with the host bridge**, a 1.90% reduction over six requests per route. Each Direct arm committed 1,404 SSE copies in 18 graph receipts. All four arms produced bit-identical logits and the controller verified stock restoration after the owners drained. [Replay evidence](flow16.json)

| Order | Route | Three six-token requests, ms | Median request, ms | Median five-token decode, ms |
| ---: | --- | --- | ---: | ---: |
| 1 | Host bridge | 615.42, 612.19, 613.98 | 613.98 | 314.77 |
| 2 | Strict Direct | 606.25, 603.94, 604.05 | 604.05 | 309.05 |
| 3 | Strict Direct | 598.42, 612.52, 610.35 | 610.35 | 315.26 |
| 4 | Host bridge | 628.24, 618.38, 627.10 | 627.10 | 327.37 |

Both adjacent comparisons favor Direct for the median request. Request time includes prefill, five decode calls and their graph confirmation, with weight upload and the driver switch outside the interval. The full exclusive window took 127.49 s, with 115.10 s from trial entry through owner drainage. The timing result covers one card, one folded graph and this fixed window.

## Confirmed route and model output

Each Direct arm had 648 source-PD0 completions covering 5,308,416 B and 756 source-PD1 completions covering 17,031,168 B. The remaining 1,656 copies and 237,975,552 B used the Rust-owned host bridge. In each Host arm all 260,315,136 B used the host bridge. The Host lowering plan contains 3,060 bridge commands and its runtime counter measures bytes. Per-graph H2D and D2H counters independently agree with the Direct payload removed from each adjacent Host arm. Each arm completed 20,808 and 6,156 compute tasks on the respective domains.

The provider and administrator established one baseline and confirmed one result per graph. This took 36 broker round trips per Direct arm, compared with 2,808 at two round trips per copy in the earlier per-edge protocol. Across the two Direct arms, each engine's receipt sequence continued from the previous arm. The kernel emitted zero legacy per-copy success logs. The earlier per-edge run used a different provider build and separate window. [Earlier Direct protocol and pilot](direct15.md)

All 72 output arrays match their corresponding archived host-bridge reference FP32 payload bit for bit. Each arm verified all 2,350,080 FP32 values, all 18 selected tokens and ordered top fives, and two allocation-guard passes. The maximum relative L2 against the independent numerical reference was 0.000552.

## Completion and restoration

The opt-in provider build uses `K2RT_ENABLE_DIRECT16`. It checks both owned extents and both domain grants before Direct, restricts the path to eligible on-card spans aligned to 4 KiB and ranging from 4 KiB to 128 KiB, and establishes the two engine baselines with `START16`. The strict driver's synchronous SDK return releases the copy dependency for consumers inside the graph. The engine mutex covers the attempt, exactly one observed DMA completion and the updated ordinal, cumulative bytes and ordered address/length fingerprint. The provider computes the same fingerprint from its own admitted commands. On `END16`, an independent controller reads both kernel receipts and authorizes outward graph completion only when sequence, byte counts and fingerprints match. [Provider Direct implementation](../../backends/kl1/v04/provider_direct.inc) · [Runtime receipt rules](../../runtime/transport/receipt16.py)

An SDK failure, faulted or busy engine, missing receipt, or mismatch denies result release. The controller preserves the owners, allocations and both hardware locks when a submitted transfer has uncertain settlement. In the successful window, all issued batches retired and idle state was verified before the stock module was restored and the service identity rechecked. This experimental route is disabled in the default provider and driver.

## Source identities and offline replay

The replay binds the four arms to the same provider ELF, model, reference, command stream and kernel-image identities. The authorized-source reconstruction and CPU concurrency controls are maintained separately with the driver. The generated private source tar SHA-256 is `5a48eedcb84645a395ddf83b21621960884376f07cbdae872f46b22794f5be6a`. The tested module SHA-256 is `6ca78011300b85c881a1a623ff96fb546d6c43d50ad62609c963680c7bf71171`, with GNU build ID `e9f4f4cd75387766a9eee4ae5a801d81116bef7f` and srcversion `1F175B6CB4A9F1FF372B302`. The loaded stock srcversion before and after the experiment was `8CF75387174F7A3E77321BC`. The private raw journals, addresses, FP32 readbacks and authorized driver input remain in the test archive. [Driver source reconstruction and CPU controls](https://github.com/OpenXPU-Lab/kunlun-kl1-driver/blob/a4a98782f19e2c6761722337fab1dd43fc998a56/FLOW16.md)

```sh
python3 -IB tools/replay_flow16.py --self-test
python3 -B -m unittest runtime.transport.test_receipt16
```

The replay validates the ABBA order and recovery phases, independent provider/root receipt agreement, per-graph transfer counts and byte displacement, timing statistics and the FP32 payload digests. With the authorized original outputs, pass `--compare-npz HOST_0 DIRECT_1 DIRECT_2 HOST_3 --reference-npz REFERENCE` to hash all five directories. The replay negative controls modify a kernel fingerprint, a cross-arm sequence, a host byte count, a numerical digest and the restoration gate.

[Separate driver tail study](https://github.com/OpenXPU-Lab/kunlun-kl1-driver/blob/60774912798988c17574fcb33d4082e923187b81/FLOW16.md) covers 432 rounds at 64 and 128 KiB. The bidirectional API p95 fell from 996.00 to 88.77 µs and from 1,026.56 to 63.87 µs respectively. The short-poll host API intervals overlapped in 8/32 and 7/32 warm rounds respectively. These clocks do not establish concurrent physical DMA execution. No live fault injection was used to validate recovery.
