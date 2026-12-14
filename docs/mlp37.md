# K200 resident Q4_0 acceptance

[中文](mlp37.zh-CN.md) · [Input and numerical contract](../tools/mlp37/README.md) · [Layer measurements](research/mlp37.json) · [Residual receipts](research/mlp37-residual.json)

We ran a Qwen2.5-7B-Instruct layer-0 MLP on each physical domain separately. One FP32 activation from the first row of an eight-row capture drove both Gate and Up. The matrices came from the same Q4_0 GGUF file (SHA-256 `3159fb4e91af0cbd1bc0211f0d62af75419a08447b5ae73b899baa5c01135a3c`). M=1, H=3584, I=18944. The model name only identifies the fixture.

| Observed boundary | PD0 | PD1 |
|---|---:|---:|
| Resident graph through final wait | 3.710842 ms | 3.706521 ms |
| Host request including its transfers and checks | 4.672826 ms | 4.684430 ms |
| Paired median difference | 0.958826 ms | 0.980466 ms |
| Sampled HBM peak | 144,048,128 B | 144,048,128 B |
| Earlier synthetic ACT37 control, approximate | 3.721 ms | 3.709 ms |

One warmup per boundary, then four alternating pairs per domain. Host wall clock includes submission, execution and synchronization. No separate device clock was recorded. Input staging and output checks for graph-only runs, full audit downloads, binding, packing and initial upload are outside the hot intervals. The host request transfers 28,800 B in and 14,464 B out including poisoning and status. The difference includes CPU management, validation and driver time. The earlier synthetic test used a different short encoder and different input. These values do not establish a speedup over that test.

The [original community](../tensor/kl1_hpc_mlp32/UPSTREAM.md) encoder produces a shared dual-A8 row in three launches. Gate and Up each use N64 and Sum. One FP32 SiLU × Up and three ACT37 launches feed Down through the 1D N64 extension and Sum. Each replay has 13 launches and one wait. The graph interval has zero host I/O and no CPU tensor fallback. The 114,573,312 B of W/S remain packed and resident. Data and guards use 140,487,680 B and ten images use 40,448 B. The provider requests no explicit L3. Its physical L3 peak is unknown.

Both domains matched 17 reference buffers, including separate rounded dot products, half-scale subnormals, zero signs under the declared convention, the SiLU approximation, and the Down encoding from actual Z. The [sample ledger](research/mlp37.json) retains each timed interval. The initial setup gate counted only 24 data allocations and stopped before any dispatch. Counting the ten resident image allocations separately reconciled the actual 34. The failed attempt remains excluded. Subsequent windows closed all 16 queues and left zero sessions and HBM in use.

## Portfolio and the next operator

A later precision window on each PD registered one verified resident MLP. The upper median of the four complete host requests was 4,683,788 ns on PD0 and 4,687,779 ns on PD1. Each domain used its own evidence. The [route](../examples/hpc/portfolio_mlp37_once.py) compiled and executed that offer. Those values are local to the measured case. No global price table is installed.

A separately admitted [native ROWS region](../examples/hpc/residual37.py) then read the original HBM output handle, with the same owner, generation and offset. It added the actual pre-MLP residual. One launch and one wait brought each window to 14 launches and two waits. All 3,584 FP32 values, codes and status matched. No transfer was needed to convey Y. The first graph still returned its result to the host. The independent endpoint check read 28,672 B, and residual setup and guard checks incurred [separate transfers](research/mlp37-residual.json). This is same-domain sharing without a copy. Physical D2D copies, concurrent domains, and automatic planning of both regions together remain open.

The XDNN wrapper takes host FP16 groups under a different owner. This graph exposes FP32 rows. There is no admitted conversion and tensor import for the same weights, or matched M28, M1 or attention evidence. A five-way comparison requires compatible projection assets, explicit conversion and transfer operators, and a real attention prefix. A single row does not measure prefill, decode, TTFT or TPOT.

## Reproduction

From the checkout root, the following runs without hardware or weights.

```sh
python3 -IB tools/mlp37/metrics.py docs/research/mlp37.json --sha256 6a5c5114beaa3b3c04a114f5a17f64669e7846756f7831d105315285084fd511
python3 -B -m unittest runtime.test_endpoint37 compiler.lowbit.test_panel37 examples.hpc.test_worker37 examples.hpc.test_route37
```

A fresh hardware run requires licensed inputs, an independent reference host with NumPy, the [isolated 17-argument build and admitted images](q4-resident.md#build-and-admission), and an authorized controller. No model data, external runtime, machine grants, raw private archives or prebuilt device binaries are distributed. The original measurement used the SD17 sidecar identified in the ledger and a standard-library packer. The public worker generalizes lock path arguments, adds a capacity check before opening, and reports separate residual allocations in offline mode. The runtime, graph, resident panels and measured images retain their recorded identities.

1. Prepare the [four input files](../tools/mlp37/README.md) under `$A`. Supply your own trusted G, U, D and X hashes. Place each independently admitted loader at `$A/payloads/<role>.bin` and ELF at `$A/elf/<role>.elf`. These commands create a new per-input manifest and check a precision plan without opening a device.

```sh
python3 -B -m tools.mlp37.fixture --inputs "$A" --input-sha "$G" "$U" "$D" "$X" \
  --names blk.0.ffn_gate.weight blk.0.ffn_up.weight blk.0.ffn_down.weight --out "$A/manifest.json"
# Use the printed manifest and independent Y digests below.
python3 -B -m examples.hpc.firstq4_worker --check-only --assets "$A" --elf-dir "$A/elf" \
  --manifest-sha "$MANIFEST" --expected-y-sha "$Y" --case held --shape 3584 18944 --pd 0 --mode precision
```

2. The direct parent controller owns both exclusive file locks, fresh device identity, image admission, timeout, process group retirement and recovery. Check both domains and all queues before and after each case. Execute the same module without `--check-only` in an empty directory, with the three mixed-engine environment switches from the build guide. Pass inherited read-only descriptors via `--locks FD0 FD1`, canonical paths via `--lock-paths PATH0 PATH1`, and `--grants FILE` with the live JSON list of pd, ordinal, pci, model and generation records. Bind absolute library paths and independent SHA-256 values via `--native`, `--owner`, `--xre` and their respective `-sha` options. Fail closed on a missing report, health failure, counter gap, unexpected dispatch, or retained worker. Preserve raw outputs externally with checksums. Never infer permission from an archive.
3. Pin the controller's report digest and the full readback tree for each domain. For the following precision example `$P` denotes the absolute firstq4 directory. Repeat the replay for timing with the new report pin and a separate output file.

```sh
python3 -B -m examples.hpc.replay37 --root "$P" --report-sha "$REPORT" --manifest-sha "$MANIFEST" \
  --expected-y-sha "$Y" --pd 0 --mode precision > precision-replay.json
python3 -B -m tools.mlp37.fixture --inputs "$A" --input-sha "$G" "$U" "$D" "$X" \
  --precision "$P" --report-sha "$REPORT" --manifest-sha "$MANIFEST" --pd 0 --out numeric.json
```

4. Only after both domains pass, schedule `--mode timing` with `--precision-proof FILE SHA` and `--numeric-proof FILE SHA` from the same PD. Keep worker bytes identical across precision and timing. Check all ten launches of the graph (130 device dispatches), readbacks and release.
5. For a new precision window, pass five external pairs of absolute JSON paths and hashes via `--portfolio-precision`, `--portfolio-timing`, `--portfolio-numeric`, `--portfolio-precision-replay`, `--portfolio-timing-replay`. Set `--portfolio-pools HBM0 L30 HBM1 L31` in bytes. Revalidate hardware identity against the original controller records before using this single measured offer.
6. The optional residual probe is restricted to the pinned trace. Use `python3 -B -m examples.hpc.residual37_inputs --trace DIR --q4-gold Y_FILE --image-build DIR --out NEW_DIR` with the captured hidden and projection files, independently computed Y and [two ROWS builds](../tensor/kl1_rows12/README.md). Supply `--residual-assets NEW_DIR` to both the Portfolio precision worker and replay37. The replay checks all ten guarded residual regions before and after execution, including source identity. Without these exact trace assets, reproduce the MLP on your own data and keep the residual claim limited to the published receipt.
