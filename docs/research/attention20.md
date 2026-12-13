# Calibrated KL1 prefix attention

The public graph API in `compiler.v04.attention20` dispatches two linked CL images on one physical domain, with one terminal wait. Call `Portfolio.select` with the request, the six resident views `(q, k, v, metadata, scratch, output)`, their allocation capacities, and the device limits. The result comes from the mainline `compiler.portfolio.Registry`. `prepare` verifies both image identities, binds the selected kernels, and prevalidates the chain against the runtime. Call `Native.execute(prepared.commands)` to run the graph.

Each offer uses 24 observed warm intervals on the requested domain from [the D128 round ledger](hpc-dot.json) or [the D32 segment ledger](hpc-segments.json). The registry scores their upper median. The offer's capacity is the full supplied allocation inventory per domain, including live-through storage. The selected route records its evidence and requires the KL1 four-cluster, 16-core CL capability. The interval covers resident submission and the terminal wait. Host tensor conversion and transfers have their own cost.

| Contract | Queries / active Q heads / KV heads / logical slots / physical pages / paged | Prefix lengths | Routes |
| --- | --- | --- | --- |
| `ORDERED128` | 1 / 1 / 1 / 2048 / 135 / yes | 1824, independently held-out 1863 | Tiled control and vectorized four-accumulator QK/merge, both with 64 segments |
| `ORDERED128` | 1 / 4 / 1 / 2048 / 135 / yes | 1823, independently held-out 1864 | The same four-accumulator comparison with 16 segments per head |
| `ORDERED32` | 1 / 1 / 1 / 4099 / 271 / yes | 4099 | Original padded and compact states, both with 16 segments |
| `ORDERED32` | 2 / 1 / 1 / 16381 / 1055 / no | 16 and 16381 | Original padded and compact states, both with 16 segments |
| `SPLIT64_32` | Either D32 geometry above | As above | Explicitly selects 64 segments and the corresponding ordered merge |

The D128 choice is priced from the 1824- or 1823-token calibration case, even when lowering the held-out length. The D32 rows have their own synthetic shape calibrations. D128 arms A and D preserve every split-state and output word for the same partition. D32 A and B agree after expanding compact states. D32 D uses a different segmentation and has its own linked byte reference and direct FP64 check. The caller selects its contract explicitly. The eight-accumulator D128 path and the D128 striped merge are outside this portfolio.

The ABI has four physical query slots per row and 16 tokens per page. Q and output are FP32 `[queries, 4, width]`. K and V are separate FP32 `[kv_heads, physical_pages, 16, width]` arrays. Metadata stores the live prefix lengths and page table in little-endian 32-bit words. The split and merge also own a guarded scratch region. The holdout harness reads every scratch and output byte, verifies zeroed inactive output, and checks linked and independent reference results. See the [D128 arithmetic record](hpc-vector.md) and [D32 same-count and 64-segment records](hpc-segments.md) for limits and measurement scope.

[`examples.hpc.attention20`](../../examples/hpc/attention20.py) provides `Resident` for a host-controlled allocation and `torch_forward(resident, prepared, q, k, v, metadata)` for eager CPU PyTorch FP32 inference tensors in this page format. Metadata uses `torch.int32` as the bit representation of the page ABI. The adapter verifies the prepared request, arithmetic contract and buffer ABI before uploading inputs. It returns an FP32 tensor with the four physical output slots. The caller owns route selection, device ownership and session lifetime. This entry point implements the explicit prefix-attention contract.

The W17 language-model graph uses Q `[T,16,128]`, two contiguous KV heads, and three independently lowered score, causal-softmax and value stages. Its existing attention remains the applicable route. A page-layout conversion, sixteen-head schedule, and full model accuracy validation would be required before a different operator could replace it.

## Mainline K200 verification

The [mainline ledger](attention20.json) records paired measurements with the mainline replay provider. The earlier component ledgers still supply the registry's estimates. Each row below reports the range across the two physical domains and both actual arm orders. The observed intervals run from resident submission through the terminal wait. D128 holdouts use distinct captured inputs at the same calibrated geometry. The second D32 shape is a separate synthetic case with its own earlier calibration.

| Workload and warm rounds per domain | Same arithmetic contract | Explicit 64-segment D32 contract |
| --- | ---: | ---: |
| D128 one active head, 4 | 1.724–1.811× | — |
| D128 four active heads, 4 | 1.155–1.164× | — |
| D128 one-head holdout, 24 | 1.741–1.743× | — |
| D128 four-head holdout, 24 | 1.162–1.163× | — |
| D32 4099 slots, 4 | 1.042–1.044× | 3.294–3.339× |
| D32 16381 slots, 24 | 1.058–1.059× | 3.790–3.800× |

The 24-round cases have order-stratified bootstrap lower bounds of at least 1.7386× for D128 one head, 1.1616× for D128 four heads, 1.0580× for D32 compact split16, and 3.7856× for D32 split64. The D32 64-segment comparison uses the original 16-segment graph as its control. Its rounding contract differs. Across the completed runs, the largest per-head relative L2 error against the direct FP64 reference was `4.022e-7`, and the largest absolute error was `5.9605e-7`. The eager PyTorch validation copied 2,214,528 bytes to the device and read back 2,560 bytes including output guards. Its returned tensor matched the direct device and linked result byte for byte.

Six windows cover 16 isolated processes, 852 physical launches and 852 readbacks. The admission rechecks repeated the D128 smoke and PyTorch cases on the final source revision and verified the executable XRE mapping before opening the device. Physical pending work, reset counts and allocation pages returned to the idle baseline at the end of each process. HBM samples describe polling observations. A short run may complete its allocation between samples. The exporter independently reads the original queue bytes and every retained output and scratch record. Replay checks published identities and recomputes the reported medians and intervals.

```sh
python3 -B -m unittest compiler.v04.attention20_test
python3 -B -m examples.hpc.attention20_replay docs/research/attention20.json
python3 -B -m tools.hpc.rounds docs/research/hpc-dot.json
python3 -B -m tools.hpc.segments docs/research/hpc-segments.json
```
