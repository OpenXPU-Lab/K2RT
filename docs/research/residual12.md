# Mixed-precision residual graph on K200

One K200 domain ran six quantized projections in a residual chain. The weight widths were 4, 8, 4, 4, 8 and 4 bits, with signed A8 activations, FP16 weight scales and FP32 residuals. Both policies issued six projections, seven row transforms, one terminal gather and one wait, and transferred equal byte counts per request. The shared-scale policy used the proved integer-accumulate route for five projections. The third projection retained ordered accumulation because its K32 groups deliberately had different scales. [Residual fixture](../../examples/networks12/residual.py) · [Exact scale proof](../../compiler/v04/reduce11.py)

The two qualification cases used four requests each. The study used three shapes, each with four separate 96-request processes in ordered, shared, shared, ordered sequence. Every request in a case used the same deterministic input. Timing starts at the synchronous request call and includes input upload, graph execution, terminal synchronization and output readback. It ends when the call returns, before the byte comparison. All 14 recovered device outputs matched the CPU reference byte for byte, and their timing logs matched the controller receipts. The replay regenerates the reference using integer units of 2⁻¹⁰. [Published measurements](residual12.json) · [Replay and controls](../../tools/replay_residual12.py)

| Rows × width | Ordered median (µs) | Shared median (µs) | Pooled median change | L3 bytes saved |
| --- | ---: | ---: | ---: | ---: |
| 4 × 64 | 761.068 | 758.112 | −0.39% | 1,280 |
| 16 × 128 | 1,385.127 | 1,368.716 | −1.18% | 3,840 |
| 32 × 64 | 944.384 | 937.676 | −0.71% | 1,280 |

The table pools 190 observations per shape and policy after removing each process's first request. The shared-scale median was lower in both ABBA comparisons for each shape. For 16 × 128, the two changes were −0.75% and −3.20%. The measured latency differences are small and apply to these fixed synthetic cases on the recorded stack. The L3 reduction follows from replacing five per-group scale planes with one FP16 scale per column. [Published measurements](residual12.json)

Run `python3 -B tools/replay_residual12.py --self-test` from the repository root to regenerate the output hashes, verify counters and recompute the table.
