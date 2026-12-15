# MAIN41 measurement notes

## Linux integration

One KL1 K200, two domains with 8064 MiB addressable HBM each, four CPU threads, 7870 MiB reported host RAM. GGUF and BF16 PLE are read from NAS. A local NVMe cache maps 829 tensors in 8,140,701,696 bytes. No model computation runs in the client. Local Strata calls one resident patched llama-server. MTP is disabled. HTTP and engine bind only to loopback.

The hybrid arm ran first. The CPU arm ran next. This is a paired workload comparison with separate process starts, without flushing the OS cache. The original files, cache map, engine hashes, Strata sources, prompts, temperature 0, slot count, four-thread CPU settings and context 256 matched. Each turn replays its full history. No service startup time is included in TTFT. EOS counts as a sampled ID. The first four replies had one visible token and then EOS, so they give exactly one decode interval per request.

| Prompt, prompt tokens | CPU PP ms | Hybrid PP ms | CPU TTFT ms | Hybrid TTFT ms | CPU TPOT ms | Hybrid TPOT ms | CPU / hybrid request ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| English 1, 36 | 78027 | 9849 | 78059 | 9863 | 4872 | 534 | 82920 / 10397 |
| English 2, 63 | 98114 | 10703 | 98155 | 10711 | 3675 | 510 | 101824 / 11219 |
| Chinese 1, 31 | 63428 | 5836 | 63481 | 5842 | 3537 | 303 | 67000 / 6142 |
| Chinese 2, 57 | 108428 | 9519 | 108472 | 9528 | 3531 | 303 | 111993 / 9831 |
| River, 28 | 65002 | 4891 | 65051 | 4898 | 3542 | 369 | 89835 / 7479 |

Raw SSE, timestamps and native token lists were replayed independently. The first four matched on Paris, France, 北京 and 中国 including EOS. The eight-sample river completions diverged at index 1, CPU ID 95761 vs hybrid 117560. Both fragments were truncated. Seven intervals took 2580.305 ms on the hybrid arm, or 2.713 samples/s, with 1.070 samples/s including prompt handling. No speed ratio for the differing decode trajectories. These few prompts cannot establish quality equivalence.

[H3 hybrid evidence](evidence/h3.json) and [C3 CPU evidence](evidence/c3.json) contain public summaries and SHA-256 identities of local raw receipts. The hybrid startup to frontend readiness took 120.685 s including 116.598 s provider residency. CPU readiness took 45.396 s. The CPU reads uncovered expert pages from NAS. Engine high-water RSS was 5,659,725,824 bytes on hybrid and 5,389,172,736 on CPU. Observed engine swap was 0 vs 189,108,224 bytes. Process major faults were 29,904 vs 169,308. The system paged out 7 vs 149,979 pages and paged in 29 vs 133,724. Process read_bytes was 12.26 vs 25.53 GB. These counters do not measure physical NAS traffic. The placement advantage includes avoided faults, I/O and memory pressure. A memory-resident CPU comparison has not been demonstrated on this host.

## Dispatch and resources

H3 observed peak 7564.75 / 7324.75 MiB on PD0/PD1 by one-second sampling. The owner uploaded 7,135,304,576 / 6,888,091,520 data bytes once. The 17 routed layers used 3,665 Top8 rows and 5,244 additional routed rows were explicitly handled by the CPU, including initialization traffic. Layer 39 executed 17 selected rows. The other sixteen device layers each executed 228. All 190,580 launches (71,136 / 119,444) and 14,660 waits checked against owner counters and physical launch deltas. All 16 queues reconciled, both domains were idle and released. Hot H2D was 30,258,240 bytes and D2H was 222,597,440 bytes. No hot weight upload, peer transfer, L3 reservation or per-layer SSH. Host boundary checks still read back Q and scale buffers, the intermediate H and final Y.

The sums of the layer medians for one full 17-layer decode step were 115.66 ms in provider wall time, including 3.35 ms initial encoding, 72.44 ms GU plus SwiGLU, 2.06 ms Down encoding, 34.47 ms Down plus combine, 1.68 ms copies and 0.73 ms validation. Stage spans include actual submission and waiting. They cannot be interpreted as isolated SDNN or CL clock times. The medians include M1 calls from prefill. Even ignoring all CPU work, 10 tokens/s would require reducing this serial service time or overlapping work. Weight traffic fractions alone do not answer which operation to move next.

## Reuse decisions

| Existing asset | MAIN41 decision | Scope |
|---|---|---|
| Rust owner and versioned C ABI, v0.4 resident graph | Keep allocation, lifetime, native bind, launch, wait and failure drain | Isolate the 17-slot provider. Preserve public 16-slot ABI. |
| Compiler, Portfolio and endpoint views | Reuse placement and identity checks, export a frozen placement for this graph | Do not convert component results to automatic prices. Static selection in this example. |
| Dual-domain queues, DMA, peer transport | Keep one owner and ordered queues. CPU graph crosses the ABI at layer boundaries | No implicit P2P. The activation still returns to the CPU. |
| Native W13 MAC, MOE13 | Reuse ID13 banks, lookup, SDNN and grouped encoder | IQ3_S only. MOE20 IQ2_S remains a separate research result. |
| Q4_0, Q4_K, Q8_0, W8A16 and XDNN | Preserve original providers and benchmark contracts | Different layout, precision or activation contract. Do not substitute for an IQ3_S layer. |
| Attention, KV, FlashAttention, GDN, dense heads | Keep upstream Qwen4Exp CPU path | Prior attention contracts do not establish QSA/GDN support. The measured Dense03 Q5_K N512 slice lost to AVX2. |
| llama.cpp, Strata, vLLM | Use upstream graph, tokenization and streaming. Keep vLLM independent | No model-specific runtime in the service proxy. |
| MAIN39/40 reference workers | Keep offline references and original failures for audit | Exclude per-layer transport, poison, full readbacks and CPU reference generation from serving. |

H1 encountered a port conflict before dispatch. H2 captured real replies but the immediate owner retirement observation was busy. Separate checks later reconciled all counts and resources. The original failed status is retained. H3 bounded and recorded the drain before taking the final idle snapshot. No initial H2 throughput or temporary RAM cache is used in the comparison. Public reconstruction uses a path-free plan and a separately linked private provider. Rebuilt ELF identities and deployment-specific grants require a new admission.

## H4 longer generations

[H4 evidence](evidence/h4.json) covers an 8192-token configuration, a 160 + 40 MiB CPU KV allocation and a 63.09 MiB recurrent state. It measures **short prompts**. It does not qualify 8K input, 16K input, or long-running cache eviction.

| Order | Prompt tokens | New samples | Prefill s | TTFT s | TPOT ms | Decode samples/s | Request samples/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blue sky | 39 | 40 | 10.899 | 10.915 | 358.05 | 2.793 | 1.608 |
| Forbidden City | 35 | 40 | 7.092 | 7.102 | 342.17 | 2.922 | 1.956 |
| Blue sky again | 39 | 40 | 6.690 | 6.699 | 298.46 | 3.350 | 2.181 |

All 40 sampled IDs matched between the first and last request. Each reply stopped at the cap. Across the three requests the 117 decode intervals gave 3.004 samples/s. Including prefill and HTTP, 120 samples in 63.664 seconds gave 1.885 samples/s after readiness. The API became ready after 120.016 seconds. These results include real sampling and transport. Repeated input can benefit from the filesystem cache. No CPU pair exists for this suite.

3,833 callbacks, 199,316 launches, 15,332 waits. Peak HBM stayed at 7564.75 and 7324.75 MiB. Engine high-water RSS was 6,217,547,776 bytes. VmSwap reached 339,320,832 bytes. System swap deltas were 647 in and 5,777 out in 4 KiB pages. VmSwap is a point-in-time virtual memory statistic. It must not be added to cumulative swap I/O. Keep the short default until long-context pressure has been measured.

## H5 diagnostic

[Node group sums](evidence/h5-ops.json) are from a separate traced run. Use `profile_nodes.py path/to/llama-server.log` for per-graph detail. Timing spans are thread-zero wall values around CPU work and barriers, including fused operations, device callbacks, possible file faults and thread scheduling. They are not a hardware counter or a throughput benchmark. The startup graph alone includes roughly 117 seconds in loading. The report excludes initialization and prefill.

The final seven single-row graphs sum to 471.62 ms per step on average. The largest groups are ordinary MUL_MAT 148.21 ms, the 17 native callbacks 117.31 ms, CPU routed MUL_MAT_ID 110.63 ms and GET_ROWS 37.32 ms. Within those groups QKVZ is 32.12 ms, the output head 26.16 ms and model.input_embed 32.87 ms. The observed GATED_DELTA_NET recurrence itself averages 6.64 ms. Investigate the tails of embedding fetches, CPU expert access and QKVZ before trying to move small recurrence kernels. The timing sample is too small to separate disk delay from arithmetic. Only activate an alternative after paired end-to-end measurements including its transfers, workspace and numerical checks.

The dense line measured one N512 Q5_K slice at 4.315 ms with a scalar CL implementation vs 0.088 ms on AVX2. The IQ line measured the L3 IQ2_S Top8 at 9.54 ms with a specialized reduction for proven inputs. Neither experiment establishes a win in this full model. New owners, silent CPU retries and unqualified prices are excluded.
