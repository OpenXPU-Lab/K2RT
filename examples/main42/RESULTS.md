# MAIN42 measurements

All times below come from one KL1 K200 except where explicitly identified as host analysis. The two physical domains serve successive layers of one sequence. Each experiment started with an exclusive lease. Device placement, model quality and performance have separate acceptance criteria.

Use `python3 -IB examples/main42/verify_results.py` from the repository root. The [aggregate ledger](results42.json) contains the actual single-request denominators, interval samples, per-layer totals and medians, transfer sizes, sampled memory, queue deltas and source receipt digests. It excludes model data, activation buffers, API content, identities of people and host settings. The aggregate replay checks arithmetic and file integrity. Independent verification against the original private run requires its controller receipts and SSE logs.

## Applications

* The MAIN41 four-thread steady workload had 117 decode intervals in 38.949 seconds (3.004 sampled tokens/s). Its per-step expert callback mean was 115.65 ms. The separate seven-interval node diagnostic averaged 480.19 ms per step. Recorded node totals averaged 471.62 ms, including 116.05 ms of expert callbacks. Barrier instrumentation and prompt mix differ. Neither a bandwidth limit nor a throughput regression follows from comparing these figures.
* MAIN provided one Qwen4Exp GGUF and the matching BF16 PLE to Strata and the graph on Linux. A first extended run stopped in layer 39 during Chinese generation when an intermediate fell outside the fast encoder input range. The failure is retained. The recovery arm verifies the signed peak, scale and ties-to-even zero code of small values. It rejects an unsafe transformation. The affected H buffer alone adds 16,384 bytes of upload per repaired call.
* Run B exercised 20 routed layers with CPU graph diagnostics enabled. The added IQ2_S layers 3 and 28 and IQ3_XXS layer 37 each ran 236 times using split Gate/Up banks, live IDs, 52 launches and one wait. Together their three medians totaled 43.30 ms per full step. The other 17 layers kept their original four waits. Five short requests returned the expected anchors. The measured 2.456 decode tokens/s is specific to these short requests.
* In B, 4 of 15 decoding token embedding reads took 112.76–113.65 ms, with one process major fault during each read. The other 11 totaled 53 microseconds. PLE gathers totaled 90.44 ms over the prompts and decoding steps with zero observed major faults. Process counts do not establish which storage device serviced a page. Within the 13 prefill graphs, 36,320 of 68,368 expert slots could form groups of four by layer and expert, 20,176 groups of eight counted by slots, 6,736 groups of sixteen counted by slots and zero groups of 32. These are independent opportunities, not achieved speedups.
* Run C used four threads, no KV prefix reuse, the 17-layer recovery path and an 8192-slot context. Startup to API ready took 120.15 s. Of 15 requests, the three 40-token runs gave 2.977 decode tokens/s. The English and Chinese 128/256-token runs delivered all 768 requested content tokens. The shorter outputs exactly match the first 128 IDs of their longer counterparts. The 764 decode intervals gave 3.307 tokens/s, prefill 5.973 tokens/s, median time to first text 15.81 s, and P50/P95 text-token intervals 295.0/348.8 ms. Five small-value repairs were observed. A repeat of the 40-token English request yielded identical IDs. Both two-turn dialogues gave the expected city and country.
* Run C **failed the strict retrieval quality gate**. At 128 input tokens both responses contained the two requested codes but added labels. At 512 tokens the 12-token cap cut both responses off before both codes appeared. The exact gate remains unchanged. Across the run the engine reached 336,801,792 bytes of swap. The HBM sample peaks were 7,932,215,296 and 7,680,557,056 bytes. Neither the allocation size nor successful process exit establishes context quality.

## Decoded expert weights in the running graph

Runs D and E used the same 17 IQ3_S layers, four CPU threads, 4096 context slots, text prefix reuse and a local overlay for 32,768 embedding rows (134,221,824 additional bytes). E also kept the last eight decoded expert slots per layer. The two independent server starts took 120.29 and 120.00 seconds to API readiness. The following comparison excludes startup and D's additional 2048-token trials. The verifier checks that the 11 remaining prompts have matching lengths, prefix counts, output lengths and sampled ID digests.

| Metric across the 11 matched requests | D | E |
|---|---:|---:|
| Prefill, 893 computed tokens (tokens/s) | 5.808 | 6.672 |
| Decode, 203 sampled intervals (tokens/s) | 3.118 | 3.556 |
| Mean time per decode interval (ms) | 320.68 | 281.21 |
| P50 / P95 between content tokens (ms) | 303.98 / 439.68 | 266.44 / 416.51 |
| Median time to first text (s) | 5.289 | 4.647 |
| Total request wall time (s) | 218.966 | 191.022 |

All 11 requests completed faster in E. The 14.0% higher decode rate and 12.8% shorter request total describe one ordered comparison. The runs did not alternate, and storage and system cache state can change. The three steady 40-token requests alone reached 3.068 and 3.586 tokens/s. The 128/256 generation measurements above belong to C.

E recorded 45,959 hits in 142,264 expert lookups. It skipped 91,918 launches and issued 832,798 (304,374 and 528,424 by domain), with 71,132 waits. Both sets of eight hardware counters reconciled. Measured hot transfers totaled 146,849,216 bytes to device and 1,080,068,288 back. Two tiny-value events occurred. Sampled device peaks matched C. Engine RSS peaked at 7,130,566,656 bytes and swap at 234,999,808 bytes. The engine reported 54,323 major faults. The deployment still experiences host memory pressure. These trials do not isolate the effect of the embedding overlay.

D measured first-text times of 324.36 and 5.49 seconds at 2048 input tokens with 7 and 2016 prefix tokens reused, respectively. The second response denied that the requested records existed. All six D retrieval responses and four E retrieval responses missed the exact target. Shorter answers sometimes returned the codes with extra labels. Both multi-turn dialogues still passed. The matched IDs demonstrate parity for these samples, including the failures. Longer prompts, stable 5 tokens/s and multi-row Q8_K device prefill remain open.

## Single-domain diagnostic controls

The following real expert calculations use preselected routes and activations. Timings include submission to final wait with weights resident. They exclude routing, the rest of the model and service overhead. For a segmented diagnostic each group ends in its own wait. The percentages below divide by the sum of diagnostic medians. They are not pure device clocks.

| Experiment | Contract | A to B (ms) | Evidence |
|---|---|---:|---|
| MOE24, L3 | IQ2_S and Q8_K, Fold21 | 9.503 to 6.559 | Only MAC17 changed to MAC23, six paired wins |
| MOE25, L7 | IQ3_S and Q8_K | 6.611 to 1.783 | Only 16 decode launches omitted, six paired wins |
| Dense05, L7 shapes | Requantized Q4_0 with split A8 | 1.305 | Four hot runs, 61 launches and one wait |

MOE25 reused the W/S/D bytes produced and verified by A for all eight experts. Its ten-stage diagnostics sum to 6.735 ms. Decode accounted for 4.855 ms (72.09%), SDNN 0.666 ms (9.89%), correction 0.805 ms (11.95%) and encoding 0.333 ms (4.94%). The remaining time is SwiGLU and ordered combine. This establishes the value of avoiding decode on a hit. Keeping all expanded expert banks would exceed the deployment budget. The 3.71× ratio assumes every lookup hits.

Dense05 used the same L7 IDs and shapes. Eight Gate/Up and Down partial-product medians were 516.130 and 207.462 microseconds. The effective Q4_0 weight rates were 18.285 and 22.744 decimal GB/s. These exclude activation encoding and partial reduction. The 10.845 GB/s full chain required 30.9% more compressed weight bytes than IQ3_S and its output differed by 16.92% in relative L2. It is a shape control only. Do not substitute this model or extrapolate a large dense MLP rate.

Dense04 on the real K2048 N512 Q5_K slice measured 1.418 ms for the MAC17 and fold path including preparation and transfers versus 0.0925 ms for CPU. Retain the CPU path for that candidate. See the [independent Dense records](../../tensor/kl1_dense_m1/MAIN42.md).
