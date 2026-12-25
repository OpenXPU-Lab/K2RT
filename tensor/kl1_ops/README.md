# MiniCPM5 FP32 KL1 kernels

The offline XTDK target uses four clusters with a 16-core launch parameter. Workers are the first four core IDs in each cluster, as in the v0.2 KL1 dynamic row kernels. Every HBM argument and every DMA offset is 64-byte aligned. Transfers are synchronous, 64 to 1,024 bytes. The host transport exposes each C ABI as one call over all 16 workers. Kernel image names omit the symbol prefix `k2rt_v03_`.

| Kernel | Argument order | Physical byte spans of pointers in argument order |
| --- | --- | --- |
| `rms` | x, weight, out, T | 8192T, 8192, 8192T |
| `add` | a, b, out, T | 8192T each |
| `silu_mul` | gate, up, out, T | 24576T each |
| `rope_q` | q, coeff, out, T | 8192T, 512T, 8192T |
| `rope_k_append` | past, k, coeff, out, T, P | 1024P, 1024T, 512T, 1024(P+T) |
| `cache_append` | past, v, out, T, P | 1024P, 1024T, 1024(P+T) |
| `attention_scores` | q, k, scores, T, P | 8192T, 1024(P+T), S |
| `causal_softmax` | scores, prob, T, P | S, S |
| `attention_values` | prob, v, out, T, P | S, 1024(P+T), 8192T |

Scalars use unsigned 32-bit words. T is in [1, 28] and P in [0, 131072 − T]. `S = 64 × 16 × T × ceil((P+T)/16)`. Each scores or probabilities row uses head-major order with at most 15 padding words set to zero. Q and output are token-major with 16 heads of 128 elements. K and V are token-major with two heads of 128 elements. Query heads 0–7 share KV head 0 and heads 8–15 share KV head 1. Cache append permits the exact retained alias `past == out`, which skips all prefix DMA. With zero past the caller can supply the valid output address. Other writable overlaps are outside the ABI. No additional global workspace is used.

RoPE implements the MiniCPM5 interleaved rotation. The host supplies one FP32 row per token with 64 cosines followed by 64 sines, derived from the v0.2 FP32 frequency and position formula at theta 5,000,000. A call uploads 512T coefficient bytes once to each participating PD and reuses the rows across layers. RMS fixes epsilon to the model FP32 value 1e-6. Four Newton refinements use an IEEE binary32 reciprocal square-root seed. SiLU and softmax use the historical KL1 range-reduced polynomial for exp of a nonpositive number and flush distances ≥87 to zero. RMS and score reductions use four FP32 sums. Softmax uses FP32 blocks of 16 and handles all-negative-infinity rows as zero. Value reduction visits only causally live slots and sums FP32 blocks of 16. Arithmetic assumes finite activations and finite dot products. Softmax additionally accepts negative infinity.

From an offline compiler container with the source mounted at `/src`, run `bash /src/tensor/kl1_ops/build.sh /pkg /out` for each build. Run `PYTHONPATH=/src python3 -B /src/tensor/kl1_ops/review.py /build-a /build-b /receipt.json` to verify the kernel sections, machine words, ABI, stack frames and DMA sites. The frozen objdump reports an attribute-subsection warning during build. The review independently matches all four-byte instructions to the ELF KERNEL section and checks for residual relocations or unknown instructions.

For same-source CPU replay, run `bash /src/tensor/kl1_ops/build_host.sh /out/libk2rt_v03_ops.so`. The `audit` mode checks every DMA packet against aligned GM spans. Replay the frozen checkpoint and the v0.2 `graph-cpu` fixture with `PYTHONPATH=/src python3 -B /src/tensor/kl1_ops/validate_host.py /out/libaudit.so /model /v02 /out/host.json`. Sanitizer replay adds `-fsanitize=address,undefined -fno-sanitize-recover=all` to the audit library and preloads their runtimes in the Python host.

The operator replay exercised six real layer-0 calls at T=28/P=0 and T=1/P=28–32 and inspected 3,253,248 FP32 words across 107 launches. The largest real layer-0 residual difference was 2.8611e-6. Additional CPU fixtures exercised attention across 512 slots, the 131,072-slot softmax limit and invalid geometry. The context maximum describes the scalar kernel ABI. Resident full-model plans have their own arena capacity. Hardware remains on hold.
