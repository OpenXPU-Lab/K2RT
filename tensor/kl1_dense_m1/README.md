# KL1 single-row projections and GDN recurrence

[Same-shape W13 control](w13/README.md) includes the ACT37 extension, ABI and device ledger.

Research candidates for the MAIN41 borrowed-view interface. No graph registration or default price. The C entry points borrow a live session through `k2rt_dense_binding_v1`, nested inside a composite binding for MAC17. The caller owns image admission, allocations, write reservations and retirement. No SDK files, model weights, credentials or runtime binaries are included.

## Entry points

| C function | Manifest | Shape | Views in order |
| --- | --- | --- | --- |
| `k2rt_q6k_q8k_128_v1` | [q6k.json](q6k.json) | M1 K2048 N128 | weight, x, sums, y |
| `k2rt_q5k_q8k_m1_v1` | [q5k.json](q5k.json) | M1 K2048 N16/512/12288 | weight, x, y |
| `k2rt_q8_0_m1_v1` | [q8_0.json](q8_0.json) | M1 K256 N16/512/8192, K512 N2048, K2048 N512 | weight, x, y |
| `k2rt_q6k_head_m1_v1` | [head_q6k.json](head_q6k.json) | M1 K2048 N128/4096/248320 | weight, x, y |
| `k2rt_hc_down_m1_v1` | [hc_down.json](hc_down.json) | M1 K8192 N260 physical 272 | weight, x, y |
| `k2rt_q4k_m1_v1` | [q4k.json](q4k.json) | M1 K2048 N512/12288 | weight, x, y |
| `k2rt_iq4xs_m1_v1` | [iq4xs.json](iq4xs.json) | M1 K2048 N512/12288 | weight, x, y |
| `k2rt_gdn_recurrent_m1_v1` | [gdn_step.json](gdn_step.json) | one token and sequence, D128 HQ16 HV32 | state_in, input_pack, state_out, y |
| `k2rt_bf16_m1_v1` | [bf16.json](bf16.json) | M1 K2048 N64/128/512 | weight, x, y |
| `k2rt_q5k_mac17_m1_v1` | [q5k_mac17.json](q5k_mac17.json) | M1 K2048 N512/12288 | q, w, p, meta, x, y |

Set operation to `gdn.step.m1` for recurrence and `dense.m1` for projections, implementation to the manifest symbol and numeric_contract to the manifest value. Use the SHA-256 of the exact LF JSON bytes. Pass no params. The adapter supplies K and N for all five-argument images. Physical views are rank two in the listed order, with the last dimension contiguous. Packed inner dimensions count blocks or panels. All HBM spans are exact, disjoint, 256-byte aligned and within the 36-bit aperture with no carry out of the low 32 bits. Only the owner can verify physical placement.

At load, validate raw ELF, KERNEL section and zero-padded upload digests independently, then bind one admitted handle per implementation and PD. The adapter checks both manifest identities. The owner must also check the handle, live generations, content constraints, actual capacities and write IDs in acquire. Return false on any mismatch. The opening thread validates all commands before submission and waits once under v1. No host transfer, allocation, cross-domain copy or file I/O occurs inside the operator. If retire is set, invalidate the destination and drain or retire the session before reuse. Never silently retry a submitted call. See [dense41.h](dense41.h).

## Arithmetic and packing

* Q6 uses raw 210-byte GGML weights and 292-byte Q8_K activation blocks. Every finite half scale is supported. The absolute FP32 activation scale must be zero or in [2^-60,2^60]. Signed int8 activation codes are multiplied by signed six-bit weights and signed K16 scales. The K256 sums are stored as I32. Multiply the two scales in FP32, multiply by the FP32-converted sum and add each block in increasing order, with separate round-to-nearest operations. Eight workers each own 16 rows. The 4096-byte sums view is diagnostic. The separate head implementation has no sums view. It uses the same arithmetic and activation extent. Each worker reads 2304 of the 2336 activation bytes, omitting the last unused block sums. Tiles of 16 rows are assigned in strides of 64 tiles. Full shape uses one launch, with 242 or 243 tiles per worker.
* Q5 uses finite half scales, 176 bytes per K256 block. At load call `k2rt_q5k_pack_n16` on complete rows in multiples of 16. Each panel stores 16 blocks for one K index. The first 48 bytes of each block are unchanged and the low nibbles use XOR 0x88. Weight capacity is unchanged. `k2rt_q8k_pad320` verifies group sums, zero padding on output, codes in [-127,127], and absolute scales zero or in [2^-24,2^16]. Zero scales require zero codes. The exact integer moments include both the high-bit and affine corrections. Subtract the scaled minimum term from the scaled dot, then add each block to FP32 in order without contraction. Workers own 16-row tiles in strides of 64 tiles.
* Q8_0 uses raw 34-byte blocks and signed codes, including -128. Each K32 integer dot is scaled by the product of the two finite FP16 scales in FP32, then accumulated in K order without contraction. Zero output is canonical positive zero. X is one packed row with zero tail to a 64-byte boundary. The supported byte extents are 320, 576 and 2176. Do not pad between blocks. The separate HC down image supports only K8192 N260. Each of 17 active workers reads one 8704-byte X and two 4352-byte stripes per W row. The Y view is exactly [1,272] with layout k2rt.f32.n260_pad272.v1. Its final 12 words are positive zero. Only the first 260 words may enter HC.
* Q4_K and IQ4_XS use unmodified GGUF weights, respectively 144 and 136 bytes per K256. The X contract is identical to Q5. Q4 applies both affine terms in the same order as Q5. IQ4_XS uses its signed nonlinear lookup and K32 scales with an exact integer block sum. Round the sum to nearest-even FP32 before multiplying by the scale product. Accumulate blocks in increasing order. Zero results are canonical positive zero.
* All projections consume prequantized X. The v1 adapter does not quantize or move it. Inputs outside the contract must be rejected before launch. The ordered FP32 sums differ from the AVX2 GGML reduction. Validate downstream routing and generation separately.

* BF16 uses W[N,2048] and X[1,2048] in contiguous little-endian BF16. Encode FP32 X with GGML round-to-nearest-even before admission. Both inputs accept zero or magnitudes from 2^-48 through 2^16 inclusive. Each product is exact in FP32. Sum in 32 independent lanes, then reduce with the four-by-eight GGML AVX2 tree. Use this whitelist for beta/alpha, QSA K/V and index projections only where X and weights satisfy the contract.

## Q5 MAC17 alternative

This implementation requires `k2rt_mac17_binding_v1`. Bind the producer from the separate K2RT revision `1fcbf2ae5f010691b795de306c51bab0e9fa239e`, path `tensor/kl1_iq2s_mac17/product.xpu`, to product. Use the nested producer fields in the composite manifest. Bind the CL image to fold.kernel and the composite digest to fold.manifest_sha256. Both belong to one owner, PD, generation and stream. Select the provider's admitted mixed-engine mode at owner creation. The manifest symbol is the fold entry. Every signature and content check applies to both commands.

1. Load raw K2048 rows through `k2rt_q5k_pack_mac17` in multiples of 32. W is I8 [N/32,32,32,64] with codes 0..31. Meta stores the first 16 bytes of each GGUF block in [N,8,16]. This increases resident weight size from 1408 to 2176 bytes per row. It needs explicit capacity approval.
2. Before the call derive Q [32,32,64] I8 and X [1,8] Q8_K pad320 from the same encoded row with `k2rt_q8k_pack_mac17`. Each of the first four rows isolates its own 16 positions. All other bytes are zero. The owner must confirm both pairs of representations come from the same source and generation. This host packing helper is external to the device operator.
3. Reserve writable P [N/32,32,4,32] FP32 of 512*N bytes in addition to Y. Use rank-two views in the composite manifest. Each W or Q panel occupies 2048 bytes, each P panel 512 bytes. The product writes P and the in-stream fold consumes P before the final wait. Keep P private until completion. Treat a failed submission as terminal, including an error at the second command.
4. The fold combines adjacent exact K16 products into K32, applies the original Q5 scales and minimum correction as integers, then accumulates the eight ordered FP32 blocks. P has magnitude at most 62992. The standalone fold test consumes an independently prepared P fixture. The complete N512 mixed-device pilot measured 1.418 ms versus 0.0925 ms on the CPU. Keep the CPU route.

## Recurrent state

The step takes FP32 state in physical [h,j,i] order with strides [65536,512,4], viewed as [4096,128]. The input packet contains 8256 FP32 words in order Q[16,128], K[16,128], V[32,128], decay[32], beta[32]. Compute decay as expf(g) before this call. Validate both controls in [0,1] and other finite inputs with magnitude at most 2^24. Each V head h uses Q and K head h modulo 16. Two workers per head process 64 rows each. The adapter supplies D=128 and HV=32.

Per row, multiply the previous state by decay to get m. Compute delta = (v - dot(m,k)) * beta and next = m + delta * k. Write next to the disjoint state_out. The independent y view holds dot(next,q) times FP32 0x3db504f3. All operations round separately to FP32 and flush subnormals to signed zero. Dot products use the 32-lane tree in recurrent/gdn_step.xpu. For packed output, place state_out at offset 16384 immediately after y. Each state is 2 MiB. Finish makes the new views available to the transaction. The caller retains the committed state and its matching convolution history until token acceptance. Discard both tentative updates on rejection. The kernel has no sequence manager or history buffer.

## Build and checks

The device build scripts use K2RT tools/kl1 with the repository at /src, the authorized toolchain bundle at /pkg/sdk.tgz and a fresh writable /out. Mount this directory's kernel at /dense for `bash /dense/build.sh` or one of gdn, q8, hcdown, recurrent, iq4proj, bf16 at /candidate for `bash /candidate/build_kl1.sh`. For the Q5 fold mount fold5 at /fold and run bash /fold/build.sh. For Q4_K mount q4proj at /q4 and run bash /q4/build.sh. For the complete head mount headfull at /head and run bash /head/build.sh. Compare the two cold builds and verify ELF, raw and loader hashes. The original XtDK objdump emitted an attributes subsection warning. Independent section, word and relocation checks passed for these images.

Compile dense41.cpp and dense_pack.cpp as C++17 using the admitted 17-argument provider.h and its include directory. Pass the repository include directory for the shared k2rt41_op.h (mount it as /shared for check.sh). The public 16-argument provider is excluded by a compile-time check. For offline tests mount this directory at /op, that provider tree at /native and a fresh /out. Run check.sh with /fixture containing the raw 512-row Q5 slice q5.bin, the corresponding N512.w5 and padded K2048.x8. The owner in test_dense41.cpp is a test double. The source replay in kernel/test_host.sh uses a private /ref directory. The linked model requires the independent admission.py via --guard. No board operation is performed by these tests.


Run `python3 -IB verify.py` from the checkout to check manifest registration and source fingerprints. Add a pair such as `--build q4k /out` to check both ELF and raw image identities, including zero-padded upload size and hash. This is an offline check. The owner still needs to admit the physical launch. The IQ4_XS host test uses hcdown/host at /shim, the real L01 reference at /fixtures and the locally extracted raw matrix under /src/fixture. No fixture is committed.

## Owner interface

Compile graph42.cpp and dense41.cpp as C++17 against the same 17-argument provider. [graph42.h](graph42.h) exposes an immutable lookup and a synchronous MAIN41 dispatch. For a graph MUL_MAT with one activation row, query using logical K and N, the GGUF type and the actual resident weight layout. Keep the selected descriptor until the owner invalidates that model binding. Resolve all three views through the owner. Use the descriptor's storage sizes, dimensions and byte strides to check each actual view. Retain the supplied write IDs, allocator offsets, generation, access rights and domain. A matching shape alone cannot establish content identity.

```cpp
const auto *p = k2rt42_find_projection_v1(k, n, gguf_type, resident_layout);
if (!p) return K2RT41_UNSUPPORTED;
// The owner has already admitted this image and resolved W, encoded X and Y.
k2rt41_stats_v1 stats{};
stats.size = sizeof(stats);
return k2rt42_run_projection_v1(binding, p, views, 3, &stats);
```

* Pin the model, original byte range and destination checksum during load. Q5 requires the equal-size panel transform. Raw Q5 cannot bind. Install the admitted implementation and numerical contract with the exact manifest digest. Reject wrong grids, ELF or padded images. Shape resolution does not load or register any image.
* Only the owner can resolve physical base plus offset. Validate allocation capacity, alignment of at least 256 B, 36-bit range, one low-32-bit aperture per argument and disjoint physical regions. Check the latest read version and reserve fresh writes atomically. Keep all views alive through completion. Never use the slot index as an allocation handle.
* Unsupported before submission permits CPU routing. Treat bad bindings as errors. On failed submission or wait, invalidate tentative writes and retire the session via the owner. Never replay a state update over an ambiguous write. Check numerical status before committing. The three-view path launches once and waits once. The separate six-view MAC17 path queues two commands before one wait. General multi-stage asynchronous graph scheduling remains with the owner.
