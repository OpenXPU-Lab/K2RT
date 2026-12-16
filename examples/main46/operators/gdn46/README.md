# K200 M1 GDN projections and resident step assembly

The [BF16 fix](../gdn46/SMALL.md) changes the shared d46ba binding. Rebuild the graph with the current manifest. The earlier diagnostic in evidence.json used the previous image. The [optional SIMD8 fold](../simd46b/) preserves all existing tensor layouts.

[Native17 command builder](CHAIN.md) · [Image identities](images.csv) · [Three-step diagnostic](evidence.json)

The two projections share one caller-owned Native17 stream with the four GDN middle commands. One F32[2048] token supplies both front branches. The owner binds each symbol once, leases validated storage, and issues one tail wait before committing the new state and history. These adapters allocate no device memory, schedule no transfers and issue no waits. Keep each live view 256-byte aligned. Use the owner's physical address, HBM aperture, alias, residency and version checks in addition to the allocation-relative checks here.

| Launch | Origin and contract |
| --- | --- |
| d46enc | [F32 to Q8_K](encode.xpu) uses the first signed absolute maximum, binary32 -127 / peak then 1 / inverse, and nearest-even digits. It writes a padded W13 row, replicated K32 sums and gains. |
| d46ew | [Dense08 W13 EW](../../../main45/operators/dense/w13ew/) computes Q4_K K2048 × N12288 with the unsigned affine reduction. Use only its ordered image. |
| d46ba | [BF16 projection](beta.xpu) rounds F32 to BF16 nearest-even, then uses the 32-lane GGML FP32 sum tree. Rounded activation magnitudes may reach zero through 2^16 including subnormals. Weight magnitudes are zero or in [2^-48, 2^16]. Reject out-of-domain inputs before publication. |
| middle | Supply the four mainline kernels for convolution, packet, recurrence and gating. QKV occupies bytes [0,32768), Z occupies [32768,49152). The first 32 of 64 BF16 projection results are beta logits, the rest alpha. |
| d46quant and d46out | [Dense11 Q6 provider](../../../main45/operators/dense/out46/) takes the current F32[4096] middle output and writes F32[2048]. Community K16 positive gain and nearest-away activation rounding differ from the GGML signed Q8_K contract. |

## Reproduction

1. In a clean K2RT checkout, mount the checkout as /src, this directory as /candidate, an admitted toolchain package as /pkg/sdk.tgz and an empty output as /out. Run `bash /candidate/build_kernels.sh`. This builds the two new CL images twice and checks the raw, ELF and padded loader hashes. Supply the other three images from the existing W13 EW and Q6 providers. Compare their symbol, hashes, sizes, PC and grid with images.csv before registration. The linked symbol offset is 4, the loader starts at 0.
2. Use the original GGUF tensor bytes. Call [k2rt44_pack_q4k_w13_ew](../../../main45/operators/dense/w13ew/pack.h) for low and meta, retain BF16 rows unchanged for baw, and call [k2rt44_pack_q6k_out_onchip](../../../main45/operators/dense/out46/pack.h) for w and scale. The five resident weight planes total 26,869,760 B. The 15 endpoint views total 27,232,576 B before alignment gaps. Loader payload is 32,320 B. Refer to [dense46.py](dense46.py) for all exact sizes, parameter kinds and order.
3. Put compiler.v04 and the mainline gdn_middle module on PYTHONPATH. Run `python3 -B test_compose.py` for both PDs, both state directions and invalid views. Use `compose.sizes(dense46, gdn_middle)` for the allocation plan. Use `compose.step(dense46, gdn_middle, views, caps, pd)` for nine launch records, then append the owner's wait. Alternatively insert the middle records in slots 3 through 6 of the C builder output. C host tests and dependency headers are described in CHAIN.md.
4. With NumPy, run `front_reference.front(x, raw_q4k, raw_bf16)` independently on each original token. Compare q, sums, gain, qkvz and ba as bytes. For the back comparison, supply the actual post-gate readback to `oracle46.back(mid, w, scale)`. Compare returned q, asc and y to aq, asc and y. The original GGML output is a second, cross-contract check. An isolated historical mid cannot establish stateful correctness.

The diagnostic used three captured layer-zero tokens with continuous on-device history and recurrent state on PD0. All 36,864 QKVZ, 192 control and 6,144 output words matched the corresponding ordered references. Peak output relative L2 versus the original GGML graph was 2.814e-7 or less. Graph intervals include a tail wait. They exclude input staging and diagnostic readbacks. These measurements cover one attention block with fixed inputs and do not establish full-model throughput. Only aggregate evidence and source are distributed. Replaying the numerical result requires the same locally supplied weights, activations and validated provider images.
