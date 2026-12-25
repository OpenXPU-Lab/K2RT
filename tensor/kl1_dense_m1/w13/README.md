# Q4_0 W13 small matrix control

These are same-shape control measurements for the original routed expert computation. Keep the model on its original IQ path. Re-encoding the weights changes the expert output substantially. No SDK, firmware, proprietary image, model bytes or site controller is included here.

## Reproduction identity

The input is Qwen4-35B-A3B GSQ-RCO IQ3_XXS, layer 7, first M1 decode row of the t02 trace. Expert order is 59, 109, 138, 210, 118, 92, 169, 235. Each selected expert uses one K2048 N1024 Gate then Up matrix and one K512 N2048 Down matrix. The control uses the original input, routing weights and order. Decode each IQ3_S matrix to FP32 before using the GGML reference Q4_0 encoder. Compute codes with the FP32 scale and store the scale as FP16. Do not requantize the deployed model.

The weight-only relative L2 change is 10.8065%. The resulting device output matches the Q4_0 dual-A8 CPU arithmetic oracle. Relative to the same Q4_0 weights with FP64 math and original activations, the final Y differs by 0.01244%. Relative to the original MOE13 result the difference is 16.9208%. Replacing only the weights in an FP64 comparison changes Y by 16.9956%.

The control reuses the admitted W13 N64 mode18 SDNN image and Sum mode1 CL image from the community path. The encoder is derived from ACT37 with the two additional widths. The original ACT37 whitelist excluded both. See [the upstream license](LICENSE.upstream). The existing combine image performs ordered SwiGLU and weighted accumulation. Its raw SHA-256 is `8f6999bd58911841980627ae2a5230538fc052f3a2bfe5ed4de8d3249eadbbd4`. [images.csv](images.csv) pins the projection and encoder identities. Use the K2RT source at /src, this directory at /candidate, the admitted bundle at /pkg/sdk.tgz and a new /out to run build.sh for the three encoder images.

## Owner ABI

The synchronous [C entry](owner.h) consumes a pre-encoded activation. It validates all six caller-owned MAIN41 views and both native launches, enqueues W13 and Sum on one stream, then waits once. It makes no transfers. The owner must individually admit the two image identities, check apertures and actual ranges, and bind the weight pair and activation pair to matching versions. Follow the [owner interface](../README.md#owner-interface). P is a reusable private scratch buffer. Discard writes on any failure. The SDK test double covers both shapes, both launch identities, bad metadata, validation failure, partial submission failure, failed wait and unexpected transfer. The device pilot used the existing v04 command interface. It did not time this additional C wrapper.

Set operation to `dense.m1`, implementation to K2RT42_W13_IMPL and the numerical and manifest fields to the constants in owner.h. Let T=N/32 and B=K/32. Each view uses two dimensions, byte strides equal to the second dimension times the storage unit and the storage unit itself, with at least 256 B base alignment.

| Name | Access and type | Dimensions | Unit bytes | Layout |
| --- | --- | --- | ---: | --- |
| w | read Q4_0 | T × B | 512 | k2rt.w13.n32k32.signed-pairs.v1 |
| s | read F16 | T × B | 64 | k2rt.w13.n32k32.scales.v1 |
| q | read I8 | 1 × (4K+1024) | 1 | k2rt.w13.dual-a8.tail1024.v1 |
| params | read F32 | 1 × 16 | 4 | k2rt.w13.dual-a8.params.v1 |
| p | write F32 | T × B | 128 | k2rt.w13.n32k32.scaled.v1 |
| y | write F32 | 1 × N | 4 | row_major.v1 |

Each N32 by K32 weight tile stores 16 adjacent signed nibble pairs by 32 output columns and 32 FP16 scales. The two A8 planes each hold B groups of 64 bytes, with data in the first 32 bytes of each group and zeros elsewhere. Append 1024 zero bytes. The first four FP32 parameters are the primary and residual scales followed by their peaks. The rest must be zero. Activation rounding adds a signed half and truncates, clamped to ±127. Each P value is an ordered FP32 sum of two scaled integer digit products multiplied by the corresponding weight scale. Sum reads scaled P and folds K32 in order. The original IQ3_S path uses Q8_K, unit W13 scales and separate codebook corrections. Its P cannot be interpreted by this reduction.

## Device evidence

[All measured events](results.csv) are in nanoseconds. Run `python3 -IB verify.py` to check the evidence extracts and recompute the medians. Use `--assets DIRECTORY` to also verify five ELF and padded loader pairs. Each arm has one correctness run, one warmup and four timed calls. The five arms run forward, reverse, reverse, forward for the four hot rounds. Each interval includes submission through completion. All parameters and inputs start resident. The P controls use pre-encoded activations. Full includes activation preparation, materialized partials, Sum, SwiGLU, second encoding and ordered combination. All timed arms use one wait. There is no isolated MAC clock. Effective GB/s is logical W plus S bytes divided by elapsed nanoseconds.

| Arm | Launches | W + S bytes | Median µs | Effective GB/s |
| --- | ---: | ---: | ---: | ---: |
| GU first expert P | 1 | 1179648 | 110.170 | 10.708 |
| Down first expert P | 1 | 589824 | 61.488 | 9.593 |
| GU eight P | 8 | 9437184 | 516.1295 | 18.285 |
| Down eight P | 8 | 4718592 | 207.4615 | 22.744 |
| Full Top8 | 61 | 14155776 | 1305.3295 | 10.845 |

One separate eight-wait diagnostic recorded GU encoding, W13 and Sum at 123.862, 512.279 and 94.146 µs, SwiGLU at 71.595 µs, Down encoding, W13 and Sum at 433.441, 203.467 and 63.194 µs, and combination at 62.485 µs. These segments have additional synchronization. Do not subtract them from the single-wait median. Single-expert samples vary from 84.852 to 126.458 µs for GU and 46.551 to 76.624 µs for Down.

The 31 events total 535 PD0 launches and 38 waits. PD1 issued none. Bound HBM was 20.625 MiB on PD0. Validation included 1674 guarded reads with zero mismatched bytes. Total data transfers outside dispatch were 117965152 B H2D and 1087928384 B D2H plus code transfers of 27072 B each way. These are diagnostic transfers. The resident timing excludes loading, host transfers, validation, routing selection and shared experts. No end-to-end gain follows from this test.

The separate MOE25 control on the same row measured 6.610650 ms for IQ3_S including decode and 1.782973 ms reusing the same decoded WSD. This paired difference is stronger evidence for prioritizing exact panel reuse than comparing Q4_0 and IQ3_S across windows. Re-encoded Q4_0 has a different accuracy contract and 30.91% more stored weight bytes.

| Private evidence | SHA-256 |
| --- | --- |
| Dense05 design | 1d87dde4e01d3ff8be689193ee7717865ffdbaf42a92db6b9b87db29243ffd38 |
| Dense05 report | 1d400119bbdbef1d0a97a5ffcbb26193f7059c721698415c1de6333f16cd3663 |
| Dense05 replay | ef17081e557a3b96ca7fe9fff2700f5ca667278aa8362f119e6a8e35fa9c0e1b |
| MOE25 replay | ff99d0b1d66ce71020475b27edc71db705be1f1031cc245acef72e7a923738ba |
