# KL1 nearest-even activation encoding and W17 projection measurements

These measurements cover resident projections. They do not measure a model request. The [kernel contract](../../tensor/kl1_hpc_exact/README.md) documents how to lower the two supported representations. It also specifies invalid input handling, temporary storage and the arithmetic proof. Use the [isolated pack and joint ledger](hpc-exact.json) for changing just the encoder, and the [W17 ledger](hpc-match17.json) for changing both the encoder and row grouping. A separate [first T4 experiment](hpc-four.md) holds the old integer packer fixed.

## Original W17 geometry

A issues the W17 three-digit T2 pack and product twice. B issues the new CL pack followed by the existing three-digit T4 SDNN product. Both run the same arithmetic on the same input, with the same K32 scale planes. There is one terminal wait per arm. Values below are PD0 medians in microseconds, followed by median paired speed ratios for PD0 and PD1. Each row is confirmed on both domains sequentially. The lower bound is the smaller of the two stratified 95% interval endpoints on the lower side. All per-order medians, measured durations, identities and HBM samples are in the ledger.

| Layer-zero projection | N | K | Pitch | T2 twice µs | T4 µs | PD0 | PD1 | Lower bound | Worst row relative L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K + V | 512 | 2048 | 512 | 1063.39 | 219.78 | 4.837× | 4.846× | 4.804× | 1.76e-6 |
| Q | 2048 | 2048 | 2048 | 1357.04 | 480.01 | 2.827× | 2.830× | 2.819× | 1.85e-6 |
| FFN gate | 6144 | 2048 | 6144 | 2229.48 | 1173.79 | 1.899× | 1.900× | 1.899× | 1.58e-6 |
| FFN up | 6144 | 2048 | 6144 | 2229.19 | 1173.68 | 1.899× | 1.898× | 1.895× | 2.31e-6 |
| FFN down | 2048 | 6144 | 2048 | 2215.90 | 1214.56 | 1.825× | 1.825× | 1.824× | 2.27e-6 |

Each confirmation used four held-out rows from the recorded 28-token MiniCPM5-2B Q8_0 prefill input. Reconstructed layer-zero activations use the model oracle, with K, V and layer output checked against the archived original and FP32 gate/up checked against saved activations. These are replayed real projections. Their input values may differ from an online device graph. Screening starts at offset 0. Confirmation starts at 16 for the first four projections, 20 for down, with the same original weights. K + V concatenates the two recorded fragments along N. Gate and up share an activation, with distinct weights. Do not multiply these component speedups or infer a token rate.

Protected readbacks include 80 screen and 520 confirmation outputs. Independent reconstruction undid the W/S permutation, matched the Q8_0 digest, and evaluated both the FP32 ordered result and the unencoded FP64 dot products. Each result matched the ordered FP32 bytes. Separate dual-domain diagnostics injected infinity into the second token, checked its error record and zero output, and retained the other tokens. The 1,560 confirmation launches were fully attributable. No payload transfer, allocation, binding, image upload, profile or output verification occurs inside the timed interval. Timing starts at host submission and includes queueing and the final wait. The board was exclusive with only one PD active at a time.

| Geometry | W+S bytes | A+metadata bytes | Recorded joint arena bytes | Maximum sampled active PD bytes |
|---|---:|---:|---:|---:|
| K + V | 1,114,112 | 33,792 | 1,200,384 | 1,966,080 |
| Q | 4,456,448 | 33,792 | 4,591,872 | 5,373,952 |
| Gate or up | 13,369,344 | 33,792 | 13,635,840 | 14,417,920 |
| Down | 13,369,344 | 100,352 | 13,637,888 | 14,417,920 |

The joint arena includes both test arms. The HBM samples include owner overhead and may miss a transient peak. The SDNN high-water offsets for L1D are 65,536 B at K2048 and 196,608 B at K6144. L1W and L1E reach 49,152 and 199,680 B respectively. Do not assume spare L1D space for down. No HBM transaction counters were used.

## Encoder isolation

The [encoder ledger](hpc-exact.json) uses the original Stream16f product for M=1 and original T4 product for M=4, holding the product fixed across the two arms. The first arm uses each product's original integer CL encoder. The second uses FP32 bias addition and disjoint K32 writes on more workers. M=1 has two signed digits and M=4 has three, which have different accuracy contracts. The Q input here is the earlier archived normalization fixture. Use the W17 table above for exact graph geometry and corpus. The generated K4096 test repeats the same input in a fresh window.

| M | Projection | G=K/32 | Pack PD0 µs A→B | Joint PD0 µs A→B | Joint PD0 | Joint PD1 | Worst relative L2 |
|---:|---|---:|---|---|---:|---:|---:|
| 1 | Q | 64 | 368.82→109.04 | 532.01→258.63 | 2.058× | 2.063× | 2.40e-4 |
| 4 | Q | 64 | 490.59→115.25 | 856.13→479.53 | 1.785× | 1.785× | 1.85e-6 |
| 1 | Down | 192 | 417.54→114.49 | 845.63→542.34 | 1.559× | 1.557× | 2.22e-4 |
| 4 | Down, pitch 2176 | 192 | 529.98→146.61 | 1582.69→1214.04 | 1.303× | 1.304× | 2.26e-6 |
| 1 | Generated, N2432 | 128 | 440.85→113.94 | 781.06→453.42 | 1.723× | 1.766× | 7.02e-5 |
| 4 | Generated, N2432, pitch 2688 | 128 | 540.96→126.78 | 1374.28→973.10 | 1.412× | 1.412× | 5.80e-7 |

The pack-only ratios range from 3.385× to 4.299×. Do not subtract medians to estimate isolated product time. The 47 paired cases include 1,616 trials and 3,952 full protected readbacks. Encoded bytes and metadata match, including unused space. The independent FP64 check applies to active output elements. The one-stage design reads 4096 bytes per worker even when it emits a single K32 group. For M=1,K=2048 this is 262,144 logical source bytes for an 8192-byte tensor. A separate partial-maximum stage can reduce repeated reads. This transfer count describes the code, not physical traffic.

## Reproduction and admission

| Stage | Code SHA-256 | ELF SHA-256 |
|---|---|---|
| Native CL pack | f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97 | 89516e6a575ed4460d81ee54ee636181489b02d1e56b7ff943bd0cc7367f6f61 |
| T4 product | 72e1841ce9d1d421c817a3472a9d844ca435c3f90332c9e8d7bd52f592613eca | e096f258aaeff00e15ab9aae322e4e27d8db3ccd06c35966054e48befe5534ef |
| Stream16f product | f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1 | 6fc431b6cac6e6e673450c290d415e7f3786b892e7a0f54bb71456a31b024ee0 |

Dual cold builds of the native pack match. Linked replay uses a 4352-byte frame, checks all worker paths for admitted samples, and rejects 27 malformed configurations with zero DMA. The earlier controller preflight that relied on an absent Python catalog field stopped with zero launches. Its failure and independent idle verification are retained separately. None of these kernels changes the installed runtime or any default route.

~~~sh
python3 -B -m tools.hpc.replay docs/research/hpc-exact.json docs/research/hpc-match17.json
python3 -B -m unittest tensor.kl1_hpc_exact.test_exact tensor.kl1_hpc_exact.test_quad tools.hpc.test_exact_ledger
~~~

Use [the original statistical contract](hpc-four.md) for the paired estimator, order stratification and 4,000-resample intervals. Each confirmation includes 24 positive pair IDs after verification and warm-up. These intervals describe within-window variation on this card. The public replay verifies the complete published inventories, recomputes statistics and checks observed counts and known image identities. The private device logs and tensors remain necessary for independent hardware attestation and raw byte reconstruction.
