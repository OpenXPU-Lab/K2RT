# QSA D256 attention component

This source-only example shows a three-stage QSA attention candidate for one sequence, D256, 16 query heads and two KV heads. The physical key panel has 32 positions and the test uses eight causal rows. The same community CL SIMD8 matrix implementation serves QK and PV, with a masked softmax between them. The synthetic example verifies an original causal mask and a second mask that drops one four-token pool on the last row.

The test generates synthetic Q, K and V, rounds K/V through binary16, widens them to FP32, and checks the unchanged CL sources with a CPU DMA/SIMD shim and independent FP64 reference under UBSan at O0 and O3. The kernel numerics use FP32 accumulation and a 1/16 softmax scale. The synthetic check exercises numerical and layout contracts. QSA indexer scoring, real sparse eviction and graph integration require independent validation. No accelerator timing is claimed.

## Linux verification

    bash test.sh
    bash build_images.sh COMMUNITY_CHECKOUT XTDK_TGZ NEW_OUTPUT

The second command takes the original UnagiDojyou/kunlunK200_lib checkout at commit 6c71021078922324176dfb38540399474d442a65 and the external native x86 XTDK archive at SHA-256 494086d47f284e7756a0f2303a1d1cd79df11455081eb7448fe485e2b90b7e3c. It checks the original source bytes before building and verifies each ELF, raw image, entry and zero-padded loader against images.json. The loaders are output separately. Models, trace bodies, SDK, driver, testing credentials and generated device images are excluded.

## Native launch layout

The two images use the CL engine, 4 clusters × 16 cores, PC zero. Each launch has four pointer arguments. Follow Native17 owner admission and keep all buffers and launch descriptors live until completion.

| Stage | Argument order |
| --- | --- |
| QK | score, K, Q, QK config |
| Softmax | probability, score, mask, softmax config |
| PV | Y, V, probability, PV config |

Each config uses the 160-byte community struct. The example pads its allocation to 192 bytes. K is stored as [KV head, key slot, D], Q as [query head, query row, D], V as [KV head, D, key slot], and score/probability as [query head, query row, key slot]. Use an FP32 mask with zero for allowed slots and negative infinity for disallowed slots. Key padding must be masked. Y is [query head, query row, D]. synthetic.py constructs the concrete strides and views.

Unchanged community kernel code is covered by kernels/LICENSE.upstream. The host test and verification scripts use the K2RT Apache-2.0 license.
