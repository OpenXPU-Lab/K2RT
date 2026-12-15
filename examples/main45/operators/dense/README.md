# MAIN45 Dense operator candidates

[简体中文](README.zh-CN.md)

These four fixed-shape operators use the existing MAIN41 Native17 owner. They are opt-in source examples. The single-projection device results below retain the CPU route as the default. The device comparisons include input preparation, transfers, launch and completion; the host ABI mocks independently exercise the packaged owner source.

| Candidate | Path | Same-window measurements |
| --- | --- | --- |
| [Dense08](w13ew/dense08/README.md) | Q4_K W13 fused EW, K2048 × N12288 | CPU4 0.966 ms, K200 1.125 ms; 144 pairs |
| [Dense09](w8stream/dense09/README.md) | Q8_0 W8 expanded half-scale stream, four tested projections | CPU4 66.7–151.7 µs, K200 120.8–279.7 µs |
| [Dense10](w13q5/dense10/README.md) | Q5_K W13/K4 for QKVZ and Out | CPU4 1.159 / 0.400 ms, K200 7.549 / 2.640 ms |
| [Dense11](out46/dense11/README.md) | Q4_K and Q6_K GDN Out, K4096 × N2048 | CPU4 0.416 / 0.550 ms, K200 1.000 / 0.706 ms |

## Linux build

```bash
CXX=g++-11 bash test.sh "$K2RT_ROOT"
for candidate in w13ew w13q5 w8stream out46; do
    bash build_kernels.sh "$candidate" "$KL1_SDK_TGZ" "$OUTPUT/$candidate"
done
bash build_shared.sh "$COMMUNITY_CHECKOUT" "$NATIVE_X86_XTDK_TGZ" "$KL1_SDK_TGZ" "$OUTPUT/shared"
```

Create `$OUTPUT` first. The CPU test stages pinned Native17 headers and builds and tests the four archives and their pack dependencies at O0 and O3 with UBSan. The device build cold-builds each of ten candidate programs twice, checks ELF and raw identities, and writes verified loaders under each new output's `admitted/`. `images.csv` gives the exact engine, entry point, grid, arguments and padded length.

The external KL1 source package SHA-256 is `ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a`. The external native x86 XTDK SHA-256 is `494086d47f284e7756a0f2303a1d1cd79df11455081eb7448fe485e2b90b7e3c`. Provide the [community checkout at 6c710210](https://github.com/UnagiDojyou/kunlunK200_lib/tree/6c71021078922324176dfb38540399474d442a65) for the unchanged shared images. The W13 image uses the emulated ARM compiler from the KL1 package. The two Q6 programs use the native x86 compiler. Verify the shared ELF/raw/padded identities before binding. `build_shared.sh` emits raw outputs for those shared images. For deployment, pad each raw binary with zeros to the bound `loader_bytes` in the corresponding manifest or use already verified shared loaders.

## Owner integration

- [W13 EW](w13ew/README.md) and [W8 stream](w8stream/README.md) perform their own single wait on the borrowed session.
- [W13 Q5_K](w13q5/README.md) and [Out46](out46/README.md) submit asynchronously. The caller waits once on the same PD, then calls complete before publishing Y.
- Pack Q4_K/Q5_K affine data with [w13/affine.h](w13/affine.h), W8 with [w8k32/pack.h](w8k32/pack.h), and the Out46 Q6 planes with [out46/pack.h](out46/pack.h).

The owner must authenticate the images and the source and generation of each view, and reserve writes for the lifetime of the operation. Host utilities do not require a device or model. No SDK, runtime, weights or generated device images are bundled. Apache-2.0 source is covered by [LICENSE](LICENSE); the community W13 and Q6-derived helpers retain the [MIT notice](upstream/LICENSE) and their in-source notices. Aggregate measurements are scoped to the reported fixture and contract.
