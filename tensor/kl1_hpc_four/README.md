# Four-token W8 projection

The CL packer encodes each token and K1024 slice into three signed INT8 digits and one zero row. The SDNN product uses the existing N32-major W8 codes and original FP16 K32 scales. Four tokens share each weight load. The two K512 units of a slice share their digit accumulators. The first unit starts the left fold at K32 group 0. The second adds groups 16–31 before reconstructing the three digits and adding the completed slice to the output accumulator. The arithmetic order matches the two-token three-digit control.

Use `tensor.kl1_hpc_four.contract`. `pack_spans((4, groups))` returns source, activation scratch and metadata extents in bytes. `product_spans((4, n, groups, pitch))` returns activation scratch, W8, scale, metadata and output extents in bytes. `groups` is K/32. Use the existing `prepare_stream_weights` with mode 16. Physical N is a multiple of 128 up to 6,144. The FP32 output pitch is a multiple of 128 and is at least N. K is a multiple of 1,024 up to 6,144. Only use geometries with matching evidence.

`lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities)` emits PACK and PRODUCT `Launch` records under one owner. The owner must order CL completion before SDNN reads the pack buffers. Use `catalog(image_dir)` and `engines()` to bind the reviewed images to their respective engines. Keep all views alive through completion. Each slice has a 64-byte metadata record at `(token * (groups // 32) + slice) * 64`. The first word is the signed exponent and the second is the pack error. Check every error word after completion before accepting output. A rejected slice causes the SDNN product to zero its token's entire row. Live output width is N and gaps use the caller's pitch. The caller owns tail routing when the request has fewer than four rows.

`packed_reference` returns exact packed activation and metadata bytes. `reference.project_reference` uses NumPy and the original row-major GGML Q8_0 bytes to provide an ordered FP32 result and a direct FP64 result for every live output. It accepts padded columns when their original blocks are supplied. For subnormal and signed-zero device behavior, use the admitted device comparison as the evidence boundary.

## Rebuild and check

Mount the K2RT checkout read-only at `/src`, the pinned SDK archive at `/pkg/sdk.tgz` and an empty output directory at `/out` in the disconnected build container.

```sh
bash /src/tensor/kl1_hpc_four/build.sh
python3 -B -m tensor.kl1_hpc_four.proof "$build" \
    --shape 4 128 64 256 --shape 4 2048 64 2048 \
    --shape 4 2048 192 2176 --shape 4 2432 128 2688
python3 -B -m unittest -v tensor.kl1_hpc_four.test_contract
```

The proof binds the source and CL header, checks both complete build sets, decodes every KERNEL word and replays active and rejected launches. It verifies the eight engine timelines, synchronization, the cross-unit EW fold, the complete CL pack bytes and the GM and SRAM bounds. At K6,144, the L1D high-water address is 196,608 bytes per cluster. The L1E high-water address is 199,680 bytes per cluster. Device numerical and performance measurements use the same weight and arithmetic contract and are recorded separately.

## Compact scale experiment

`ew_probe.xpu` contrasts the established expanded-scale multiplication with a vector-scale multiply. Distinct adjacent scale vectors distinguish column broadcast from rowwise addressing at M4 and M16. The checked control and probe emit complete raw FP32 output and verify every input and guard byte after each launch. `ew_probe_run` runs under the existing guarded K2RT owner window. The component uses the same 4×8 launch geometry, with one issuing role. The probe has no performance acceptance target.

```sh
bash /src/tensor/kl1_hpc_four/build_ew.sh
python3 -B -m tensor.kl1_hpc_four.ew_probe "$ew_probe_build"
```

`product_ew.xpu` applies vector scales to the four-token product with a separate image identity. It uses the existing pack image and allocates no additional global memory. Its three compact scale slots and a single group of weighted products reduce the L1E high-water address to 77,824 bytes. The probe's broadcast and device product's full FP32 comparison gate run before interpreting any timing difference.

```sh
bash /src/tensor/kl1_hpc_four/build_ew_product.sh
python3 -B -m tensor.kl1_hpc_four.product_ew "$four_build" "$compact_product_build"
```
