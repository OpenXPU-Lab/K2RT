# Dense Q8_0 projection

Use [plan.py](plan.py) for the two calibrated M28 pack/product/finish chains. The [measurement report](../../docs/research/hpc-dense.md) describes both the prepacked benchmark below and the FP32-input benchmark. The reported FFN down case uses pitch 2176.

This component streams one K1024 slice of activation rows through the four SDNN clusters, reads each resident W8 tile once per request and writes its ordered, scaled digit sums. A CL finish kernel folds the three digits and the K1024 slices into FP32 output. Both components use the four-token three-digit arithmetic. The dense path accepts host-prepacked activations. It emits a separate complete scratch buffer before the CL finish.

`contract.pack_spans`, `product_spans` and `finish_spans` define the exact extents. `packed_reference` encodes the M FP32 rows and returns the corresponding metadata. Reuse `prepare_stream_weights` from `compiler.v04.stream16` to stage the resident W8 and FP16 scale bytes. Product scratch is `[K1024 slice, physical activation row, N]` FP32. Each token owns three adjacent digit rows and one zero row. Physically padded activation rows and the trailing zero span are part of the contract. Metadata consists of 64 bytes per token and K1024 slice. Any invalid slice zeros that token's final row.

`reference.partial_reference` consumes original Q8_0 weights and FP32 activation and returns the complete product scratch plus a direct FP64 control. `finish_reference` computes all output words and the pitch gaps. The hardware comparison uses the same resident W8 and scale views and times the products through one trailing wait. The dense arm includes the CL finish. Activation packing, transfers and readback are outside this interval.

## Check the linked images

Use the disconnected K2RT build container with the read-only checkout at `/src`, its pinned SDK archive at `/pkg/sdk.tgz` and a new `/out`. The wider EW probe checks vector coefficients independently at 32, 64 and 128 physical rows. The dense proof decodes every word, replays the role schedule and compares the CL finish with the independent FP32 reference.

```sh
bash /src/tensor/kl1_hpc_dense/build.sh
python3 -B -m tensor.kl1_hpc_dense.proof "$dense_build" --shape 28 128 64 256
bash /src/tensor/kl1_hpc_dense/build_ew_wide.sh
python3 -B -m tensor.kl1_hpc_dense.ew_wide "$ew_build"
python3 -B -m unittest -v tensor.kl1_hpc_dense.test_contract
```

Run new shapes only after their own linked proof and the active hardware checks. The raw integer MAC evidence for K256, K512 and K1024 describes separate resident experiments. This component preserves independent K32 scales.
