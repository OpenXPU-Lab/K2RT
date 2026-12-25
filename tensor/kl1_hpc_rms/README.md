# Resident KL1 RMSNorm and Stream16 encoding

The fixed M1/K2048 candidate produces the existing Stream16 K1024 paired INT8 layout and metadata. Eight CL workers read 256 FP32 values each and compute local square sums. Each writes one 64-byte record containing a sum, error word and zero padding. A second image reads the eight records, computes the RMS multiplier and gives one K1024 slice to each of two workers. Each worker applies gamma and encodes directly from LM. The FP32 normalized row remains local to the encoder. The baseline uses the previously qualified scalar RMS image followed by the existing Stream16 encoder. Both arms launch two kernels on one explicit owner stream and wait once.

Each input is exactly 8,192 bytes. Stats need 512 bytes, codes 9,088 bytes and two metadata records 128 bytes. Each code group begins with 32 high codes and then 32 residual codes. Ordinary groups write 128 bytes including padding. The last group writes 1,024 bytes including padding. Levels use the Stream16 per-slice power and ties-to-even. The candidate rounds with FP32 bias constants after checking the accepted finite domain and scale interval. Invalid inputs generate zero codes and nonzero status for the affected slices. A bad row reduction invalidates both slices. Input and output views are disjoint, 64-byte aligned, owner-local and each inside one 4 GiB aperture in 36-bit GM.

The independent FP32 references preserve each arm's specified reduction order and use integer round-to-even code generation. The two stored actual MiniCPM first-layer cases give the same codes and metadata under both arms. The true decode case and one held-out prefill row use frozen `gamma.f32`, `decode.f32` and `prefill.f32`. Their reconstructed values must also pass relative L2 ≤ `0.001` against direct FP64 RMSNorm. Nonfinite input and gamma, a per-tile overflow, a finite-tiles total overflow, signed zero and rounding ties run as separate diagnostic cases.

Build offline in the standard pinned KL1 container, with the checked-out K2RT root at `/src`, the SDK archive at `/pkg/sdk.tgz` and a fresh writable `/out`. The link proof matches both builds, checks full instruction bytes, the local stack and exact fenced DMA schedule, compares code, status and partial-record bytes, and exercises positive and negative values around ties at representative exponents.

```sh
bash /src/tensor/kl1_hpc_rms/build.sh
python3 -B -m tensor.kl1_hpc_rms.proof "$build" "$fixtures" --out "$proof"
python3 -B -m tensor.kl1_hpc_rms.run --native "$provider" --native-sha256 "$provider_sha256" \
  --grants "$grants" --build "$build" --proof "$proof" --proof-sha256 "$proof_sha256" \
  --fixtures "$fixtures" --rms-baseline "$scalar_rms" --pack-baseline "$stream16_pack" \
  --out "$new_directory" --pd 0 --case decode --warm-pairs 4
```

Use a controller-owned device window with the original admitted `k2rt_matrix_rms_scalar` and `k2rt_stream16_pack` images. The runner restores output, intermediate and status sentinels before each trial, then measures prepared graph submission and completion. It saves all intermediate and output reads outside the timed interval. Invalid floating-point diagnostics run the candidate alone. Timings apply to the fixed component, with no projection or model path included.
