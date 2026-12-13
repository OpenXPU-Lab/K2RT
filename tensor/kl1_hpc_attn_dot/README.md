# D128 vector QK and ordered softmax merge

The baseline is the already verified eight-row transfer, SIMD weighted value and scalar merge. The `dot` candidate replaces groups of eight Q/K multiplications with the SDK vector multiply and retains the four original accumulator orders. `dot8` instead uses eight independent vector accumulators and one final reduction. It has an independent linked output reference and a strict FP64 comparison. The new merge keeps the original two passes, partial-record geometry, global maximum and ascending partition order. The second pass uses separate scalar-vector multiply and vector-vector add with nonoverlapping LM destinations.

The comparison runner has four exact-output arms A through D. A uses the previously confirmed tile and previous merge. B replaces the QK dot. C replaces the merge. D uses both changes. Optional E and F use the reassociated eight-accumulator split with the old and new merge. Each arm uses the exact same resident inputs and each interval contains two launches and one tail wait. Complete scratch and output reads, sentinel writes and guards are outside the interval.

```sh
bash /src/tensor/kl1_hpc_attn_dot/build.sh
python3 -B -m tensor.kl1_hpc_attn_dot.proof "$build" "$tile_build" "$many_build" "$tile_proof" \
  --case diag --case poison --case bad-page --case bad-length --dot8 --out "$certificate"
```

Use the existing `one`/`hold-one` and `four`/`hold-four` capture files and each scope's tile proof for data comparisons. Workstation `machine/attn_dot.py tag one hold-one --arms ABCDEF --pairs 4` dry-runs the 60-task case inventories. The linked proof confirms every DMA against the original authorized page layout, all SIMD LM operand bounds, and exact preserved-state bytes for the four-accumulator variant. Changing the dot accumulation order stays limited to the optional E/F variants.
