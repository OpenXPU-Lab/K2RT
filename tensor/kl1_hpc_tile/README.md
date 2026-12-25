# D128 paged KV with eight-row DMA and SIMD weighted value

A uses the previously confirmed many-split partial and merge. B uses the same split mapping and reads at most eight live rows from each K/V page into LM. It retains the four-row compute updates and the same merge. C keeps the B schedule and uses separate vector multiply and add over eight V channels with disjoint LM operands. Each output uses the original token order. All three consume the same resident Q/K/V/metadata. The runner poisons and validates full guarded scratch and output outside every timed interval.

The linked proof uses both cold artifacts, enumerates every linked instruction, replays the variable DMA schedule and SIMD LM accesses, and requires original many scratch and output hashes plus the independent D128 FP64 oracle. The verified merge binary is reused in all arms. A sync DMA can read eligible live rows later in an eight-row packet before discovering an invalid earlier row. Output status and row bytes follow the existing contract.

```sh
bash /src/tensor/kl1_hpc_tile/build.sh
python3 -B -m tensor.kl1_hpc_tile.proof "$tile_build" "$many_build" "$many_proof" \
  --case diag --case poison --case bad-page --case bad-length --out "$tile_proof"
```

Use `one` and `hold-one` with the many single-head proof, or `four` and `hold-four` with the many four-head proof. The true cases require `--captures` and the original Q/K/V/mask binary/layout files. The workstation entry `machine/tile.py` verifies that certificate and supplies original image and verified captures. Every three-arm round uses six tasks on the selected PD. Four warm rounds plus a diagnostic round use 30 tasks.
