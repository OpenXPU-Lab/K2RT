# Compact D128 split-KV with up to 64 segments

This independent candidate uses the same true MiniCPM D128 GQA input and the same single-worker baseline as the [D128 experiment](../kl1_hpc_split128/README.md). It evaluates 8, 16, 32 or 64 ranges per active query-head with `shift` 3–6. It accepts one or four query heads per query. The physical Q/Y layout still reserves four heads. Scratch holds only active head records, so a one-head row uses one quarter of the padded shape's scratch at the same split count.

The split and merge pointer order and metadata schema follow the D128 experiment. The split writes `queries*heads*(2**shift)` records of 576 bytes. The merge reads at most eight records at a time into 4,608 bytes of state storage in LM. The first traversal determines the maximum and identifies empty or poisoned output. Active output uses a second traversal to rescale and accumulate in increasing split order. For exactly eight splits it reuses the existing LM tile for that second traversal. Inactive output slots remain exact positive zero. This implementation uses only local owner memory and fenced 4,608-byte merge reads.

At sixteen, thirty-two and sixty-four splits, each active head writes 9,216, 18,432 and 36,864 bytes of scratch. A nonempty valid head reads each scratch record twice. A single query with four active heads has 64, 128 or 256 logical split work items. The launch maps these items across 64 CL worker slots (four clusters and sixteen core IDs), and each slot evaluates its strided sequence. These counts describe scheduling and requested transfers.

The first benchmark includes both prepared submissions and one final wait on each side where applicable. Both controls use the exact same input buffers, native owner, frozen mask and visible lengths. Each trial starts with fresh output and scratch sentinels. The benchmark compares both arms' outputs and the candidate scratch with their linked replays and checks a direct binary64 attention calculation. Inputs, guards, readback and conversion stay outside the timed interval. More segments shorten the per-worker page scan while increasing metadata, scratch and merge work. Host wall times characterize the tradeoff on the tested shapes.

```sh
bash /src/tensor/kl1_hpc_split128_many/build.sh
python3 -B -m tensor.kl1_hpc_split128_many.proof "$build" "$original_wide_build" \
  --case diag --case poison --shift 4 --shift 6 --out "$diagnostic_proof"
python3 -B -m tensor.kl1_hpc_split128_many.proof "$build" "$original_wide_build" \
  --case one --case hold-one --shift 4 --shift 5 --shift 6 \
  --captures "$capture_tensors" --out "$one_head_proof"
```

`original_wide_build` supplies the unmodified linked `base` image. True four-head fixtures use `four` and `hold-four`. The controller needs the two linked candidate images, the original baseline, the exact proof hash and the case's pinned Q/K/V/mask input files. A diagnostic case or a new shape needs its own proof and device scope.

```sh
python3 -B -m tensor.kl1_hpc_split128_many.run --native "$provider" \
  --native-sha256 "$provider_sha256" --grants "$grants" --build "$build" \
  --baseline "$original_wide_build/a/base.bin" --proof "$one_head_proof" \
  --proof-sha256 "$one_head_proof_sha256" --out "$new_directory" --pd 0 \
  --case one --shift 5 --warm-pairs 4 --captures "$capture_tensors"
```

For a direct comparison against the earlier split route, use `headtohead.py`. Both arms share physically identical resident Q, K, V and metadata, each issues two CL launches and one terminal wait, and each has its own guarded scratch and output. The prior proof must name eight splits for a single head or four splits for four heads. The worker reads both proof receipts and rechecks the input fingerprint and the independently computed reference. The controlled driver can stage this path with `wide_headtohead.py`, using the same proof scopes and capture files as the original and many-split runs.
