# D32 compact split-KV with 4 to 64 segments

The candidate retains only active query-head records and covers the same cached rows in increasing logical-page order. A merge worker loads up to 16 consecutive 192-byte records per fenced transfer into a bounded LM frame, finds the existing maximum, and accumulates in increasing split order. SIMD multiplies and adds update independent output channels. Scratch can be expanded into the previous padded layout for identical-geometry comparison.

Run the controller dry preparation with `python -B machine/d32_many.py TAG smoke poison bad-page bad-length` to check the old four-segment, compact four-segment and compact 64-segment chains. The two long synthetic tails `tail4099 tail16381 --pairs 4` compare old 16 and compact 16/32/64, with 40 physical tasks per case. The compact 16-segment output and expanded records must match the old route byte for byte. Each alternative segment count compares with its own linked bytes and with the same high-precision oracle. `optdigits` is a separate captured short workload and uses the original four-segment baseline.

```sh
bash /src/tensor/kl1_hpc_d32_many/build.sh
python3 -B -m tensor.kl1_hpc_d32_many.proof "$new_build" "$prior_build" "$prior_certificate" \
  --case tail4099 --shift 4 --shift 5 --shift 6 --out "$certificate"
```
