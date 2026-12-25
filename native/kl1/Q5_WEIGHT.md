# MAIN46 specialized Q5_K weight layouts

Both layouts use the existing NativeWeight API with appended enum values. All previous layout values, structures, shape rules and ownership semantics are unchanged. The packers run on the host without a session, SDK or device.

| Layout | K, N | Ordered planes | Activation |
| --- | --- | --- | --- |
| `q5_k_w13_normal10` | 2048, 12288 or 4096, 2048 | Radix-4 W, FP16 scale, FP16 minimum, FP16 factor, FP16 minimum factor | Finite F32 to first signed-peak Q8_K, with K32 sums and K256 gain for the normal10 W13 route |
| `q5_k_lane8_w8` | 2048, 12288 | W8 low, W8 high, raw 16-byte block header | F32 to Q8_K and the lane-preserving eight-partial consumer, with K32 sums and K256 gain |

The normal10 plane sizes per K256 weights are 256, 16, 16, 2 and 2 bytes. The four metadata planes occupy a single contiguous view in the operator. Factors with FP16 magnitude words above `0x53ff` are rejected before writing output. The normal10 inverse validates the metadata encoding and W digits and reconstructs exact source bytes, including signed zero.

The two lane W8 planes each occupy K × N bytes. Each digit is split from the scale-weighted product `q*scale`. With a zero scale, different original digits have identical device bytes. The format reports `not_reversible`. `verify_lane8_source` instead checks byte equality after re-encoding the supplied original source. It does not authenticate a unique original. Nonfinite FP16 factors are rejected.

All plane boundaries satisfy 256-byte device alignment. Subsetting either format with `raw_shard` is unsupported. The exact whole source remains accepted. The activation contracts identify paired device routes and do not perform runtime activation validation.

The running lane302 provider already uses these two layouts through its separately packed and pinned asset bindings. It has not switched to this NativeWeight entry. This increment adds a reusable host path and does not change existing model loading, owner bindings, device images, or a current deployment.

## Offline check

```sh
bash native/kl1/build.sh "$repo" "$fresh_output"
```

The check retains the original `test_weight` suite and runs Q5_K synthetic and negative cases at `-O0` and `-O3` with UBSan. For an admitted original and corresponding loaded planes, the generated test binaries also accept:

```sh
test-weight-q5-o3 lane RAW LOW HIGH HEADER
test-weight-q5-o3 front RAW WEIGHT METADATA
test-weight-q5-o3 back RAW WEIGHT METADATA
```

The normal10 cases additionally require an exact inverse. The lane case requires equality with all three stored planes. Link the existing `operators/w13_radix4/pack.cpp` and `normal.cpp` with the new NativeWeight translation unit. Archived provider source snapshots remain self-contained and retain their original identities. If constructing a new flat stage, also stage the dependencies under `main46/operators/` before linking and publish a fresh ledger.
