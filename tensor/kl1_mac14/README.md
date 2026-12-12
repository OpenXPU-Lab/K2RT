# Compact three-row KL1 MAC

The SDNN product reads the same row-major activation and weight buffers as
the three-plane, one-fold stacked XDNN path. The activation buffer has
32 physical rows and the MAC computes the first three. The weight buffer
has `N` rows of `K` signed INT8 codes. Four clusters work on interleaved
32-column tiles, with a single issuer in each cluster. The DMA and DS stages
transpose the weight tile on the device. The compiler keeps the immutable
weight allocation and the existing stacked or merged scale reducer.

`N` is the physical width including the weight planes, from 32 through
131,072 in steps of 32. `K` ranges from 64 through 6,144 in steps of 64.
For `K` through 2,048, the product writes three FP32 rows into the old product
allocation at offset 64. Above 2,048, it writes up to six depth-major FP32
partial planes to scratch. The CL finish image joins the partials in signed
INT32 and casts once to FP32 before the old scale reducer reads them.
Each partial covers at most 1,024 terms, so its integer result fits exactly
in FP32. At most two partials take the direct EW sum and need no extra GM
scratch. The maximum full dot fits in signed INT32.

The compiler enables this rewrite for three-plane, one-fold `stacked.PRODUCT`
and its private `stacked.REDUCE` or `merge7.REDUCE` companion. The old maximum
slot and padded output rows must have no other consumers. Folded and
ineligible products keep their original XDNN route. The native provider
binds `k2rt_mac14_product` on SDNN and `k2rt_mac14_finish` on CL.

## Offline reproduction

Use a disconnected Linux build environment with a read-only checkout at
`/src`, the pinned KL1 SDK archive at `/pkg/sdk.tgz` and an empty writable
`/out`. The SDK remains a separately supplied dependency.

```sh
bash /src/tensor/kl1_mac14/build.sh
python3 -B -m tensor.kl1_mac14.proof "$build" --max
python3 -B -m unittest compiler.v04.test_mac14
```

The proof checks both build identities, signed conversion opcodes, engine
locks and fences, GM rectangles, the L1 panel schedule, and the exact
integer join. Device admission additionally requires both sides of a
component comparison against the independent integer oracle, including
the original XDNN result, logical output and allocation guards.

The native engine sequence reuses the established K2RT raw MAC staging.
The original community Flash KQ source also supplies a precedent for
row-major weight DMA followed by an L1W DS batch transpose. [K2RT raw MAC](../kl1_raw9/README.md) · [Community row-major KQ](https://github.com/UnagiDojyou/kunlunK200_lib/blob/bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc/kernels/flash-kq-device.h)

## Eight-role MAC

The optional `compiler.v04.mac14_pipe` route keeps the same three-plane
buffers and reducers for `K` through 2,048. Separate logical cores issue
the two DMA inputs, two DS transforms, MAC, EW, row shuffle and output DMA.
Independent odd and even buffers let these stages overlap across adjacent
tiles. Each MAC accumulates its full depth before FP32 output. The K=2,048
stress fixture exercises dot products that require FP32 rounding. Deeper
products use the original integer-join route.

At physical N=97,920 and K=2,048 on PD0, XDNN, the original serial MAC
and the eight-role MAC matched all 293,760 FP32 words against the integer
oracle. Each route ran twice in opposite order. The synchronized times
were 1.824 and 1.511 ms for XDNN, 4.003 and 4.003 ms for serial MAC, and
2.013 and 2.013 ms for eight-role MAC. The eight-role path processed about
99.6 GB/s of logical weight bytes in this interval, compared with 50.1 GB/s
for serial MAC. These rates divide the 200,540,160-byte logical weight span
by launch-and-wait duration. [Device record](../../docs/research/mac14-pipeline.json)

The two-tile candidate loads 64 columns per weight DMA, emits two MACs
under one configuration and writes 64 columns per output DMA. Its physical
width must be divisible by 64. A repeated N=97,920 comparison again matched
all 293,760 words with synchronized
times `1.841/1.833 ms` for the two-tile candidate, `2.011/2.010 ms` for the
single-tile pipeline, and `1.713/1.483 ms` for XDNN. The N=6,144 case on PD1
favored the two-tile route in both orders. The published data contains each
tested geometry, output hash and timing sample. The offline verifier checks
both layouts, exact raw MAC word modes and each role's buffer extents,
fences and cluster barriers.

The dual-port two-tile layout gives each input DMA and DS role one
32-column panel per phase. Each L2 input bank holds two 64 KiB slots. The
two-tile writer and the existing reducers consume the same layout as before.
The compiler can admit this route for selected physical widths and depths
with the `eligible(owner, n, k)` callback.

```sh
bash /src/tensor/kl1_mac14/build_pipe.sh pipe
python3 -B -m tensor.kl1_mac14.pipe_proof "$pipe_build" --max
bash /src/tensor/kl1_mac14/build_pipe.sh batch
python3 -B -m tensor.kl1_mac14.pipe_proof "$batch_build" --variant batch --max
bash /src/tensor/kl1_mac14/build_pipe.sh dual
python3 -B -m tensor.kl1_mac14.pipe_proof "$dual_build" --variant dual --max
python3 -B -m tensor.kl1_mac14.replay docs/research/mac14-pipeline.json
python3 -B -m unittest compiler.v04.test_mac14 compiler.v04.test_mac14_pipe
```

Use a separate empty `/out` for each pair of builds.

## Three-fold diagonals

`compiler.v04.mac14_fold` replaces the private three-fold stacked producer
and reducer when K is three folds of 2,048 and logical N is a multiple of
64. Both input panels and the weight and activation scales retain their
existing representation. The two input DMA ports read only the matching
fold rows. The product emits 27 FP32 values per logical output column in
fold-major order. The new reducer uses the original terms and fold order
with contiguous reads. A cold initializer fills the unused activation
panel bytes if the original stacked initializer has not already done so.

On PD0 N=64, 384 and 1,024 matched the XDNN control and the integer
oracle for every selected partial and reduced output. At model width
N=1,024, the separate PD0 and PD1 windows matched all 27,648 selected
partials and 1,024 reduced words. Each synchronized graph ran two
device launches. The table gives the hot medians per order after the
first comparison pair, with two observations per order.

| Domain | XDNN with stacked reducer | Diagonal MAC with fold reducer |
| --- | ---: | ---: |
| PD0 | 206.746 / 207.532 µs | 182.198 / 182.233 µs |
| PD1 | 208.724 / 209.643 µs | 180.007 / 178.901 µs |

```sh
bash /src/tensor/kl1_mac14/build_fold.sh
python3 -B -m tensor.kl1_mac14.fold_proof "$fold_build" --max
python3 -B -m unittest compiler.v04.test_mac14_fold
```
