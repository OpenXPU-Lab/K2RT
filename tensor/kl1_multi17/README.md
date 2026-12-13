# Multi-token SDNN projections

`multi17` computes two or four token rows per device product using the
Stream16 W8 weight codes and FP16 block scales. The packer reads each
token's K1024 slice once and emits paired INT8 digits and a token-local
scale record. The product reuses each N32×K32 weight tile across all
activation rows. EW applies the existing K32 block scaling and adds
K1024 slices in order. The output retains its row pitch and one status
word per input slice. A bad slice zeros only its own token's output.

`multi17_three` is a separate two-token image. Its third INT8 digit has
scale `2^(p-14)` for the token slice's power `p`. Each token uses four
physical rows, including a zero row for 64-byte alignment. The device
reduces the first two digits in the previous order, adds the third,
then performs the same ordered cross-slice accumulation. The per-token
state layout and resident weight bytes are shared with the two-digit
path. The output is compared with that image's own ordered FP32 oracle.

The host ABI permits aligned physical N up to 6,144 and whole K1024
slices up to K6,144. It carries a separate 128-element-aligned FP32
output pitch. The observed buffer shapes use at most 192 KiB of L1D
and 197,632 bytes of L1E per cluster. The static replay checks the
weight, scale, activation, metadata and output address arithmetic,
eight role timelines, ordered EW merges, 2-D stores and negative
launches. [SDNN memory observations](../../docs/research/hardware.md)

## Rebuild and verify

In the disconnected toolchain container, mount the checkout at `/src`,
the pinned SDK archive at `/pkg/sdk.tgz` and a fresh build directory
at `/out`. Use a separate output directory for each script.

```sh
bash /src/tensor/kl1_multi17/build.sh
bash /src/tensor/kl1_multi17/build_three.sh
python3 -B -m tensor.kl1_multi17.proof "$two_digit_build"
python3 -B -m tensor.kl1_multi17.proof "$three_digit_build" --three
python3 -B -m unittest examples.reuse13.multi17_test
```

The component runner times submit and wait on resident operands. The
two-digit comparison executes the same four input rows as four single
projections, two two-token projections, or one four-token projection.
It rotates the ordering and checks every arm against a CPU calculation
plus every token's pack status and the output pitch gaps. The holdout
uses seven request rows, K4,096, N2,432 and pitch 2,688. It exercises
mixed-width tiling with a single-token tail using an independent seed.
The three-digit comparison uses two-token tiling on both arms. In both
fixtures each K32 block has two potentially nonzero weight positions,
and the device executes dense MAC work.
[Two-digit runner](../../examples/reuse13/multi17_run.py)
[Three-digit runner](../../examples/reuse13/multi17_three_run.py)

## Component results

Each of the six four-token shapes passed on both physical domains, with
six observations per arm. At K6,144 by N2,048, the measured median on
PD0 was 3.349 ms for four single-row projections, 1.828 ms for two
two-token projections and 1.048 ms for one four-token projection.
The PD1 medians were 3.345, 1.827 and 1.048 ms. On the seven-token
holdout, the best tiling ran in 2.451 ms on PD0 and 2.448 ms on PD1.
Each arm matched every live output FP32 word against the ordered
two-digit projection reference. These results measure individual
resident projections, with one trailing completion wait.

The PD0 three-digit run also passed both smoke cases. For the four-row
request at K6,144 by N2,048, two two-token projections took 1.803 ms
with two digits and 2.221 ms with three. Their largest per-token
Float64 relative L2 errors were `6.783e-5` and `5.833e-8`, respectively.
The fixture and W8 representation were identical between those arms.
The three-digit calibration passed all six shapes on both domains,
with worst per-token relative L2 of `5.792e-8`. The independent six-row
holdout took 2.970 ms on PD0 and 2.968 ms on PD1, versus 2.410 ms and
2.407 ms for the two-digit route.

```sh
python3 -B -m examples.reuse13.multi17_replay
```

The replay regenerates the CPU fixtures, independently checks each
output digest, and recomputes timing medians and physical task counts.
Append `--raw CASE_ID DIRECTORY` to compare the corresponding complete
retained outputs byte by byte.
[Component ledger](../../examples/reuse13/multi17_evidence.json)
