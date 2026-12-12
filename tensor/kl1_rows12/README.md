# KL1 FP32 rows and gather

These CL kernels use four clusters with sixteen cores each. The row kernel preserves the FP32 residual stream and writes the activation codes consumed by the compact signed A8 matrix path. The gather kernel extracts a contiguous range of logical rows and a prefix of each row into one compact FP32 output. [Host contract](contract.py) · [Linked proof](proof.py)

## `k2rt_rows12`

The five buffers are `x`, `residual`, `y`, `packed` and `status`. The four unsigned 32-bit scalars are `rows`, `width`, `shift_biased` and `flags` in that order. Rows are limited to 1–32 and widths to 32, 64 or 128. The three FP32 buffers have physical stride 128. The two inputs may share a buffer. Outputs use disjoint storage. With residual addition disabled, the caller may bind `x` in its place. Input columns past the logical width are ignored.

| Flag | Effect |
|---:|---|
| 1 | Add the residual in FP32 |
| 2 | Apply RMSNorm to the encoded activation with epsilon `2^-10` |
| 4 | Apply ReLU to the encoded activation |

`y` is the FP32 row after optional addition and before RMSNorm or ReLU. Unused columns are zero. RMSNorm uses four FP32 square-accumulation lanes, sums the lanes as `(s0+s1)+(s2+s3)`, divides by the logical width and adds epsilon. The reciprocal square-root uses the `0x5f3759df` seed and three Newton iterations with separate FP32 operations. The kernel has no affine weights.

Normal residual sums use the native FP32 add. Signed zero and the cases that use gradual underflow preserve IEEE FP32 round-to-nearest, ties-to-even through a scalar integer path. [Row source](rows.xpu) · [Addition helper](common.h)

To generate a code, the kernel divides the value by `2^(shift_biased-32)`, rounds half away from zero and clamps to `[-128,127]`. `shift_biased` ranges from 0 to 63. A consumer can fold `2^(shift_biased-32)` into its weight coefficients when their scale representation permits it. The compact layout uses the pitch `ceil(rows/4)*4` between 32-code groups and reserves 32 rows for the final group. The kernel zeroes all unused code bytes. Matrix consumers retain their own `rows * (width/32) ≤ 64` launch limit.

The exact A4W4 reduction planner is a separate host path. Its cache benchmark measures proof planning for its own packed operands. [Q4 planner benchmark](../../docs/research/reduce11-planner.md)

Each group of four rows has a 64-byte status record. The first four `u32` words correspond to its rows. A zero word represents success. Status 1 means a nonfinite input or FP32 addition result and zeros both outputs for that row. Status 2 means overflow in the RMS reduction and zeros the codes while retaining the FP32 residual row. Remaining status bytes are zero.

## `k2rt_gather12`

The two buffers are `x` and `y` followed by four unsigned 32-bit scalars `rows`, `first`, `count` and `n`. `x` has physical stride 128. Gather copies the first `n` values for each row in `[first, first+count)`. The output retains each FP32 word as stored. Its byte extent is `align64(4*count*n)`. Trailing bytes are zero. Widths divisible by sixteen use parallel row copies. Other widths are packed into contiguous 64-byte writes by one worker. [Gather source](gather.xpu)

`k2rt_strided12` adds a fifth scalar, `stride`. It copies the same column prefix from rows `first + i*stride` for `i` in `[0,count)`. The row step is between 1 and 32 and the final selected row must be below `rows`. It uses the same compact byte extent and zero padding as `k2rt_gather12`. The strided source has a separate linked image and build entry. [Strided source](strided.xpu) · [Strided build](build_strided.sh)

## Offline checks

`build.sh` produces two independently linked images from a read-only SDK mount at `/pkg/sdk.tgz` and compares the ELF, raw kernel, IR and normalized assembly. The proof verifies both builds, the 16 KiB aligned CL code limit, the fixed instruction set and the local stack frame. It replays all 64 workers for the supplied shapes, compares every DMA operation with the row schedule and validates every output byte. It also checks invalid geometry and the 4 GiB DMA boundary. [Build script](build.sh) · [Linked proof](proof.py)

```sh
python -B -m unittest tensor.kl1_rows12.test_contract
python -B -m tensor.kl1_rows12.proof BUILD_DIR --kind rows --shape 5 64 29 7
python -B -m tensor.kl1_rows12.proof BUILD_DIR --kind gather --shape 5 2 3 13
python -B -m tensor.kl1_rows12.proof STRIDED_BUILD_DIR --kind strided --shape 16 0 2 10 8 --shape 32 0 4 10 8
```
