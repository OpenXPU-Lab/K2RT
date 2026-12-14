# Native Q4_0 source attribution and comparison limits

The upstream reference is [UnagiDojyou/kunlunK200_lib at 6c710210](https://github.com/UnagiDojyou/kunlunK200_lib/tree/6c71021078922324176dfb38540399474d442a65). Retain [the original MIT notice](LICENSE.upstream) and [third-party notices](THIRD_PARTY.upstream.md). The oned.xpu wrapper and the adjacent ACT37 sources use this upstream work. The upstream pipeline also credits sam6321/KunlunK200. Use the original headers with their notices and separately licensed toolchain. No SDK objects or vendor headers are provided here.

## MLP32b

| Operation | Calls in the 13-launch graph | Provenance |
|---|---:|---|
| Peak, main and residual for H and I | 6 | ACT37, adapted from the original CL quantizers |
| Gate and Up N64 | 2 | Original SDNN KERNEL and ELF, raw SHA-256 prefix e3b6706dd33d |
| Down N64d | 1 | Original N64 source with a distinct entry symbol and NEXT_A_2D=0 |
| Sum | 3 | Original CL KERNEL and ELF, raw SHA-256 prefix c3df3fa542c9 |
| SiLU times Up | 1 | K2RT FP32 SiLU implementation |

The exact CL matrix fallback and N32 kernel are absent from the graph. The compressed W/S bytes follow the upstream N32 layout, with two adjacent signed K codes per byte and original binary16 scales. The two-plane signed A8 activation and K32 partials retain the upstream scaling order. No dense weight expansion is written back. Upstream uses a shared per-domain L3 partial when available. These K2RT measurements used three separate guarded GM partials.

ACT37 specializes the front end for FP32 inputs at validated lengths, adds guards and uses a 304-word peak array. The residual kernel reuses this array. For K=18944 the upstream 288-word local array cannot hold the required 296 peaks, rounded to 304 words for transfer. The upstream layout API already rejects K above 16384. Reducing N alone cannot fix this. The N64d variant uses two 1D transfers to avoid relying on an unverified 37888-byte activation stride. Its pipeline.h, sd-helpers.h and activation-stage.h match the originals byte for byte. This changes neither the MM/MM_ACC instruction sites nor the FP32 partial layout. There is no isolated timing claim for the DMA change.

The original layout helper returned 38191104 bytes for K=3584 N=18944, and zero for K=18944 N=3584 and K=18944 N=1792. The original packer reproduced all compact Gate bytes from an inverse-packed synthetic fixture. No unmodified full-MLP speedup can be calculated. The serial and stream rows of pairs.json compare the **same extended graph** with nine waits and one wait, respectively. Both use the same K2RT owner. Neither row measures the upstream library API.

## Matched Gate and Up benchmark

GU34 runs the original three CL encoding images or ACT37. Both arms use the same X, compact W/S, two original N64 launches and two original Sum launches with the same addresses on one K2RT owner. Each arm encodes once for both projections and has seven launches and one wait. The input is the held synthetic MLP32b case. K=3584 and N=18944 are valid for this comparison. No Down, SiLU or cross-domain communication is measured.

| PD | Original encoder | ACT37 | Original wins |
|---|---:|---:|---:|
| 0 | 1956.9575 us | 1971.1635 us | 4/4 |
| 1 | 1956.6705 us | 1962.6195 us | 3/4 |

Measurements are host submission through completion with weights resident, one excluded warm-up pair then four alternating pairs per domain. Guard checks and downloads occur outside this interval. Both arms matched the frozen Q and parameter buffers, both partial matrices and both outputs. Each active domain sampled 91.5 MiB with both encoders present. Device-only time and physical bus traffic are unknown.

This small sample supports retaining upstream encoding for this shape where its input contract applies. It does not establish a general speed difference or measure replacing ACT37 in the full MLP. Preserve the original SDNN and Sum implementations when investigating shared encoding, scheduling, fusion and domain partitioning. Keep the larger encoder where required for safe lengths.

Run `python -B -m unittest tensor.kl1_hpc_mlp32.test_plan tensor.kl1_hpc_mlp32.test_gu34` from the repository root. The second suite checks notices, paired measurements, order, fixture identity and the two preceding projection reports by hash.
