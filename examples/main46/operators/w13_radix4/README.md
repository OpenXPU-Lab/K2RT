# Offline Q5_K M1 W13 projections

This isolated research package derives the activation stage, D8W4 MAC helpers and EW pipeline from [MAIN46 W13/EW](../w13ew/). The three provider headers match the checked-out provider byte for byte. The new kernel consumes two unsigned digit planes and writes only the final result to global memory. The image list is closed over the two new SDNN programs and two existing CL encoders. No failed fused image, driver, owner, automatic selector or device runner is included. Keep the existing [SIMD8 path](../simd46b/) available. **Device results for this candidate are pending.**

[Image and ABI manifest](roles.json) · [Evidence](evidence.json) · [Packing](pack.h) · [Normal10 conversion](normal.h) · [CPU oracle](r4_oracle.py) · [Native17 plan](radix46b.py)

## Reproduce offline

Use the MAIN46 source tree with this directory at examples/main46/operators/w13_radix4, Linux x86-64, GCC, UBSan, Python 3.10+ and NumPy. Run the first two commands from the checkout root with a new scratch directory. For KL1 builds mount the checkout at /src, this folder at /candidate, the SDK accepted by tools/kl1/build_kernel.sh at /pkg/sdk.tgz and an empty writable directory at /out. Run `bash /candidate/build_kernels.sh` in the CPU build container. The third command below uses the resulting output directory as BUILD. Nothing opens a device.

```bash
op=examples/main46/operators
bash "$op/w13_radix4/verify_host.sh" /tmp/r4-host
PYTHONPATH="$op/w5" python3 -B "$op/w13_radix4/test_moments.py"
bash "$op/w13_radix4/verify_host.sh" /tmp/r4-linked "$BUILD"
```

The cold builds compare ELF, raw code, IR and normalized disassembly. Both sides undergo the checkout's ISA admission. Link checks cover the kernel symbol at byte 4, loader PC 0, six global pointers, 2D stride, D8W4 mode 18, the gain transfer, two N16 RS writes and the only global output site. Registration uses Native17 with a final-call recorder. The model, private fixtures, executable images and SDK remain external. Historical model checks use their own hashes. Public synthetic tests cover both full shapes and integer halfway cases.

## Layout and arithmetic

1. Pack the original little-endian Q5_K blocks with k2rt46b_pack_q5k_radix4. In each N32 tile place all high groups (q >> 2) before the low groups (q & 3). In each K32 group store 16 pairs × 32 output lanes with even K in the low nibble. Both planes use signed D8W4 nibbles in their positive range. Applying a sign-bit XOR corrupts them. The four metadata planes are scale, minimum, d and dmin. Retain their original tile and row order. A single 36-byte metadata allocation per 256 weights serves both planes.
2. Choose and bind an explicit layout ID. `original` stores integer scales as FP16 plus unchanged d and dmin. `normal10` calls k2rt46b_meta_to_normal10 once on unpublished metadata. It divides both integer coefficient planes by 1024 and multiplies d and dmin by 1024. All nonzero FP16 words become normal and exact. Reject nonfinite factors or magnitudes above 65504/1024. The sign of zero in d and dmin survives. To unpack, reverse normal10 in exclusive scratch before calling k2rt46b_unpack_q5k_radix4. Bind model, role, raw SHA, plane SHA and layout before publication. The owner must never infer the layout from the payload or apply the conversion twice.
3. Encode finite F32 using the existing first signed absolute peak per K256, inverse -127/peak, gain 1/inverse and RNE signed digits. A zero block has zero gain and codes. The second stream and trailing 1024 bytes are zero. Reject any nonfinite gain, subnormal nonzero gain or abnormal floating intermediates in qualification. A nonzero peak at or below F32 word 0x02fe0000 overflows the inverse. Require finite normal nonzero gain-factor products for both layouts. For nonzero products in that domain the 10-bit exponent shifts cancel before the block subtraction. The two physical formats share the same ELF. The independent reference takes a required layout argument.
4. For each K256 let H and L sum the eight scaled K32 dot products in their respective digit planes. Let C sum the eight minimum coefficients times the signed K32 activation sums. Bounds for any prefix are 14,450,688, 6,193,152 and 2,064,384. Every integer subtotal is exact in binary32. Multiplying H by four is exact. Round 4H+L once, then compute (d × gain) × round(4H+L) minus (dmin × gain) × C. Round each operation separately in FP32. Accumulate in ascending K256 order. For normal10 all three subtotal lattices have an exact 2^-10 scale. Use canonical positive zero when hashing the final CPU result. Device negative zero must be recorded separately before any normalization.
5. All 30 matrices have at least one real sample sensitive to simulated FP16 flush-to-zero. The observed change is a counterfactual host result. Device FP16 conversion has yet to be established for this path. Treat normal10 as the first candidate for a future isolated comparison.

## ABI and storage

Use `radix46b.layer(entry, gdn_middle, layout="normal10")` for a fresh plan or `projection(views, caps, pd, front=True, layout="normal10")` for a single end. The metadata view names include the layout suffix. `check_addresses` additionally verifies owner-supplied physical bases, overlap, the 36-bit aperture, low 32-bit wrap and 256-byte alignment. The caller retains all mapping, identity, bounds, lifetime and transaction obligations. Reuse registered symbols only when the entire image identity and ABI agree. Allocate once and submit the records on the owner's existing stream.

| End | Encoder → SDNN role in plan | Artifact keys | K × N | W | Meta | Q | Sums | Gain | Y |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Front | d46enc → r4front | d46enc, qkvz | 2048 × 12288 | 25165824 | 3538944 | 9216 | 8192 | 64 | 49152 |
| Back | out4encode → r4back | out4encode, out | 4096 × 2048 | 8388608 | 1179648 | 17408 | 16384 | 64 | 8192 |

CL uses 4 × 16 and takes X, Q, sums and gain. SDNN uses 4 × 8 and takes Y, W, Q, metadata, sums and gain. All are pointers. The original mixed-format plan with the W8 bridge for Q4_K Out uses 331 launches. Changing only the 14 Q5_K fronts and 16 Q5_K backs yields 301 launches and keeps the 30 tail waits. Across that inventory, all-resident packed W5 grows from 493 to 529.25 MiB. The removed P writes and reads total 116 MiB per traversal. These are logical byte counts. They exclude extra encoder traffic and repeated metadata or activation movement. Make a fresh placement decision before any deployment.

## Pipeline review and future discriminators

DMAIN_0, DMAIN_1, MAC, DS_0, DS_1, EW, RS and DMAOUT operate at delays 0, 0, 2, 1, 1, 3, 4 and 5. L2 weight slots hold 16384 bytes each. L2 metadata slots hold 4608 bytes each after expansion. The two-slot weight and P rotation and three-slot L1E metadata rotation are checked independently by check_dma.py. The highest live L1E interval ends at vector 1244, with a conservative reserved end of 1248. The 96 front accumulators occupy [1024,1216). LM gains occupy [16192,16256), aligned to 64 bytes. Explicit stack depth reaches 416 bytes. The source schedule covers 34560 checks. Neither this simulation nor the linked instruction review establishes hardware synchronization.

For a separately authorized component window, use these checks in order.

- Require fresh owner admission and independent buffers with canaries. Verify the four exact loader identities and ABI. Reject any fallback image. Use the existing owner to gate access, drain and retire.
- Start with a standalone SDNN call using verified encoder bytes. Cover high-only, low-only and alternating signed digits, lanes 15/16 and 31/32, successive K256 blocks, first and last tiles and the final RS pair. A fourfold ratio points to digit-plane order. A bank swap points to shuffle or RS indexing. A two- or three-tile periodic mismatch warrants a slot-lifetime check.
- Compare original and normal10 separately on the L10 cases with predicted FTZ divergence. Inspect gain and the sign of zero independently. Require ordered FP32 agreement before adding the encoder. Record the first differing Y, all guards and status words. A failed wait or guard ends the window.
- Only then test the two-launch resident projection and collect separately paired CPU4 timings including required transfers and synchronization. Full GDN state publication stays with the main owner. Do not infer end-to-end speed from the saved byte count.
