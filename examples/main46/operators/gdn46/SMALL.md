# d46ba small-activation contract

[Source](beta.xpu) · [Manifest](images.csv) · [Host regression](test_small.cpp) · [Offline evidence](small.json)

The previous image rejected an entire activation when one nonzero BF16 magnitude was below 2^-48. Its rejection marker is canonical NaN in every output row. This affects ordinary rows containing a small tail. The updated CL entry keeps the original name, PC 0, grid 4 × 16 and W/X/Y/K/N argument order. Replace the prior binding and prepare fresh graphs. The new loader uses 3,520 bytes, an increase of 320. Do not mix manifests. No tensor sizes or workspace offsets change.

## Numeric domain

Input X contains 2,048 F32 values. Round each to BF16 nearest-even. Accept finite rounded magnitudes from zero through 2^16 including all BF16 subnormals. The first positive F32 word that rounds beyond this ceiling is 0x47808001. The weight domain remains zero or magnitudes in [2^-48, 2^16]. A rejected activation marks every Y word invalid. A rejected weight marks its own row invalid. The owner must reject the step before publishing any state.

Lift each activation by 2^64 using integer exponent and significand operations. A lifted nonzero product is between 2^-117 and 2^96 in magnitude, and the absolute sum is bounded by 2^107. Each BF16 product has at most 16 significant bits. For lifted magnitudes below 2^-62, adding then subtracting 2^-62 on the absolute value quantizes the product to the 2^-85 lattice. This implements F32 gradual underflow with RNE in the original units. Restore the sign before accumulation. Each prefix is a multiple of this lattice unit. Normal lifted arithmetic therefore suffices even under FTZ. The output uses bit conversion to preserve original subnormal words.

Each product is rounded before adding to its lane. The original 32-lane reduction order is unchanged. The independent FMA reference differed in 24 of 64 rows on one constructed underflow case. The six retained L0 and L10 inputs did not show that difference. The NumPy CPU reference expects gradual underflow and reports out-of-domain data as an exception. The C++ regression checks all four x86 FTZ/DAZ combinations.

## Verification

The frame occupies 12,544 bytes. The DMA windows for Y, X and W start at LM offsets 3,776, 3,840 and 12,032. All are 64-byte aligned and disjoint. The image contains 879 decoded words. The public build reproduced both the ELF and loader hashes. Existing L0 and L10 hardware records used the earlier image. The owner reported all 30 GDN layers passing with the updated image in m43gdnd. The included small.json records independent offline checks only.

Run the following from this directory on x86 with GCC and the complete source tree.

```sh
g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_ROWS12_HOST -I../../../.. -fsanitize=undefined -fno-sanitize-recover=all test_small.cpp -o /tmp/d46ba-small
/tmp/d46ba-small
```

The original d46enc and W5 encoders accept the reported small value with a normal block peak. The digit rounds to zero. A whole block with magnitude near 1.32441e-27 also has a finite inverse. A zero block uses zero gain. For a nonzero block, peak magnitudes at or below F32 word 0x02fe0000 overflow the inverse and produce a NaN gain sentinel. Reject those blocks. The first finite inverse at 0x02fe0001 produces a subnormal gain. Encoder bit tests do not establish downstream hardware handling of that gain.
