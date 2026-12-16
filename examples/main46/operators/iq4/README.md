# GDN IQ4_XS W8 M1

The IQ4_XS block transform preserves the nonlinear codebook values, signed group scales and binary16 block factor. The device command sequence converts a Q8_K row, runs an SDNN W8 K32 integer dot, and folds the partials into a K256 ordered FP32 output. The trusted Native17 owner checks all view identities, generations, numeric domains and aperture bounds, and publishes only Y after the single tail wait.

| Projection | K | N | Offline matrices | Prior device matrices |
| --- | ---: | ---: | ---: | ---: |
| QKVZ | 2048 | 12288 | 10 | 1 |
| Out | 4096 | 2048 | 4 | 1 |

Offline coverage includes a complete byte-for-byte inverse of 1,114,112 original blocks and three real activations per matrix. The actual CL sources reproduce all 393,216 ordered output words with the host integer-dot reference. The independently pinned GGML four-thread library reproduces its own reference output and activation encoding at all 42 positions. [Coverage](coverage.csv) · [Evidence](evidence.json)

The earlier two device matrices, QKVZ layer 1 and Out layer 8, passed precision checks and were slower than CPU in every paired draw. CPU remains the default. MAIN46 subsequently verified all 14 matrices on device for precision. See [device coverage](MAIN46.md).

The MIT-licensed SDNN schedule derives from the community KunlunK200 Q6 on-chip implementation. The kernels/build.sh harness expects the pinned KL1 SDK, with kernels mounted at /src, the SDK archive at /pkg/sdk.tgz and a fresh /out. Source publication contains no SDK, model bytes, actual activations, proprietary shared libraries or machine receipts.

Run the native/test.sh shell script with four arguments in order. Pass the dense ABI header directory, the V04 provider header directory, the K2RT include directory, and a new output directory. The test simulates both PD values and both shapes, verifies the argument order of all three commands, and exercises failed validation, launch, wait, transaction, overlap and stale generation cases. Both O0 and O3 runs enable UBSan. The C adapter has host mock coverage. Device measurements used the same command sequence through the Native17 evidence runner.
