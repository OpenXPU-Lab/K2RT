# MAIN45 GDN component candidate

This source-only candidate contains the original single-token GDN CL convolution and FP32 recurrence used in the GDN45R2 precision experiment, plus the Native17 C++ owner adapter and a Linux mock. The device evidence covers three real states chained within each component on one PD. The host mock covers the adapter independently. The production graph still routes both components to CPU.

## Build and verify

Linux GCC 11 and a K2RT checkout containing the MAIN41 operator ABI and pinned Native17 staging files are required for the owner test:

```bash
CXX=g++-11 bash test.sh "$K2RT_ROOT"
```

The test uses staged Native17 headers and mock symbols, with eleven positive/negative cases at both O0 and O3 under UBSan. It does not open a session or use an SDK.

For the CL build, supply the authorized external KL1 source-package-v3 archive at SHA-256 `ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a`, in a Linux environment supporting the archive's bundled user-mode emulator:

```bash
bash build_cl.sh "$KL1_SDK_TGZ" "$NEW_OUTPUT"
```

The script checks the two original CL sources and common header by SHA, builds each kernel twice and checks the admitted ELF, raw image and padded loader identities. The emitted loaders are `conv.loader.bin` (8,576 bytes) and `recurrent.loader.bin` (7,104 bytes). The shared header's optional host-emulation branch is outside this CL build. No generated image, model data, SDK, machine identity or execution receipt is part of this bundle.

## Owner contract

Compile `owner.cpp` as C++17 against the pinned staging headers and link with Native17. `k2rt45_gdn_storage_specs_v1` describes ten typed device views. The opening thread calls `k2rt45_gdn_stages_m1_v1` with the existing owner and one admitted CL handle for each kernel. Convolution consumes a three-row history and four taps over 8,192 channels. Recurrence consumes a separate Q/K/V/decay/beta packet, with D128, HQ16 and HV32. Preparing that packet from convolution via SiLU and normalization belongs to the caller.

The adapter validates both launches before any submission, issues one launch and wait for each stage, validates status/output through the owner hook and publishes both next states together. The owner supplies aperture, allocation, alias, generation, sequence and value-domain checks and atomic reservation/commit. See `owner.h` for the required failure and retirement behavior. The CL images were exercised on PD0. Real production ABI integration, alternate-PD qualification and pricing require independent validation.
