# MOE53 standalone M32 build

The Native17 adapter submits an IQ3_S projection for 32 pre-encoded Q8_K rows of one expert. Supported shapes are Gate/Up K2048 N1024 and Down K512 N2048. Each projection submits 18 commands and waits once. Pass the five bound handles in gather, append, MAC, Fold, scatter order. The adapter borrows the session. See `wide.h` for the typed interface and `images.json` for image identities and execution geometry.

Use a Linux checkout containing the K2RT MAIN45 MoE sources and Native17 stage script. The host test uses a C11 compiler, a C++17 compiler, Python 3 and UBSan. The test runs with the mock Native17 API and requires only local files.

```bash
bash test.sh K2RT_ROOT
bash build.sh K2RT_ROOT NATIVE17_SO NEW_HOST_OUT
bash build_images.sh K2RT_ROOT SDK_TGZ NEW_DEVICE_OUT
```

The host output contains `libwide53.so`, exporting `k2rt53_wide_v1`, with versioned imports from Native17. The image build uses the pinned KL1 SDK package digest `ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a`. It stages the existing MAIN45 gather and scatter source, builds all five images twice and compares the two outputs. The final loader generation checks the raw stream, ELF and padded loader SHA256 values and lengths against `images.json` before writing loaders.

Retain the upstream W13 MIT license in `W13-LICENSE` when redistributing the SDNN MAC source. The new sources carry their SPDX license identifiers.

An offline Linux test passed four valid submissions and 192 rejection or drain cases. The production-link build reproduced the device-window host adapter SHA256 `3f5d83cb0bcd4e82e79f5b3fcb4de2377c86268b6942a58baba10ffd3fc269e3` with the original Native17 ABI library.

The two offline SDK builds produced identical ELF, raw images and LLVM IR for all five entries. All five ELF, raw and padded loader hashes matched the device-window identities in `images.json`. The SDK printed the existing diagnostic notices for unused `-mcpu=xpu`, object subsection metadata and the Fold C++17-style static assertion. Build and hash verification exited successfully.
