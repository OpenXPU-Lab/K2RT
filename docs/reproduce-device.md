# Reproduce a local vendor device check

`tools/reproduce_device.py` uses synthetic inputs and the public XRE and XDNN interfaces. In device mode it submits one FP32 row reduction over a 32×4096 matrix to an explicitly selected local XRE ordinal. It checks every output row against a standard-library CPU reference, keeps both ends of each allocation guarded, verifies the input stayed byte-for-byte identical and checks both frees and the stream destroy. This is a vendor SDK and local device check. K2RT kernel validation follows the provider's existing image admission procedure. [KL1 provider](../backends/kl1/v04/README.md)

Use Python 3.10 or newer. The host-only check exercises the independent reference and rejects wrong row order, a changed guard and incomplete release. It works with the release source alone.

```sh
python3 -IB tools/reproduce_device.py --self-test
```

## Build against your SDK

Use 64-bit Linux, a C++17 compiler and a trusted, locally installed XRE and XDNN pair for your device. Supply the two component directories. XRE needs `include/xpu/runtime.h` and `libxpurt.so`. XDNN needs `include/xpu/xdnn.h` and `libxpuapi.so`. Shared libraries may live under `so/`, `lib/` or the component root. Keep the SDK's normal loader aliases and runtime dependencies installed. SDKs with the same layout under `xtcl/` can use that directory for `--xdnn`.

```sh
XRE=/opt/kunlun/xre
XDNN=/opt/kunlun/xdnn
python3 -IB tools/reproduce_device.py --build-only --xre "$XRE" --xdnn "$XDNN"
```

`scope=vendor_link` means the C++ probe compiled and linked. Compilation and the worker stay in a temporary directory. Both SDK SHA-256 values are included in the JSON. Supply `--cxx` if the compiler is installed under another name. The vendor SDK, driver and firmware come from the user's installation. [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Run once on a local device

Use your normal device access and an idle, healthy ordinal reserved for this check. Set `DEVICE` to that ordinal.

```sh
DEVICE=0
python3 -IB tools/reproduce_device.py --run --device "$DEVICE" --xre "$XRE" --xdnn "$XDNN"
```

Success reports `scope=device_vendor_reduce_sum`, two completed reclaims and the verified output SHA-256 `eb78e035c0f9f51d8d9ed8679401d6a02e198ade85dc1e131d700b50abd364d2`. The worker requires the supplied SDK libraries to own the entry points it calls. The JSON is scoped to correctness and resource checks. On a failure or unresolved completion, use the local device owner's health and recovery procedure before repeating a device test.

## Release candidate check

For this source candidate the same device script was independently executed on PD0 and PD1 on one K200. The observed hardware task deltas were (1, 0) and (0, 1). Each run completed the 32 × 4096 FP32 reduction, preserved the input and output guards, returned two allocations and matched the digest above. This verifies the vendor path for this operation. The standalone script does not read the laboratory queue counters or exercise a custom kernel.
