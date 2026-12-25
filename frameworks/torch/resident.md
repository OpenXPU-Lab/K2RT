# PyTorch 2.11 resident FP32

## Installation

Use Linux x86-64 with Python 3.10, PyTorch 2.11.0+cpu and its dependencies, C++17 and matching XRE and XDNN libraries. The tested host build used the Jammy image documented in [logical.md](logical.md). The compiler reads the PyTorch C++ ABI setting from the importing Python interpreter. Provide an existing [logical card installation](logical.md), a [resident build](../../runtime/resident/README.md) and two verbatim upstream files from torchtune v0.6.1, [feed_forward.py](https://github.com/pytorch/torchtune/blob/v0.6.1/torchtune/modules/feed_forward.py) and the [BSD-3 license](https://github.com/pytorch/torchtune/blob/v0.6.1/LICENSE). Their SHA-256 digests are pinned in the packager. The package contains no model weights.

From the K2RT source root run

```sh
python3 -B frameworks/torch/package_resident.py "$LOGICAL" "$RESIDENT/bin" "$UPSTREAM" "$NEW_INSTALL"
cd "$NEW_INSTALL"
sha256sum -c SHA256SUMS
export LD_LIBRARY_PATH="$PWD:$LD_LIBRARY_PATH"
ldd -r ./k2rt_torch.so
ldd -r ./k2rt-tensor-worker
ldd -r ./k2rt-card-worker
```

Include the matching torch/lib directory in LD_LIBRARY_PATH for dependency checks. Reject missing or unexpected libraries. To package a previously verified plugin without compiling it again append `--plugin PATH_TO_PLUGIN` to the Python command. The installer takes the fixed KL1 DSO and card DSO and worker from LOGICAL. It installs a single shared Rust DSO from the resident build plus its tensor DSO and SDK worker. An existing complete installation also supports the direct builder command `python3 -B frameworks/torch/build.py --card --resident "$LIB" "$LIB/k2rt_torch.so"`. Incomplete resident pairs are rejected. An original small-K-only build remains available with `--legacy`.

## Ordinary PyTorch inference

Within an admitted device window, use frameworks/torch on sys.path and load the extension once in a fresh process.

```python
import torch
from check import register

register("/path/to/k2rt_torch.so")
with torch.no_grad():
    x = torch.arange(128, dtype=torch.float32).view(8, 16).to("kunlun:0")
    w = torch.eye(16).to("kunlun:0")
    b = torch.zeros(16).to("kunlun:0")
    y = (torch.mm((x + x).relu(), w) + b).softmax(-1)
    print(torch.ops.k2rt_storage.resident_stats())
    result = y.cpu()
    del x, w, b, y
torch.ops.k2rt_storage.close()
```

Ordinary positive-size contiguous FP32 tensors up to INT32_MAX elements each use the resident ABI. Each Storage owns an opaque tensor ID and a PROT_NONE address reservation for distinct pointer identities. Data and physical addresses never enter this mapping. The original integer allocator and both _int_mm paths remain separate. The same queue issues all tensor ABI calls, including destruction on behalf of Python callers from other threads. Close rejects live storage. Worker failures report the operation, completed nodes and both PD statuses. Discard any failed read destination. A failed owner cannot retry a submission.

The profile supports blocking full CPU uploads, contiguous reads, dense reshape and view, nonnegative as_strided metadata, explicit contiguous PACK of a matrix or vector, same-shape add and mul, row bias, relu, silu, GELU with approximate="none", last-axis softmax, mm, linear and vector addmm with unit coefficients. A transposed dense right operand uses LINEAR with the original weight. Non-contiguous arithmetic outside that special case requires explicit packing. SDK support for individual PACK strides must be validated separately. Some non-unit strides have been rejected by the SDK. Unsupported operations propagate errors. The adapter provides no backward kernels or implicit CPU arithmetic. Use no_grad for inference. FP32 denotes the storage type and SDK call signature. Internal accumulation precision and special-value behavior are unverified.

AUTO allocates a default 64 MiB on each domain. Small tensors fit on PD0. The adapter does not replicate weights, move tensors to resolve incompatible placements or guarantee arbitrary sharded products. Per-PD stats count explicit API transfers, completed XDNN calls and waits. They exclude SDK-internal transfers and do not count physical kernels.

## Real module validation

The [fixture](run_resident.py) executes the unchanged torchtune FeedForward twice using all three Qwen2.5-0.5B layer-0 projections, converted from the pinned local BF16 checkpoint to FP32. The CPU prepares post-attention normalized inputs for 32 independent single-token sequences using real embeddings, value and output projections and norm weights. Single-key attention has weight one. Each forward runs three LINEAR calls, one SiLU and one multiply on the backend. The CPU reference invokes the same unmodified module. This validates a submodule only.

The build and package read the runner, verifier and window script from this directory. The old `examples/torch_mlp` commands remain compatibility entry points. Existing installations retain their own signed inputs.

The machine owner may execute `bash "$NEW_INSTALL/window.sh"` in an empty output directory after admission and dependency verification. The script pins the existing machine venv and checkpoint locations. The equivalent portable command is

```sh
python3 -Bs frameworks/torch/run_resident.py "$LIB/k2rt_torch.so" "$QWEN_DIR" "$UPSTREAM" "$OUT"
python3 -Bs frameworks/torch/verify_resident.py "$OUT"
```

The output directory must be empty and the checkpoint named model.safetensors. The verifier checks all 28,672 final values using absolute and relative tolerances of 1e-4, reports relative L2 and maximum ULP distance, and checks stable owner identities, release, ten completed calls and ten waits on PD0. Explicit transfers are 52,412,416 bytes across 16 initial upload chunks and one final 114,688-byte read. The raw arrays are little-endian FP32. On numerical failure inspect measurements.json and the arrays. Timing covers the tagged intervals only.

For host verification use the offline container recipe in [logical.md](logical.md) with additional read-only mounts for RESIDENT at /resident, QWEN_DIR at /model and UPSTREAM at /upstream. Invoke `bash /src/frameworks/torch/build_card.sh --resident`. A frozen extension can be mounted at /prior/k2rt_torch.so and replayed by appending `--recheck`. This uses SDK doubles only. The tests verify ordinary dispatch, view lifetimes, cross-thread execution, negative controls, copy, submit and wait faults, and integer regressions. Never infer hardware support or timing from mock execution.
