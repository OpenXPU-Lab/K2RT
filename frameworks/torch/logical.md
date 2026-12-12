# PyTorch logical-card matrix multiplication

A complete logical-card installation enables tiled matrix multiplication in the default PrivateUse1 build. The application passes two whole matrices to the PyTorch operator. An example for an admitted device window follows.

```python
import torch
from check import register  # frameworks/torch on sys.path

register("/path/to/lib/k2rt_torch.so")
x = torch.ones((32, 128), dtype=torch.int8, device="cpu").to("kunlun:0")
b = torch.ones((128, 256), dtype=torch.int8, device="cpu").to("kunlun:0")
y = torch._int_mm(x, b)
bdf, details = torch.ops.k2rt_storage.card_receipt()
assert y.device == x.device and y.dtype == torch.int32
values = y.cpu()
del x, b, y
torch.ops.k2rt_storage.close()
```

## Dispatch and limits

- If only the original KL1 library is installed, the [builder](README.md) selects the small-K profile. `--card` requires both card components; `--legacy` selects the small-K profile explicitly. Both builds keep the existing K=1–64 graph and its full signed INT8 range, explicit drain and fault handling.
- The optional profile accepts two contiguous, unmodified INT8 inputs on `kunlun:0`. For X[M,K] and B[K,N], positive M must divide into 32-row tiles. N and K must be positive multiples of 128 and K must be at most 4096. Both magnitudes are at most 127. K × max|X| × max|B| must be at most 2²⁴. Per-shard index and memory checks remain with [the planner and executor](../../backends/logical/README.md). Unsupported requests raise an error. No implicit CPU matrix multiplication is registered.
- A synchronous call copies X and B from PD1 to the host, transposes B into contiguous W[N,K], opens logical device 0, loads W once, runs once and closes the handle on the same queue thread. AUTO uses the cold cost estimate. The card workers upload their own regions and return FP32 fragments to the host. After successful close, finite integral values in range are converted to INT32 and uploaded to fresh PyTorch PD1 storage. Backend errors, failed close and invalid conversion prevent result publication. The next product loads W again.
- The existing storage implementation still requires every tensor to fit on PD1. Device storage and temporary card arenas coexist. This integration does not offer general distributed PyTorch storage, a cross-domain pointer, persistent weights, asynchronous overlap or a throughput claim.
- Optional `torch.ops.k2rt_storage.card_budget(90000)` applies a caller-thread FC arena budget to later large products. Half, rounded down, is available to each domain. It excludes PyTorch storage, SDK overhead, host memory and other processes. Zero restores the default. The runtime selects the partition. The last successful logical dispatch on that caller thread supplies the diagnostic receipt, cleared on entry to the next PrivateUse1 matrix call. Storage byte counts are calculated from shapes. Worker transfers and launch counts come from the card load and run receipts. External application uploads and final readback are counted separately in [the smoke test](check_card.py).

## Rebuilding

Build the [fixed KL1 library](../../tools/kl1/README.md) and the [logical executor](../../backends/logical/README.md). Use the fixed profile with K2RT_ROWS16 disabled. For one installation directory use the logical build's `libk2rt.so`, `libk2rt_card.so` and executable `k2rt-card-worker` and the fixed build's `libk2rt-kl1.so`. Keep exactly one Rust DSO. Make the matched XRE, XDNN and torch libraries available at link and run time. From the K2RT root run

```sh
python3 -B frameworks/torch/build.py --card "$LIB" "$LIB/k2rt_torch.so"
ldd -r "$LIB/k2rt_torch.so"
ldd -r "$LIB/k2rt-card-worker"
```

The offline build used Linux x86-64, Jammy, Python 3.10 and PyTorch 2.11.0+cpu. [build_card.sh](build_card.sh) rebuilds and tests the plugin inside a fresh container with an executable temporary directory. The following command uses previously prepared inputs. Point TORCH_ENV to the site-packages tree including the CPU wheel dependencies, FIXED to the fixed output with qimages.h, CARD to the logical output containing bin and mock, HEADERS to the SDK include root and OUT to an empty writable directory. The script only launches the marker-checked mock worker and links the SDK test double for storage. No device access is needed.

```sh
docker run --rm --network=none --cap-drop=ALL --security-opt=no-new-privileges \
  --read-only --tmpfs /tmp:exec,size=2G -v "$PWD:/src:ro" -v "$TORCH_ENV:/torch-env:ro" \
  -v "$FIXED:/fixed:ro" -v "$CARD:/card:ro" -v "$HEADERS:/headers:ro" -v "$OUT:/out" \
  sha256:7069e6530d30257add1d1ebf91f51e35935da96101729eaa550aeec7fa09bdea \
  bash /src/frameworks/torch/build_card.sh
```

[check_card_faults.py](check_card_faults.py) also covers the larger M and N partition cases, K=4096 with output −2²⁴, budget exhaustion, illegal shapes and magnitudes, copy, submission, wait and close faults. The existing small-K checks exercise the digit classifier, mixed devices, concurrency and recovery. To repeat only the logical checks against an existing plugin in OUT, append `--verify-existing` to the container command with a fresh OUT/recheck target.

## Window fixture

[run.sh](run.sh) targets the pinned machine Python environment. The window owner stages it with check.py, check_card.py, the extension and the four runtime files listed above. Always verify dependency resolution, digests and window authorization first. Each case uses its own empty working directory. Pass profile `auto` or `quota` and stage `audit` or `single`. Audit checks storage round trips and mixed-device rejection with zero FC launches. Single compares the returned tensor to a CPU INT32 product and saves torch.json and y.bin. The external verifier runs as `python3 -B frameworks/torch/verify.py FOLDER PROFILE STAGE` and independently recomputes all 8192 elements with Python integer arithmetic. Reconcile expected_tasks with external queue deltas and verify cleanup separately. Mock results alone establish no on-device numerical or speed claim.
