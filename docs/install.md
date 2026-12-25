# Build and verify K2RT

## KL1 physical domains

The rank workers and logical FC workers take a physical PD. The SDK can
renumber visible devices. For instance, a process allowed to access only
PD1 sees the list `[1]` and must select SDK slot 0. K2RT resolves that
slot, checks the current device, PCI address, model, device ID and onboard
ID, and keeps physical PD1 in the allocation and execution records.
Missing devices, duplicate IDs and inconsistent attributes fail admission.
The caller is responsible for process isolation and an exclusive device
lease. Verify the SDK shared libraries against the headers used to build
each worker. A different XDNN release can expose an incompatible FC ABI.

Run `bash backends/logical/build.sh OUT SDK` in the source root for the
logical card build and host checks. See [transport verification](../runtime/transport/README.md)
for the separate copy workload. On a K200 board the two-process copy check
verified 4 MiB in both directions, concatenation and a host sum. The
split-column INT8 FC check used M=32, N=256 and K=128. Each domain issued
one projection for 128 columns. All 8,192 FP32 results matched the reference.
These correctness checks provide no comparative timing.


## Standalone source kit

Use a reviewed Git checkout to export the current commit. Git reads only
tracked blobs from that commit. The working tree, local toolchains, model
weights, vendor binaries and historical experiment directories stay outside
the archive. Keep the complete Git revision and SHA-256 with your build.

```sh
bash tools/kl1/test_source_kit.sh
bash tools/kl1/source-kit.sh > K2RT.tar.gz
sha256sum K2RT.tar.gz
mkdir build-input
tar -xzf K2RT.tar.gz -C build-input
cd build-input/K2RT
cargo build --offline --locked --release
python3 -IB compiler/check_isolation.py
python3 -IB quality/tests/standalone.py
```

The archive extracts under `K2RT/`. Use the [GGML guide](../frameworks/ggml/model/STANDARD.md)
for Stack, the [KL1 libraries](../runtime/kl1/README.md) for vision and
W8A16, and the [Native17 link recipe](../native/kl1/iq/resident/REBUILD.md)
for the separate Strata plugin. The search package is an offline tool.
Device builds still require independently approved headers, SDKs, device
programs and a matching driver. A successful host build grants no device access.

### Prepare a controller

Obtain the reviewed 40-character source revision and the SHA-256 of the
controller manifest independently. The manifest identifies 40 files. Its
digest changes when the revision changes, even if the source bytes are
identical. Use a new directory on a local Linux filesystem. The output
path must be outside the source tree.

```sh
python3 -IB tools/kl1/controller.py assemble . "$NEW_CONTROL" --source "$SOURCE_REV" --sha256 "$MANIFEST_SHA"
python3 -IB tools/kl1/controller.py verify "$NEW_CONTROL" --sha256 "$MANIFEST_SHA"
```

The [controller manifest](../tools/kl1/controller.md) covers the host code.
Stack packages built without an acceptance header support plan and capability inspection.
Controlled execution requires an approved package with the acceptance-header digest
in `bundle.json` for short, long and corpus builds.
Check the CLI, runtime libraries, device images and permitted operations
separately before execution. Keep the exact inspected plan and verify the
loaded libraries and completion records for each device run.

The [Stack builder](../tools/kl1/build.py) uses a fresh
[temporary workspace](../tools/kl1/workspace.py) per build. Point
`TMPDIR` at a local filesystem with sufficient space. Incremental Cargo
compilation and ccache are disabled there. Host diagnostics retain the last
1 MiB by default and a digest of the full stream. Oversized machine-readable
results fail validation. The workspace is removed on normal exit and handled
exceptions. After a forced termination, verify the owner and open files
before reclaiming a directory. Build outputs, evidence and model files
are outside this cleanup scope.

For corpus runs, write each group to a new private directory. At 12 blocks,
Mini produces 3,258,974,208 bytes of scores and hidden states. Check free
space before launch and reserve room for the controller and recovery.
Keep the compact group, input identity and execution records. Verify the
full streams and independently replay the compact result before releasing
the two raw files. Preserve the original files when validation fails.
The [quality guide](../quality/README.md) lists the fields needed for replay.

The optional SD1.5 adapter lives in [models/sd15](../models/sd15).
The [two-request build](../models/sd15/replicas/README.md) uses the same
archive checks as the platform build. Supply the original W53 and VAE source
archives separately. Run `python3 -B models/sd15/replicas/test_local.py` to
test queue handling without an SDK, a checkpoint or either archive.
Historical W53 measurements apply only to their original build.

## Full repository verification

The host suite uses a Linux x86-64 compiler toolchain, Cargo 1.85.1, Bash
and Python 3.10 or later. See [third-party notices](../THIRD_PARTY_NOTICES.md)
for dependency licenses. Install the pinned Python packages in a virtual
environment before running checks that use NumPy.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-host.txt
cargo test --locked --offline
cargo test --locked --offline --all-features
cargo build --release --locked --offline
PYTHON=python3 bash tools/kl1/test_source_kit.sh
```

Cargo writes the shared library to `target/release/libk2rt.so`. The
source-kit check exports the tracked release twice, tests reproducibility
and runs the supported offline checks from an extracted copy.

## Query the C buffer API

Use the headers from the same release as the shared library. This example checks that the library supplies a complete v1.0 buffer table. Run the commands from the repository root after building.

```sh
work=$(mktemp -d)
cat > "$work/query.c" <<'C'
#include <k2rt_buffer.h>
#include <stdio.h>

int main(void) {
    k2rt_buffer_api_v1 api;
    k2rt_request request = {1, 0, 0, 0, sizeof api};
    uint32_t written = 0;
    if (k2rt_buffer_get_api(&request, &api, &written) != K2RT_OK ||
        written != sizeof api || api.bytes != written || api.major != 1 ||
        api.minor != 0 || api.reserved != 0)
        return 1;
    printf("K2RT buffer ABI %u.%u (%u bytes)\n", api.major, api.minor, written);
    return 0;
}
C
cc -std=c11 -Wall -Wextra -Werror -Iinclude "$work/query.c" \
   -Ltarget/release -Xlinker -rpath -Xlinker "$PWD/target/release" \
   -lk2rt -o "$work/query"
"$work/query"
```

The host tests include an allocation, transfer, bounds and release example using the same public table. [C caller](../runtime/buffer_caller.c) · [ABI contract](../include/k2rt_buffer.h)


For a separately installed Kunlun device, use the vendor SDK bring-up check before attempting a K2RT device workload. Production and research kernels follow their existing build and image admission procedures. [Local device reproduction](reproduce-device.md) · [KL1 native provider](../backends/kl1/v04/README.md)
