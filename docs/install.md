# Build and verify K2RT

K2RT is an Apache-2.0 source release. The Rust host library supports 64-bit Linux and exposes versioned C function tables. The host build has no third-party Rust crates. Start with an installed Rust and Cargo 1.85.1 toolchain, C11 and C++17 compilers, Bash, and CPython 3.10–3.12 with venv and pip. Full verification requires Linux x86-64 with AVX and F16C. The worker ABI checks use a CPU test double. No KL1 device is needed.

On a connected host with the same OS, architecture and Python ABI, prepare a wheel directory. Copy it alongside the checkout for offline use.

```sh
python3 -m pip download --only-binary=:all: --dest wheels -r requirements-host.txt
```

Create a fresh virtual environment on the verification host. These commands use only local wheels.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --no-index --find-links=wheels -r requirements-host.txt
python3 -m pip check
```

See [Third-party notices](../THIRD_PARTY_NOTICES.md)

From the root of the checked-out release, build the shared library and run the host checks as a regular user.

```sh
cargo build --release --locked --offline
bash tools/verify_public.sh
```

The first command writes `target/release/libk2rt.so`. The second builds in a temporary directory, runs the default and all-feature Rust tests, dynamically links four C callers to the Cargo-built library and checks the synthetic device-test reference on the CPU. Those checks use host memory and mock callbacks. A prepared toolchain is sufficient in a disconnected environment.

## Native matrix and transfer checks

The host suite also runs the typed projection, graph, linked-image and transfer tests and replays the measurement files. NumPy is required for packing parity, signed block conversion and W8A16 worker checks. See [the packed execution guide](../examples/packed/README.md) for fixture generation, provider build, exact image review, logical-card submission and expected queue counts.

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

For mixed CL and SDNN execution, follow the [resident chain example](../examples/dataflow/README.md) for fixture generation, linked-image admission, process flags and the matched control.

For complete graph tests see [training and native execution](../examples/networks12/README.md). The standard host check recomputes measurements and runs negative controls. Device verification additionally requires the machine lease and approved local images.

For a separately installed Kunlun device, use the vendor SDK bring-up check before attempting a K2RT device workload. Production and research kernels follow their existing build and image admission procedures. [Local device reproduction](reproduce-device.md) · [KL1 native provider](../backends/kl1/v04/README.md)
