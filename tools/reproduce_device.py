#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a local, guarded vendor XDNN row reduction with a CPU reference."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROWS, COLS, GUARD_WORDS = 32, 4096, 64
EXPECTED_SHA = "eb78e035c0f9f51d8d9ed8679401d6a02e198ade85dc1e131d700b50abd364d2"
MARKER = "K2RT_DEVICE_RESULT "

SOURCE = r"""
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/stat.h>
#include <vector>

namespace xdnn = baidu::xpu::api;
constexpr int rows = 32, columns = 4096, guard = 64;
constexpr float sentinel = -12345.f;
static_assert(sizeof(float) == 4 && sizeof(void *) == 8);

void check(bool ok, const char *step, int status = 1) {
    if (ok) return;
    std::fprintf(stderr, "%s failed (status %d)\n", step, status);
    std::fflush(stderr);
    // A failed SDK call may leave work in flight. Do not continue with cleanup calls.
    std::_Exit(1);
}

void sdk(int status, const char *step) { check(status == 0, step, status); }

template<class F> bool from_library(F function, const char *expected) {
    Dl_info actual{};
    struct stat loaded{}, pinned{};
    return dladdr(reinterpret_cast<const void *>(function), &actual) != 0 && actual.dli_fname &&
           stat(actual.dli_fname, &loaded) == 0 && stat(expected, &pinned) == 0 &&
           loaded.st_dev == pinned.st_dev && loaded.st_ino == pinned.st_ino;
}

struct Region {
    explicit Region(size_t words) : initial(words + 2 * guard, sentinel) {}
    std::vector<float> initial;
    void *base = nullptr;

    size_t bytes() const { return initial.size() * sizeof(float); }
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(base); }
    float *payload() const { return reinterpret_cast<float *>(address() + guard * sizeof(float)); }

    void allocate() {
        sdk(xpu_malloc(&base, bytes(), XPU_MEM_MAIN), "xpu_malloc");
        check(address() != 0 && address() % 64 == 0 && address() <= UINTPTR_MAX - bytes(), "allocation extent");
    }
    void upload() const {
        sdk(xpu_memcpy(base, initial.data(), bytes(), XPU_HOST_TO_DEVICE), "upload");
    }
    std::vector<float> download() const {
        std::vector<float> got(initial.size());
        sdk(xpu_memcpy(got.data(), base, bytes(), XPU_DEVICE_TO_HOST), "download");
        sdk(xpu_wait(nullptr), "download wait");
        return got;
    }
};

int main(int argc, char **argv) {
    check(argc == 4, "argument count");
    int device = -1;
    const char *end = argv[1] + std::strlen(argv[1]);
    const auto parsed = std::from_chars(argv[1], end, device);
    check(parsed.ec == std::errc() && parsed.ptr == end && device >= 0, "device ordinal");
    check(from_library(&xpu_device_count, argv[2]) && from_library(&xdnn::create_context, argv[3]), "loaded SDK identity");
    int count = 0, current = -1;
    sdk(xpu_device_count(&count), "device count");
    check(device < count, "device ordinal unavailable");
    sdk(xpu_set_device(device), "select device");
    sdk(xpu_current_device(&current), "current device");
    check(current == device, "device binding");

    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream), "stream create");
    check(stream != nullptr, "explicit stream");
    auto *context = xdnn::create_context();
    check(context != nullptr, "XDNN context");
    context->set_stream(stream, false);
    check(context->get_stream() == stream, "XDNN stream binding");

    Region x(rows * columns), y(rows);
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < columns; ++col)
            x.initial[guard + row * columns + col] = float(1 + (row * 31 + col * (row + 13) + (col / 64) * 17 + (col / 2048) * 19) % 251);
    std::fill_n(y.initial.begin() + guard, rows, -7654.f);
    x.allocate();
    y.allocate();
    check(x.address() + x.bytes() <= y.address() || y.address() + y.bytes() <= x.address(), "non-overlapping allocations");
    x.upload();
    y.upload();
    sdk(xpu_wait(nullptr), "upload wait");

    const std::vector<int64_t> shape{rows, columns}, axis{1};
    sdk(xdnn::reduce_sum<float>(context, x.payload(), y.payload(), shape, axis), "XDNN reduce_sum");
    sdk(xpu_wait(stream), "reduce wait");
    const auto input = x.download();
    const auto output = y.download();
    const bool input_unchanged = std::memcmp(input.data(), x.initial.data(), x.bytes()) == 0;
    const bool output_guard = std::equal(output.begin(), output.begin() + guard, y.initial.begin()) &&
                              std::equal(output.end() - guard, output.end(), y.initial.end() - guard);
    xdnn::destroy_context(context);
    sdk(xpu_stream_destroy(stream), "stream destroy");
    sdk(xpu_free(y.base), "free output");
    sdk(xpu_free(x.base), "free input");
    check(input_unchanged && output_guard, "allocation guards or input changed");
    for (int row = 0; row < rows; ++row) check(std::isfinite(output[guard + row]), "non-finite output");
    std::printf("K2RT_DEVICE_RESULT {\"ordinal\":%d,\"allocations\":2,\"releases\":2,\"input_unchanged\":true,"
                "\"output_guards\":true,\"values\":[", current);
    for (int row = 0; row < rows; ++row) std::printf("%s%.9g", row ? "," : "", double(output[guard + row]));
    std::puts("]}");
    return 0;
}
"""


def reference():
    return [sum(1 + (row * 31 + col * (row + 13) + (col >> 6) * 17 + (col >> 11) * 19) % 251
                for col in range(COLS)) for row in range(ROWS)]


def digest_array(values):
    return sha256(struct.pack(f"<{ROWS}f", *values)).hexdigest()


def validate_record(stdout, device, expected):
    matches = [line.removeprefix(MARKER) for line in stdout.splitlines() if line.startswith(MARKER)]
    if len(matches) != 1:
        raise ValueError("expected a single completed worker record")
    result = json.loads(matches[0])
    if (result.get("ordinal") != device or result.get("allocations") != 2 or result.get("releases") != 2 or
            result.get("input_unchanged") is not True or result.get("output_guards") is not True):
        raise ValueError("device, allocation, release or guard mismatch")
    actual = result.get("values")
    if not isinstance(actual, list) or len(actual) != ROWS:
        raise ValueError("unexpected result shape")
    for row, (got, want) in enumerate(zip(actual, expected)):
        if type(got) not in (int, float) or got != want:
            raise ValueError(f"row {row}: expected {want}; got {got!r}")
    return digest_array(actual)


def self_test():
    expected = reference()
    digest = digest_array(expected)
    if digest != EXPECTED_SHA or len(set(expected)) != ROWS:
        raise ValueError("fixture digest or row discrimination")
    record = dict(ordinal=0, allocations=2, releases=2, input_unchanged=True, output_guards=True, values=expected)
    if validate_record(MARKER + json.dumps(record), 0, expected) != digest:
        raise ValueError("fixture round trip")
    for altered in (dict(record, output_guards=False), dict(record, releases=1), dict(record, values=expected[::-1])):
        try:
            validate_record(MARKER + json.dumps(altered), 0, expected)
        except ValueError:
            continue
        raise ValueError("self-test accepted an invalid worker result")
    return dict(status="passed", scope="host_fixture", rows=ROWS, columns=COLS, reference_sha256=digest)


def sdk_component(root, header, library):
    root = root.resolve(strict=True)
    include = root / "include"
    if not (include / "xpu" / header).is_file():
        raise ValueError(f"expected include/xpu/{header} under the SDK root")
    for folder in (root / "so", root / "lib", root):
        for leaf in (library, library + ".1"):
            candidate = folder / leaf
            if candidate.is_file():
                return include, candidate.resolve(strict=True), folder
    raise ValueError(f"could not find {library} under the SDK root")


def file_digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def device_check(args):
    if sys.platform != "linux" or struct.calcsize("P") != 8:
        raise ValueError("the vendor probe requires 64-bit Linux")
    xre_include, xre, xre_so = sdk_component(args.xre, "runtime.h", "libxpurt.so")
    xdnn_include, xdnn, xdnn_so = sdk_component(args.xdnn, "xdnn.h", "libxpuapi.so")
    pins = {"xre_sha256": file_digest(xre), "xdnn_sha256": file_digest(xdnn)}
    env = dict(os.environ, LC_ALL="C", LD_LIBRARY_PATH=os.pathsep.join(map(str, dict.fromkeys((xre_so, xdnn_so)))))
    env.pop("LD_PRELOAD", None)
    env.pop("LD_AUDIT", None)
    with tempfile.TemporaryDirectory(prefix="k2rt-vendor-check-") as directory:
        work = Path(directory)
        source, binary = work / "check.cpp", work / "check"
        source.write_text(SOURCE, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-isystem", str(xre_include),
                        "-isystem", str(xdnn_include), str(source), str(xdnn), str(xre), "-ldl", "-o", str(binary)],
                       cwd=work, env=env, check=True)
        if args.build_only:
            return dict(status="passed", scope="vendor_link", rows=ROWS, columns=COLS, **pins)
        completed = subprocess.run([str(binary), str(args.device), str(xre), str(xdnn)], cwd=work, env=env, check=True,
                                   stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    expected = reference()
    if digest_array(expected) != EXPECTED_SHA or pins != {"xre_sha256": file_digest(xre), "xdnn_sha256": file_digest(xdnn)}:
        raise ValueError("reference or SDK changed during the check")
    return dict(status="passed", scope="device_vendor_reduce_sum", ordinal=args.device, rows=ROWS, columns=COLS,
                allocations=2, releases=2, input_unchanged=True, output_guards=True,
                output_sha256=validate_record(completed.stdout, args.device, expected), **pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="check the fixture and verifier without an SDK")
    mode.add_argument("--build-only", action="store_true", help="compile and link against a locally installed SDK")
    mode.add_argument("--run", action="store_true", help="run a single vendor operation on the selected local device")
    parser.add_argument("--xre", type=Path, help="XRE root with include/xpu/runtime.h and libxpurt.so")
    parser.add_argument("--xdnn", type=Path, help="XDNN root with include/xpu/xdnn.h and libxpuapi.so")
    parser.add_argument("--device", type=int, help="XRE ordinal of a local device")
    parser.add_argument("--cxx", default="c++", help="C++17 compiler executable")
    args = parser.parse_args()
    if not args.self_test and (args.xre is None or args.xdnn is None):
        parser.error("the vendor build requires --xre and --xdnn")
    if args.run and (args.device is None or not 0 <= args.device <= 0x7fffffff):
        parser.error("--run requires a nonnegative --device ordinal")
    if not args.run and args.device is not None:
        parser.error("--device applies only to --run")
    try:
        result = self_test() if args.self_test else device_check(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"K2RT reproduction failed: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
