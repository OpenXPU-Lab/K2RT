# SPDX-License-Identifier: Apache-2.0
"""Overlay M32 row scheduling on the pinned MAIN46 joint graph."""
import hashlib
import sys
from pathlib import Path

ROWS_SHA = "f4cba3518b7dec2a22f157846c25427907cc869dcfa954fda4afdd371437efda"
REGROUP_SHA = "27f38947f3a277bbb5e9ada00fed74e78d981f1174a41f8a75a0a7577aceb41f"


def pinned(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"unexpected source identity: {path.name}")
    return data


def apply(source, graph53):
    source = source / "src"
    rows_path = source / "moe-rows41.h"
    rows = pinned(rows_path, ROWS_SHA).decode()
    regroup = pinned(graph53 / "regroup53.h", REGROUP_SHA)
    header = Path(__file__).with_name("routes54.h").read_bytes()
    rows = rows.replace('#include "moe-main41.h"', '#include "moe-main41.h"\n#include "routes54.h"')
    start = rows.index("        std::array<uint32_t, experts> frequencies{};")
    body = rows.index("            std::copy(input.ids.begin()", start)
    end = rows.index('        std::fprintf(stderr, "K2RT41 event=rowwise', body)
    copy = rows[body:rows.index("        runtime().compute", body)]
    rows = rows[:start] + """        for (row = 0; row < rows; ++row) {
            input.capture(source, routes, weights, row);
            validate_input(input.ids, input.coefficients, input.x, layer);
""" + copy + r"""        const auto order = k54::permutation(ids);
        k54::pack(ids, slots, order);
        k54::pack(coefficients, slots, order);
        k54::pack(x, width, order);
        // Native17 tiles the entire callback. Counting from each 64-row
        // packing tile independently would miss legal cross-tile M32 groups.
        const auto groups = k54::count(ids);
        runtime().compute(layer, ids.data(), coefficients.data(), x.data(), result.data(), uint32_t(rows));
        for (row = 0; row < rows; ++row) {
            ggml_backend_tensor_set(dst, result.data() + row * width, order[row] * dst->nb[1], width * sizeof(float));
        }
        std::fprintf(stderr, "K46 routes layer=%u rows=%lld groups=%u g4=%u g8=%u g16=%u g32=%u\n",
                     layer, static_cast<long long>(rows), groups.total(), groups.g4, groups.g8, groups.g16, groups.g32);
""" + rows[end:]
    for path, data in [(source / "regroup53.h", regroup), (source / "routes54.h", header),
                       (rows_path, rows.encode())]:
        path.write_bytes(data)
        print(path.name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    apply(Path(sys.argv[1]), Path(sys.argv[2]))
