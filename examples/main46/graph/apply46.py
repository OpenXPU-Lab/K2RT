# SPDX-License-Identifier: Apache-2.0
"""Enable grouped prefill for the MAIN45 row callback on a fresh graph tree."""
import hashlib
import sys
from pathlib import Path

base = Path(sys.argv[1]) / "src"
def pinned(name, expected):
    data = (base / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("unexpected " + name)
    return data.decode()

def replace(s, a, b):
    if s.count(a) != 1:
        raise ValueError("match count: " + a)
    return s.replace(a, b)

core = pinned("moe-main41.h", "e245e67db72b24c9bf5e3b3a62e04821e35525e7bd8404375434cb72fa48c053")
rows = pinned("moe-rows41.h", "3281661ec21fc73a64d2566f1266cb3996cbfdcb8f1c2e9994fa722045b929ed")
core = replace(core, "    std::mutex mutex_;", """    using Rows = int (*)(void *, uint32_t, uint32_t, const int32_t *, const float *, const float *, float *);
    Rows rows_ = nullptr;
    std::mutex mutex_;""")
core = replace(core, "        head_ = nullptr;", "        rows_ = nullptr;\n        head_ = nullptr;")
core = replace(core, "                 const float * x, float * y) {",
               "                 const float * x, float * y, uint32_t count = 1) {")
core = replace(core, "        const auto seq = calls_++;", """        require(count && count <= 4096, "invalid MAIN46 row count");
        if (count > 1 && !rows_) {
            rows_ = symbol<Rows>("k2rt46_top8_rows_v1");
        }
        const auto seq = calls_++;""")
core = replace(core, "const int status = top8_(session_, layer, ids, coefficients, x, y);", """
        const int status = count == 1 ? top8_(session_, layer, ids, coefficients, x, y)
                                      : rows_(session_, layer, count, ids, coefficients, x, y);""".strip())
core = replace(core, "valid && i < width;", "valid && i < width * count;")
core = replace(core, 'valid=%u abi_us=%lld\\n",', 'valid=%u abi_us=%lld rows=%u\\n",')
core = replace(core, "seq, layer, status, unsigned(valid), us);", "seq, layer, status, unsigned(valid), us, count);")
core = replace(core, "provider did not write 2048 finite output values", "provider did not write every finite output row")
rows = replace(rows, '#include "moe-main41.h"', '#include "moe-main41.h"\n#include <algorithm>\n#include <vector>')
a = rows.index('        // Inputs are immutable')
b = rows.index('        std::fprintf(stderr, "K2RT41 event=rowwise', a)
rows = rows[:a] + r'''        // Take one snapshot of each possibly strided view. Commit only after
        // the provider returns the complete finite tensor, even across tiles.
        require(rows <= 4096 && config().added_types[layer] == AddedType::none,
                "grouped provider requires a bounded resident IQ3_S layer");
        std::vector<int32_t> ids(rows * slots);
        std::vector<float> coefficients(rows * slots), x(rows * width);
        std::vector<float> result(rows * width, std::numeric_limits<float>::quiet_NaN());
        RoutedRow input;
        std::array<uint32_t, experts> frequencies{};
        uint32_t groups = 0;
        for (row = 0; row < rows; ++row) {
            input.capture(source, routes, weights, row);
            validate_input(input.ids, input.coefficients, input.x, layer);
            if (row % 8 == 0) frequencies.fill(0);
            for (const auto id : input.ids) {
                groups += (++frequencies[id] % 4 == 0);
            }
            std::copy(input.ids.begin(), input.ids.end(), ids.begin() + row * slots);
            std::copy(input.coefficients.begin(), input.coefficients.end(), coefficients.begin() + row * slots);
            std::copy(input.x.begin(), input.x.end(), x.begin() + row * width);
        }
        runtime().compute(layer, ids.data(), coefficients.data(), x.data(), result.data(), uint32_t(rows));
        for (row = 0; row < rows; ++row) {
            ggml_backend_tensor_set(dst, result.data() + row * width, row * dst->nb[1], width * sizeof(float));
        }
        std::fprintf(stderr, "K46 routes layer=%u rows=%lld groups=%u\n", layer, static_cast<long long>(rows), groups);
''' + rows[b:]
for name, text in [("moe-main41.h", core), ("moe-rows41.h", rows)]:
    (base / name).write_bytes(text.encode())
    print(name, hashlib.sha256(text.encode()).hexdigest())
