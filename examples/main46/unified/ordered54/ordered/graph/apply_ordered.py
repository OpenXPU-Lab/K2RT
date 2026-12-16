# SPDX-License-Identifier: Apache-2.0
"""Add the M32 pack and ordered row evidence to a staged FULL joint graph."""
import hashlib
from pathlib import Path
import runpy
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def apply(root, graph54, graph53, receipt):
    src = root / "src"
    before = hashes(src)
    patch = graph54 / "apply.py"
    if digest(patch) != "e085fa8260d9fc37f713898bce9d292758de075c2c52edc0db2e35d7fba7dce7":
        raise ValueError("unexpected MAIN54 graph patch")
    for name in ("moe-main41.h", "models/qwen4exp.cpp", "qsa_direct.inc"):
        if name not in before:
            raise ValueError(f"missing FULL graph input {name}")
    runtime = (src / "moe-main41.h").read_bytes()
    for symbol in (b"k2rt46_gdn_v1", b"k2rt46_hc_shared_host_v1", b"k2rt46_top8_rows_v1"):
        if symbol not in runtime:
            raise ValueError(f"missing FULL graph symbol {symbol.decode()}")

    runpy.run_path(str(patch))["apply"](root, graph53)
    rows_path = src / "moe-rows41.h"
    rows = rows_path.read_text(encoding="utf-8")
    anchor = "        k54::pack(ids, slots, order);"
    if rows.count(anchor) != 1:
        raise ValueError("expected one packed route anchor")
    rows = rows.replace(anchor, r"""        std::string trace53;
        if (order.size() <= k54::tile) {
            trace53.reserve((ids.size() + order.size()) * 2 + 1);
            constexpr char digits[] = "0123456789abcdef";
            auto append_byte = [&](unsigned value) {
                trace53.push_back(digits[(value >> 4) & 15]);
                trace53.push_back(digits[value & 15]);
            };
            for (int32_t id : ids) {
                append_byte(unsigned(id));
            }
            trace53.push_back(' ');
            for (size_t original : order) {
                append_byte(unsigned(original));
            }
        }
""" + anchor)
    anchor = "        const auto groups = k54::count(ids);"
    if rows.count(anchor) != 1:
        raise ValueError("expected one route counter anchor")
    rows = rows.replace(anchor, r"""        if (!trace53.empty()) {
            for (size_t i = 0; i < order.size(); ++i) {
                input.capture(source, routes, weights, order[i]);
                require(!std::memcmp(input.ids.data(), ids.data() + i * slots, slots * sizeof(int32_t)) &&
                        !std::memcmp(input.coefficients.data(), coefficients.data() + i * slots, slots * sizeof(float)) &&
                        !std::memcmp(input.x.data(), x.data() + i * width, width * sizeof(float)),
                        "K53 row association");
            }
            std::fprintf(stderr, "K53 layer=%u rows=%zu verified=1 ids_order=%s\n",
                         layer, order.size(), trace53.c_str());
        }
""" + anchor)
    rows = rows.replace('#include "routes54.h"', '#include "routes54.h"\n#include <cstring>\n#include <string>')
    rows_path.write_bytes(rows.encode())
    after = hashes(src)
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    if changed != {"routes54.h", "regroup53.h", "moe-rows41.h"}:
        raise ValueError(f"unexpected FULL graph source changes: {sorted(changed)}")
    receipt.write_text("".join(
        f"{name} {before.get(name, '-')} {after.get(name, '-')}\n"
        for name in sorted(before.keys() | after.keys())
    ), encoding="ascii")


if __name__ == "__main__":
    apply(*(Path(arg) for arg in sys.argv[1:]))
