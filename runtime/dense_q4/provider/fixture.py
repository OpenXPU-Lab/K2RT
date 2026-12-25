# SPDX-License-Identifier: Apache-2.0
"""Insert the provider comparison into an unmodified native owner mock, out of tree."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def render(src, out):
    data = src.read_bytes()
    if sha256(data).hexdigest() != "012eb4246748ec84b66304440d4dacd4aef68c579c3976f1a7b351c1a98d0d9b":
        raise ValueError("unexpected Dense mock")
    code = data.decode()
    for a, b in (
        ('#include "k2rt_model_q4.h"', '#include "k2rt_model_q4.h"\n#include "provider/managed.hpp"\n#include <mutex>'),
        ("const uint64_t x_bytes = uint64_t(shape.k)*4, y_bytes = uint64_t(shape.n)*4;",
         "const uint64_t x_bytes = uint64_t(shape.k)*4*512, y_bytes = uint64_t(shape.n)*4*512;"),
        ("    input[0] = 2;\n    for (unsigned iter=0; iter<2; ++iter)",
         '#include "provider/compare.inc"\n    input[0] = 2;\n    for (unsigned iter=0; iter<2; ++iter)'),
    ):
        if code.count(a) != 1:
            raise ValueError("test hook drift")
        code = code.replace(a, b)
    with out.open("xb") as f:
        f.write(code.encode())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("fixture.py NEW_CPP")
    render(HERE.parent / "mock_test.cpp", Path(sys.argv[1]))
