"""Generate the independent 40-layer graph after MAIN46 apply46.py."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from graph import apply,once

root=Path(sys.argv[1])
apply(root)
model=root/"src/models/qwen4exp.cpp"
text=model.read_text(encoding="utf8")
text=once(text,"k2rt46_hc_graph::node(ctx0, xn, static_cast<unsigned>(role))",
          "k2rt46_hc_graph::node(ctx0, xn, static_cast<unsigned>(il), static_cast<unsigned>(role))")
text=once(text,"k2rt46_hc_graph::node(ctx0, cur, 2)","k2rt46_hc_graph::node(ctx0, cur, static_cast<unsigned>(il), 2)")
model.write_bytes(text.encode())
header=root/"src/hc-shared46.h"
text=header.read_text(encoding="utf8")
text=once(text,"layer == 1 && rows == 1","layer >= 0 && layer < 40 && rows == 1")
text=once(text,"const auto role = *static_cast<const unsigned *>(opaque);",
          "const auto index = *static_cast<const unsigned *>(opaque);\n    const auto layer = index / 3;\n    const auto role = index % 3;")
text=once(text,"nth > 0 && role < 3","nth > 0 && layer < 40")
text=once(text,"runtime().hc_shared(1, role","runtime().hc_shared(layer, role")
text=once(text,"ggml_tensor * x, unsigned role)", "ggml_tensor * x, unsigned layer, unsigned role)")
text=once(text,"    static unsigned roles[] = {0, 1, 2};\n    GGML_ASSERT(role < 3);","""    static auto roles = [] {
        std::array<unsigned, 120> ids{};
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = i;
        return ids;
    }();
    GGML_ASSERT(layer < 40 && role < 3);""")
text=once(text,"&roles[role]", "&roles[3*layer+role]")
header.write_bytes(text.encode())
