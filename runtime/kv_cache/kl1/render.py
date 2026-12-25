# SPDX-License-Identifier: Apache-2.0
"""Add KV state to the existing Dense/Flash translation unit in a fresh tree."""
import hashlib
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent


def source(path, pin=None):
    data = path.read_bytes()
    if pin and hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("source drift " + path.name)
    return data.decode("utf-8")


def render(root, out, *, groups=False, capture=False):
    if capture and not groups:
        raise ValueError("capture requires grouped execution")
    direct = root / "runtime/dense_q4/flash"
    tools = runpy.run_path(str(direct / "render.py"))
    tools["render"](root, None, out)
    edit = tools["edit"]

    cpp = out / "dense_q4.cpp"
    src = source(cpp)
    # This generated owner uses the online weight contract only. Reject
    # placement changes before sizing, attachment, upload and execution.
    # Leave standalone Dense and the EVO experiments untouched.
    hook = '    return !on("KUNLUN_HPC54_AUTO")'
    src = edit(src, hook, """    const char * evo = std::getenv("KUNLUN_HPC55_EVO");
    if (evo && std::strcmp(evo, "0")) return false;
""" + hook)
    src = edit(src, '#include "k2rt_flash.h"', '#include "k2rt_flash.h"\n#include "k2rt_stack.h"\n#include "writer60.hpp"')
    src = edit(src, "    bool published = false;", "    bool published = false;\n    bool private_kv = false;")
    src = edit(src, "    k2rt_flash_stats_v1 flash59_stats{};", """    k2rt_flash_stats_v1 flash59_stats{};
    struct KV {
        k2rt_kv_config_v1 config{};
        k2rt_kv_plan_v1 plan{};
        k2rt_kv_cursor_v1 cursor{};
        k2rt_kv_stats_v1 stats{};
        k2rt_dense_root_v1 root{};
        std::vector<k2rt_gqa_layer_v1> roles;
        std::vector<k2rt_block_layer_v1> blocks;
        k2rt_block_plan_v1 block_plan{};
        float output_eps = 0;
        std::vector<uint32_t> init_table;
        std::vector<uint8_t> init_zeros;
        std::vector<float> host_x,host_y;
        bool internal = false;
    } kv60;
    uint64_t kv60_serial = 0;""")
    src = edit(src, "return root.published && s.base", "return root.published && !root.private_kv && s.base")
    src = edit(src, "return root.published && root.range.owner",
               "return root.published && (!root.private_kv || ctx->kv60.internal) && root.range.owner")
    hook = '    const auto it = std::find_if(ctx->weights.begin()'
    src = edit(src, hook, """    for (const auto &layer:ctx->kv60.roles)
        for (const auto &b:layer.weight)
            if (b.owned==*slot) return K2RT_BUSY;
    for (const auto &b:ctx->kv60.blocks)
        for (const auto *w:{&b.o,&b.gate,&b.up,&b.down})
            if (w->owned==*slot) return K2RT_BUSY;
""" + hook)
    hook = "int take(k2rt_dense_q4 * ctx, uint64_t n, k2rt_native_range_v1 & span) {"
    src = edit(src, hook, """void kv60_prepare_registry();
bool kv60_hits_model(const k2rt_native_range_v1 &span);

""" + hook + "\n    if (ctx->device_only) kv60_prepare_registry();")
    hook = "    return K2RT_OK;\n}\n\nint open_impl("
    src = edit(src, hook, """    // Reject overlap before writing even a canary. Failed spans remain
    // attached to their owner for the existing drain/retire sequence.
    if (ctx->device_only && kv60_hits_model(span)) return failure(ctx,K2RT_ALREADY_OWNED);
""" + hook)
    # The table lives beside Dense and is protected by the same recursive
    # mutex. A successful open pins references, never a second weight copy.
    path = out / "model-weight.inc"
    model = source(path)
    hook = "int model_upload(const k2rt_model_q4_token * token, const void * raw, uint64_t bytes) {\n    return model_access(token,[&](ModelWeight & w) -> int {"
    model = edit(model, hook, """void kv60_prepare_registry() { (void)models(); }

bool kv60_hits_model(const k2rt_native_range_v1 &span) {
    for (const auto &entry:models().live)
        if (overlaps(entry.second->packed,{span.address,span.address+span.bytes})) return true;
    return false;
}

bool kv60_pinned(uint64_t id) {
    for (auto *ctx=flash59_contexts;ctx;ctx=ctx->flash59_next) {
        for (const auto &layer:ctx->kv60.roles)
            for (const auto &b:layer.weight) if (b.token.id==id) return true;
        for (const auto &b:ctx->kv60.blocks)
            for (const auto *w:{&b.o,&b.gate,&b.up,&b.down})
                if (w->token.id==id) return true;
    }
    return false;
}

""" + hook + "\n        if (kv60_pinned(token->id)) return K2RT_BUSY;")
    hook = "int model_detach(k2rt_model_q4_token * token) {\n    return model_access(token,[&](ModelWeight & w) -> int {"
    model = edit(model, hook, hook + "\n        if (kv60_pinned(token->id)) return K2RT_BUSY;")
    hook = "    int status = interval(*span,capacity,guard_bytes,packed);\n    if (status) return status;"
    model = edit(model, hook, hook + """
    for (auto *ctx=flash59_contexts;ctx;ctx=ctx->flash59_next) {
        for (const auto &r:ctx->roots)
            if (r.range.id && overlaps(packed,{r.range.address,r.range.address+r.range.bytes}))
                return K2RT_ALREADY_OWNED;
        for (const auto &w:ctx->weights)
            if (w->span.id && overlaps(packed,{w->span.address,w->span.address+w->span.bytes}))
                return K2RT_ALREADY_OWNED;
    }""")
    path.write_bytes(model.encode())
    src = edit(src, '#include "flash59.inc"', '#include "flash59.inc"\n#include "session.inc"\n#include "project60.inc"\n#include "block61.inc"\n#include "stack62.inc"')
    cpp.write_bytes(src.encode())
    with (out / "exports.map").open("ab") as table:
        table.write(b'\nK2RT_KV_1.0 {\n    global: k2rt_kv_get_api;\n} K2RT_FLASH_1.0;\n')
        table.write(b'\nK2RT_GQA_1.0 {\n    global: k2rt_gqa_get_api;\n} K2RT_KV_1.0;\n')
        table.write(b'\nK2RT_BLOCK_1.0 {\n    global: k2rt_block_get_api;\n} K2RT_GQA_1.0;\n')
        table.write(b'\nK2RT_STACK_1.0 {\n    global: k2rt_stack_get_api;\n} K2RT_BLOCK_1.0;\n')
    for name in ("writer60.hpp", "k2rt_kv_session.h", "session.inc", "k2rt_gqa.h",
                 "project60.inc", "rope60.hpp", "k2rt_block.h", "ops61.hpp", "block61.inc",
                 "k2rt_stack.h", "stack62.inc", "program66.inc", "io71.inc"):
        (out / name).write_bytes((HERE / name).read_bytes())

    if groups:
        runpy.run_path(str(HERE / "group66.py"))["apply"](out)
        cpp.write_bytes(b"#define K2RT_STACK_GROUP66 1\n" + cpp.read_bytes())
        if capture:
            runpy.run_path(str(HERE / "apply69.py"))["apply"](out)
            preamble=b"""#if defined(K2RT_STACK_CAPTURE69_ENV) || defined(K2RT_MOCK70_PAD_BYTES)
#error the Stack owner takes the selection from its versioned request
#endif
#define K2RT_STACK_CAPTURE69 1
"""
            cpp.write_bytes(preamble+cpp.read_bytes())


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--groups"], ["--capture"]) or len(sys.argv)<3:
        raise SystemExit("usage: render.py ROOT NEW_OUTPUT [--groups|--capture]")
    render(Path(sys.argv[1]), Path(sys.argv[2]), groups=bool(sys.argv[3:]),capture=sys.argv[3:]==["--capture"])
