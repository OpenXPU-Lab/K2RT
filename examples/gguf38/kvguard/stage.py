#!/usr/bin/env python3
"""Apply the strict KV writer increment on the previously reviewed host overlay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory


FILE = "llama/ggml/src/ggml-kunlun/ggml-kunlun.cpp"
BASE_PIN = "7398cf7d800f62abad433c2fccc0635677c3f967db46d9a6ce6c3370d1a6448a"


def patch(value):
    def replace(before, after):
        nonlocal value
        if value.count(before) != 1:
            raise ValueError(f"expected one KV guard anchor {before!r}")
        value = value.replace(before, after, 1)

    replace("struct backend_context {\n", """struct Bridge38KVCount {
    std::uint64_t device = 0, tracked = 0, host_legacy = 0, index_read_bytes = 0, index_d2h_bytes = 0;
};
struct backend_context {
    std::map<std::string, Bridge38KVCount> bridge38_kv;
""")
    replace("void set_rows_legacy(ggml_tensor * dst) {", """void set_rows_legacy(backend_context * ctx, ggml_tensor * dst, const char * reason) {
    const auto mode=k2rt_bridge38::mode();
    if (mode==k2rt_bridge38::Mode::route) {
        k2rt_bridge38::reject(reason,dst->name,ctx->id);
    }""")
    replace("    if (!scatter.empty()) ggml_backend_tensor_set(dst,scatter.data(),0,scatter.size());\n}", """    if (!scatter.empty()) ggml_backend_tensor_set(dst,scatter.data(),0,scatter.size());
    if (mode!=k2rt_bridge38::Mode::off) ++ctx->bridge38_kv[k2rt_bridge38::phase()].host_legacy;
}""")
    replace("    if (!supported || (mode && std::strcmp(mode,\"legacy\") == 0)) { set_rows_legacy(dst); return; }\n"
            "    std::vector<char> indices(ggml_nbytes(idx));",
            """    const auto bridge_mode=k2rt_bridge38::mode();
    if (!supported || (mode && std::strcmp(mode,"legacy") == 0)) {
        const char * reason=!supported ? (alias ? "kv_payload_alias" : "kv_payload_layout") : "kv_payload_legacy_forced";
        set_rows_legacy(ctx,dst,reason);
        return;
    }
    const auto * index_buffer=buffer_of(idx);
    if (bridge_mode==k2rt_bridge38::Mode::route) {
        for (const auto * view : {static_cast<const ggml_tensor *>(dst),src,idx}) {
            const auto * owner=buffer_of(view);
            if (!owner || owner->type->id!=ctx->id || owner->type->split) {
                k2rt_bridge38::reject("kv_foreign_owner",dst->name,ctx->id);
            }
        }
    }
    std::vector<char> indices(ggml_nbytes(idx));""")
    replace("        if (std::adjacent_find(targets.begin(),targets.end()) != targets.end()) { set_rows_legacy(dst); return; }",
            """        if (std::adjacent_find(targets.begin(),targets.end()) != targets.end()) {
            set_rows_legacy(ctx,dst,"kv_payload_duplicate_indices");
            return;
        }""")
    replace("    if(tracked)return;\n    bool ok=kunlun::set_rows_f16(ctx->kv,ctx->id,dst->data,ggml_nbytes(dst),src->data,ggml_nbytes(src),idx->data,ggml_nbytes(idx),p);\n"
            "    if (!ok) GGML_ABORT(\"SET_ROWS %s device index validation failed on PD%d\",dst->name,ctx->id);",
            """    if (!tracked && !kunlun::set_rows_f16(ctx->kv,ctx->id,dst->data,ggml_nbytes(dst),src->data,ggml_nbytes(src),idx->data,ggml_nbytes(idx),p)) {
        GGML_ABORT("SET_ROWS %s device index validation failed on PD%d",dst->name,ctx->id);
    }
    if (bridge_mode!=k2rt_bridge38::Mode::off) {
        auto & counts=ctx->bridge38_kv[k2rt_bridge38::phase()];
        ++counts.device;
        counts.tracked+=tracked;
        counts.index_read_bytes+=indices.size();
        if (index_buffer) counts.index_d2h_bytes+=indices.size();
    }""")
    replace("        delete c; delete b;\n", """        for (const auto & entry : c->bridge38_kv) {
            const auto & counts=entry.second;
            std::fprintf(stderr,"K2RT38_KV phase=%s pd=%d device=%llu tracked=%llu host_legacy=%llu index_read_bytes=%llu index_d2h_bytes=%llu\\n",
                entry.first.c_str(),c->id,(unsigned long long)counts.device,(unsigned long long)counts.tracked,
                (unsigned long long)counts.host_legacy,(unsigned long long)counts.index_read_bytes,(unsigned long long)counts.index_d2h_bytes);
        }
        delete c; delete b;
""")
    return value


def stage(base, out):
    base = base.resolve(strict=True)
    out = out.resolve()
    if out.exists() or base in out.parents or out in base.parents:
        raise ValueError("fresh independent output directory required")
    manifest_raw = (base / "stage.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest["schema"] != "k2rt.main38.community-bridge.v1" or manifest["files"][FILE] != BASE_PIN:
        raise ValueError("base bridge manifest differs")
    for name, expected in manifest["files"].items():
        if sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"base manifest file differs: {name}")
    updated = patch((base / FILE).read_text(encoding="utf-8")).encode("utf-8")
    manifest["schema"] = "k2rt.main38.community-bridge-kvguard.v1"
    manifest["parent_stage_sha256"] = sha256(manifest_raw).hexdigest()
    manifest["files"][FILE] = sha256(updated).hexdigest()
    copytree(base, out, symlinks=True, ignore=ignore_patterns(".git"))
    (out / FILE).write_bytes(updated)
    (out / "stage.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(manifest["files"][FILE])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Parent of the two original upstream source trees")
    source.add_argument("--base", type=Path, help="Previously staged bridge tree")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.base is not None:
        stage(args.base, args.out)
        return
    original = args.source.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or original in out.parents or out in original.parents:
        raise ValueError("destination must be fresh and outside the source export")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="b38-", dir=out.parent) as scratch:
        base = Path(scratch) / "b"
        subprocess.run([sys.executable, "-IB", str(Path(__file__).resolve().parents[1] / "stage.py"),
                        "--source", str(original), "--out", str(base)], check=True, stdout=subprocess.DEVNULL)
        stage(base, out)


if __name__ == "__main__":
    main()
