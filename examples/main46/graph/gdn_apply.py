# SPDX-License-Identifier: Apache-2.0
"""Patch only the reviewed MAIN46 graph. Keep cache moves in the graph."""
import sys
from pathlib import Path
from hashlib import sha256
src = Path(sys.argv[1]) / "src"
def load(path, digest):
    data = (src / path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(path)
    return data.decode()

def before(text, anchor, extra):
    if text.count(anchor) != 1:
        raise ValueError(anchor)
    return text.replace(anchor, extra + anchor)

h = load("moe-main41.h", "b169a89d1f681b997aa0d4098e8423ebe5df6a0496e3fa9c015a42560fe15ab8")
q = load("models/qwen4exp.cpp", "d98a9d4e8685882beef9f5e46db09865af204f6039d04b03108b437da2b7e748")
h = before(h, "    std::mutex mutex_;", """    using Gdn = int (*)(void *, uint32_t, uint32_t, const float *, const float *,
                        const float *, float *, float *, float *);
    Gdn gdn_ = nullptr;
""")
h = before(h, "        rows_ = nullptr;", "        gdn_ = nullptr;\n")
start = h.index("        prepare();", h.index("    void compute("))
end = h.index("        require(count", start)
h = before(h, "    void compute_head(", r"""
    void compute_gdn(uint32_t layer, uint32_t count, const float * x, const float * r,
                     const float * s, float * y, float * nr, float * ns) {
""" + h[start:end] + r"""        if (!gdn_) gdn_ = symbol<Gdn>("k2rt46_gdn_v1");
        const auto t0 = Clock::now();
        const int status = gdn_(session_, layer, count, x, r, s, y, nr, ns);
        std::fprintf(stderr, "K46 gdn_graph layer=%u rows=%u status=%d abi_us=%lld\n",
                     layer, count, status, elapsed_us(t0));
        require(status == 0, "GDN provider failed");
    }

""")
h = before(h, "inline void run_head(", r"""
constexpr int64_t nr46 = 3 * 8192;
constexpr int64_t ns46 = 128 * 128 * 32;
inline void run_gdn(ggml_tensor * dst, int ith, int nth, void * userdata) {
    if (ith) return;
    try {
        const auto id = reinterpret_cast<uintptr_t>(userdata);
        require(nth > 0 && id && id <= 40 && id % 4 && dst && dst->src[0], "GDN layer");
        const int64_t n = dst->src[0]->ne[1];
        require(n > 0 && n <= 4096 && host_contiguous(dst->src[0], GGML_TYPE_F32, width, n) &&
                host_contiguous(dst->src[1], GGML_TYPE_F32, nr46, 1) &&
                host_contiguous(dst->src[2], GGML_TYPE_F32, ns46, 1) &&
                host_contiguous(dst, GGML_TYPE_F32, width*n + nr46 + ns46, 1), "GDN shape");
        const auto input = [&](int i) { return static_cast<const float *>(dst->src[i]->data); };
        auto * y = static_cast<float *>(dst->data);
        auto * nr = y + width*n;
        runtime().compute_gdn(id-1, n, input(0), input(1), input(2), y, nr, nr + nr46);
    } catch (const std::exception & error) {
        const int rc = runtime().finish();
        GGML_ABORT("K2RT46 GDN close=%d %s", rc, error.what());
    }
}

""")
q = before(q, "    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);", r"""
    if (k2rt_main41::enabled() && mctx_cur && n_seqs == 1 && !cparams.training &&
            (!loras || loras->empty()) && !cparams.rs_replay && !cparams.n_rs_seq) {
        using namespace k2rt_main41;
        auto * r = mctx_cur->get_r_l(il);
        auto * s = mctx_cur->get_s_l(il);
        auto head = mctx_cur->get_head();
        GGML_ASSERT(r && s && r->ne[0] == nr46 && s->ne[0] == ns46 &&
                    r->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 &&
                    head < r->ne[1] && head < s->ne[1] && cur->ne[0] == 2048);
        auto * x = ggml_cont_2d(ctx0, cur, 2048, n_seq_tokens);
        ggml_tensor * args[] = {x, build_rs(inp, r, nr46, 1), build_rs(inp, s, ns46, 1)};
        const int64_t ny = 2048*n_seq_tokens;
        auto * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, ny+nr46+ns46, 1, 1, 1,
                                    args, 3, run_gdn, 1, reinterpret_cast<void *>(uintptr_t(il+1)));
        cb(out, "k2rt_gdn", il);
        // Reuse the cache's actual selected cell. No implicit cross-request device state.
        auto store = [&](ggml_tensor * cache, int64_t words, int64_t offset) {
            auto * next = ggml_view_1d(ctx0, out, words, offset*sizeof(float));
            auto * slot = ggml_view_2d(ctx0, cache, words, 1, cache->nb[1], head*cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, next, slot));
        };
        store(r, nr46, ny);
        store(s, ns46, ny + nr46);
        cur = ggml_view_2d(ctx0, out, 2048, n_seq_tokens, 2048*sizeof(float), 0);
        cb(cur, "linear_attn_out", il);
        return cur;
    }
    if (k2rt_main41::enabled()) {
        std::fprintf(stderr, "K46 gdn_cpu layer=%d seqs=%lld replay=%d\n",
                     il, (long long)n_seqs, int(cparams.rs_replay));
    }
""")
(src / "moe-main41.h").write_bytes(h.encode())
(src / "models/qwen4exp.cpp").write_bytes(q.encode())
