# SPDX-License-Identifier: Apache-2.0
"""Post-render edit of an isolated Stack output, before adding either caller."""
from pathlib import Path

HERE=Path(__file__).resolve().parent


def edit(src,a,b):
    if src.count(a)!=1:
        raise ValueError('MAIN66 anchor drift: '+a[:56])
    return src.replace(a,b)


def transform(src):
    # Keep the *entire* original validation, including live(), both ownership
    # paths, checked intervals, all Dense weights, and the patched root policy.
    sig='int run_device_impl(k2rt_dense_q4 * ctx, const k2rt_dense_weight_ref_v1 * ref, uint32_t rows,'
    first=src.index(sig)
    body=src.index(' {\n',first)
    call=src.index('    kunlun::common_q4_matmul(*ctx->workspace, 0, reinterpret_cast<void *>(output.begin)',body)
    checks=src[body+3:call]
    for token in ('live(ctx)','native->generation()','interval(*x','interval(*y',
                  'root_contains_or_disjoint(root,*y,output)','overlaps(input, other)'):
        if checks.count(token)!=1:
            raise ValueError('Dense validation drift '+token)
    if 'return root.published && !root.private_kv && s.base' not in src:
        raise ValueError('requires post-KV Dense')
    original=src[first:body]
    preflight=original.replace('run_device_impl','validate66')[:-1]+', Resolved66 &resolved)'
    src=edit(src,original+' {\n'+checks,'''struct Resolved66 {
    const kunlun::CommonQ4Weight *native;
    DeviceInterval input,output,weight;
};

'''+preflight+' {\n'+checks+'''    resolved={native,input,output,w};
    return K2RT_OK;
}

'''+original+''' {
    Resolved66 checked{};
    const int status=validate66(ctx,ref,rows,x,y,checked);
    if (status) return status;
    const auto &input=checked.input;
    const auto &output=checked.output;
    const auto *native=checked.native;
''')
    hook='struct __attribute__((visibility("hidden"))) k2rt_dense_q4 {'
    src=edit(src,hook,'''namespace k2rt66 {
enum class Role : uint32_t { qkv=1, gu=2 };
struct Counts {
    uint64_t attempts,declined,rejected,started,prepared,submitted,committed,failed;
};
struct State {
    uint64_t serial;
    bool busy,exposed;
    uint32_t failed_stage;
    int first_error;
    Counts lane[2][2];
};
}
'''+hook+'''
    k2rt66::State group66{};''')
    # Dense 1.1 has no corresponding workspace-return receipt.
    hook='        *out = ctx->workspace.get();'
    src=edit(src,hook,'        ctx->group66.exposed=true;\n'+hook)
    return edit(src,'#include "project60.inc"', '''namespace k2rt66 {
[[maybe_unused]] static int group(k2rt_dense_q4 *,Role,const k2rt_dense_weight_ref_v1 *,
                                  uint32_t,const k2rt_dense_span_v1 &,
                                  const k2rt_dense_span_v1 *,uint32_t &);
}
#include "project60.inc"
#include "group66.inc"''')


def apply(out):
    out=Path(out)
    cpp=out/'dense_q4.cpp'
    src=transform(cpp.read_text(encoding='utf8'))
    with (out/'group66.inc').open('xb') as f:
        f.write((HERE/'group66.inc').read_bytes())
    cpp.write_bytes(src.encode())


def mock(work):
    """After kl1/mock.py, before either C++ compile. No SDK required."""
    work=Path(work)
    header=work/'include/k2rt-ci-common.h'
    src=header.read_text(encoding='utf8')
    hook='    bool v7_ready() const;'
    src=edit(src,hook,hook+'''
    bool v7_super96() const { extern thread_local bool decline66; return decline66; }
    bool pp_w8_ready() const { return false; }
    bool pp_w4_ready() const { return false; }
    const void *w8_scales_data() const;''')
    # A small test-only interface, deliberately not the SDK ABI.
    hook='class CommonQ4Workspace {'
    src=edit(src,hook,'''struct CommonQ4ActivationStatistics {
    size_t prepare_calls{},prepared_matmuls{},prepared_chunks{},rejected_calls{};
};
'''+hook+'''
    CommonQ4ActivationStatistics a66{};
public:
    CommonQ4ActivationStatistics activation_statistics() const { return a66; }
    CommonQ4ActivationStatistics &mock66() { return a66; }
private:''')
    header.write_bytes(src.encode()+b'\n'+(HERE/'mock66.hpp').read_bytes())
    dense=work/'dense-mock.cpp'
    code=dense.read_text(encoding='utf8')
    hook='uint64_t generation; size_t uploads = 0;'
    code=edit(code,hook,hook+' float scale66[6144]{};')
    # The independent GGML CPU owner takes only the prefix of dense-mock.cpp.
    # Keep its unique SPDX anchor and share this include with both host tests.
    hook='struct CommonQ4Workspace::Impl {'
    code=edit(code,hook,'}\n#include "mock66.inc"\nnamespace kunlun {\n'+hook)
    with (work/'mock66.inc').open('xb') as f:
        f.write((HERE/'mock66.inc').read_bytes())
    dense.write_bytes(code.encode())
