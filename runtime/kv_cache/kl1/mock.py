# SPDX-License-Identifier: Apache-2.0
"""Prepare CPU stand-ins for the original Dense backend and the row writer."""
from pathlib import Path
import sys


def edit(text, a, b):
    if text.count(a) != 1:
        raise ValueError("test hook drift " + a[:30])
    return text.replace(a, b)


def prepare(root, work, *, groups=False, capture=False):
    if capture and not groups:
        raise ValueError("capture requires grouped execution")
    common = work / "include/k2rt-ci-common.h"
    common.write_text(edit(common.read_text(encoding="utf-8"), "    bool v7_ready() const;",
                           "    bool v7_ready() const;\n    bool pp_w8_neox() const { return false; }"), encoding="utf-8")
    inc = work / "include/kunlun/k200.h"
    with inc.open("a", encoding="utf-8") as fp:
        fp.write("""
namespace kunlun {
enum class ElementwiseOp { add=0,multiply=1,silu=2,rms_norm=3,scale=4,rms_norm_mul=5 };
struct SwiGLULayout {
    int width, rows, gate_stride, up_stride, output_stride;
    InputType type;
};
void elementwise(Kernel &,int,void *,const void *,const void *,int,int,int,ElementwiseOp,float);
bool swiglu(Kernel &,int,void *,size_t,const void *,size_t,const void *,size_t,const SwiGLULayout &);
struct Rope4Layout {
    Tensor4Layout x{},y{};
    int n_dims{}, mode{}, n_offs{};
    float freq_base{},freq_scale{},attn_factor{};
};
const char *attention_rope_reason(const Rope4Layout &);
bool attention_rope(Kernel &,int,void *,size_t,const void *,size_t,const int32_t *,size_t,const Rope4Layout &);
struct SetRowsLayout {
    int width, rows, dim2, dim3;
    int source_stride[4], destination_stride[3], index_stride[3], index_extent[2];
    int source_bytes, index_bytes, destination_rows;
    int cache_features, cache_tokens, cache_stride;
};
void select(int);
bool set_rows_f16(Kernel &, int, void *, size_t, const void *, size_t, const void *, size_t, const SetRowsLayout &);
}
""")
    old = (root / "runtime/dense_q4/flash/direct-test.inc").read_text(encoding="utf-8")
    old = edit(old, "namespace kunlun {", '#include "kv-mock.inc"\nnamespace kunlun {')
    old = edit(old, "    assert(f.mask.nb[1]==576", "    if (!observing) assert(f.mask.nb[1]==576")
    old = edit(old, "    std::fill_n(static_cast<float *>(y),yb/4,3.0f);",
               """    if (observing) observe(k,v,mask,y,f);
    else std::fill_n(static_cast<float *>(y),yb/4,3.0f);""")
    old = edit(old, "if (flash_fault!=3) ++s.calls;", "if (flash_fault!=3) s.calls+=(f.q.ne[1]+127)/128;")
    old = edit(old, "s.block=256;", "s.block=std::min(512,f.k.ne[1]);")
    old = edit(old, "int main() {", """#include "session-test.inc"
#include "project-test.inc"
#include "block-test.inc"
#include "stack-test.inc"
extern "C" int check_block_plan();
extern "C" int check_stack_plan();
int main(int argc,char **argv) {
    if (argc==2 && std::strcmp(argv[1],"block")==0) return check_block_plan();
    if (argc==2 && std::strcmp(argv[1],"stack")==0) return check_stack_plan();
    assert(argc==1);
    setenv("K2RT_KL1_TG58","0",1);""")
    old = edit(old, "    test_sticky();", "    test_sticky();\n    test_sessions();\n    test_projects();\n    test_blocks();\n    test_stack();")
    dense = work / "dense-mock.cpp"
    # Change what the actual packed object reports independently of the environment.
    code = edit(dense.read_text(encoding="utf-8"), "bool fail_graph = false;",
                "bool fail_graph = false;\nunsigned fail_projection=0;\nstd::vector<int> projected_rows;")
    code = edit(code, "bool CommonQ4Weight::v7_wave102() const { return impl_->uploads && impl_->k >= 4096; }",
                """int wave_fault=0;
bool CommonQ4Weight::v7_wave102() const {
    return impl_->uploads && (wave_fault==1 || (impl_->k>=4096 && wave_fault!=2));
}""")
    code = edit(code, "bool CommonQ4Weight::v7_wave60() const { return false; }",
                "bool CommonQ4Weight::v7_wave60() const { return wave_fault==3; }")
    code = edit(code, '    if (fail_graph) throw', """    if (fail_projection || !projected_rows.empty()) {
        projected_rows.push_back(rows);
        if (fail_projection==projected_rows.size()-1) throw std::runtime_error("failed projection");
    }
    if (fail_graph) throw""")
    # Simulate a binding constructed under a different placement. The
    # storage and generation stay fixed when the current plan shrinks.
    code = edit(code, 'size_t common_q4_size(int k, int n, const char *) { return size_t(k / 32) * n * 18 + 256; }',
                """int smaller_plan_n68=0;
size_t common_q4_size(int k, int n, const char *) {
    return size_t(k / 32) * n * 18 + (n==smaller_plan_n68 ? 0 : 256);
}""")
    dense.write_text(code,encoding="utf-8")
    if groups:
        import runpy
        runpy.run_path(str(Path(__file__).with_name("group66.py")))["mock"](work)
        old = edit(old, '#include "stack-test.inc"', '#include "stack-test.inc"\n#include "program-test.inc"')
        old = edit(old, '    test_stack();', '    test_stack();\n    test_groups66();')
        if capture:
            runpy.run_path(str(Path(__file__).with_name("mock70.py")))["apply"](work)
            old = edit(old, '#include "program-test.inc"', '#include "program-test.inc"\n#include "capture-test.inc"')
            old = edit(old, '    test_groups66();', '    test_groups66();\n    test_capture70();')
            # Faults are scoped to the exact two host transfer endpoints.
            # Include the case where copy wrote bytes before reporting failure.
            dense_source=dense.read_text(encoding="utf-8")
            dense_source=edit(dense_source,"unsigned copies = 0;","""unsigned copies = 0;
void *io_input71=nullptr, *io_output71=nullptr;
unsigned io_up71=0,io_down71=0,fault_io71=0,fail_wait71=0;""")
            dense_source=edit(dense_source,"int wait() { return xpu_wait(nullptr); }",
                              """int wait() {
    if (fail_wait71) {fail_wait71=0;return 72;}
    return xpu_wait(nullptr);
}""")
            dense_source=edit(dense_source,"    std::memcpy(d, s, bytes);","""    std::memcpy(d, s, bytes);
    const bool up71=io_input71 && d==io_input71 && kind==host_to_device;
    const bool down71=io_output71 && s==io_output71 && kind==device_to_host;
    if (up71) ++io_up71;
    if (down71) ++io_down71;
    if ((up71 && (fault_io71==1 || fault_io71==2)) ||
        (down71 && fault_io71>=3 && fault_io71<=5)) {
        const auto issue=fault_io71;
        fault_io71=0;
        if (issue==1 || issue==3) return 71;
        if (issue==5) {
            const uint32_t bad=0x7fc00000u;
            std::memcpy(static_cast<uint8_t*>(d)+bytes-4,&bad,4);
        } else fail_wait71=1;
    }""")
            dense.write_text(dense_source,encoding="utf-8")
            old = edit(old, '#include "capture-test.inc"', '#include "capture-test.inc"\n#include "io71-test.inc"')
            old = edit(old, '    test_capture70();', '    test_capture70();\n    test_io71();')
    (work / "direct-test.inc").write_text(old, encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--groups"], ["--capture"]) or len(sys.argv)<3:
        raise SystemExit("usage: mock.py ROOT WORK [--groups|--capture]")
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), groups=bool(sys.argv[3:]),capture=sys.argv[3:]==["--capture"])
