# SPDX-License-Identifier: Apache-2.0
"""Run the actual graph selector + native validator + Common against a deferred
marker FIFO. Reuse ROOTS56 graph fixtures. No accelerator, SDK or weights."""
from pathlib import Path
import sys
dense,q=map(Path,sys.argv[1:])
s=Path('test.cpp').read_text().split('int main(){')[0]
def once(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
def cut(s,l,r):return s[s.index(l):s.index(r,s.index(l))]
a=Path("activation-fragment.inc")
a.write_text(once(a.read_text(),'K2Bridge common;', '''K2Bridge common;
    kunlun::Kernel glu;size_t glu_calls=0,glu_elements=0;
    std::map<std::string,size_t> glu_phases;
    std::map<int,size_t> glu_rows;'''))
s=once(s,'GGML_OP_ROPE};','GGML_OP_ROPE,GGML_OP_GLU};')
s=once(s,'struct ggml_tensor{','''enum {GGML_MAX_SRC=4,GGML_TENSOR_FLAG_COMPUTE=1,GGML_TENSOR_FLAG_OUTPUT=2,
         GGML_TENSOR_FLAG_INPUT=4,GGML_TENSOR_FLAG_NO_FUSION=64};
struct ggml_tensor{int flags=GGML_TENSOR_FLAG_COMPUTE;''')
s=once(s,'*src[2]','*src[GGML_MAX_SRC]')
device=(q/'sim.cpp').read_text().split('static void test(')[0]
device=once(device,'struct CommonQ4Workspace{State* impl_;};',
            'struct CommonQ4Workspace{State* impl_;auto statistics()const{return impl_->stats;}};')
device+='\n#include "queue57.inc"\nusing Weight=CommonQ4Weight;\nstd::recursive_mutex& runtime_mutex(){return mutex;}\n}\n'
s=once(s,'enum class InputType{f32};','')
s=once(s,cut(s,'int& runtime_mutex()','struct Slot'),'}\n')
s=once(s,'struct K2Bridge {','#include "k2rt-branch.inc"\nstruct K2Bridge {Branch57 branch;')
s=once(s,'std::runtime_error("failure")','std::runtime_error(std::to_string(rc))')
s=once(s,'auto& s=weight.shape;', 'weight.k=2048;weight.n=width;weight.tag=i+1;auto s=weight.info();')
s=once(s,'s.n=s.np=width;s.scale_offset=width*1024;s.payload_bytes=width*1152;', '')
s=once(s,'#include "k2rt-group.inc"', '''#include "k2rt-group.inc"
const char* glu_reason(const ggml_tensor*){return "";}
size_t ggml_nelements(const ggml_tensor* t){return ggml_nbytes(t)/4;}
#include "k2rt-ffn57.inc"''')
c=(dense/'dense_q4.cpp').read_text()
n=(dense/'group56.inc').read_text()
out=device+'''#include "k2rt_ffn57.h"
constexpr int guard_bytes=256;
struct ScratchRoot{
    struct Range{uint64_t address,bytes;} range;
    uint64_t logical; bool published;
};
struct k2rt_dense_q4 {
    bool device_only=true;
    std::vector<int> weights;
    std::vector<ScratchRoot> roots;
    kunlun::CommonQ4Workspace* workspace=nullptr;
    struct {int failed=0,submissions=0;} info;
};
auto find_root(k2rt_dense_q4* ctx,k2rt_dense_root_v1 token){
    return token.owner==8 && token.id==9?ctx->roots.begin():ctx->roots.end();
}
bool owns(k2rt_dense_q4* c){return c;}
int live(k2rt_dense_q4* c){return c->info.failed;}
int failure(k2rt_dense_q4* c,int rc){return c->info.failed=rc;}
template<class F> int controlled(F f,k2rt_dense_q4*){return f();}
bool on(const char*){return false;}
namespace k2rt::ffn56::detail {bool policy(){return true;}}
''' + cut(c,'struct DeviceInterval','bool empty_span(')+cut(n,'static bool group_view56','int group56_impl(')
Path("connected.cpp").write_text(out+'\n#include "ffn57.inc"\n'+s+'\n#include "cases.inc"\n')
