#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Input 1: ggml/src/ggml-kunlun after K2RT bridge patch.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
gg=$(realpath -e "$1")
layer=$(realpath -e "$2")
root=$(realpath -e "$3")
cd "$(mktemp -d)"
python3 -IB - "$gg" "$d" <<'PY'
import sys
from pathlib import Path
from hashlib import sha256
g=Path(sys.argv[1])
a=(g/'q4-activation-share.inc').read_text()
s=(g/'ggml-kunlun.cpp').read_text()
b=(g/'k2rt-dispatch.inc').read_text()
def cut(s,l,r):
    if s.count(l)!=1: raise ValueError(l)
    return s[s.index(l):s.index(r,s.index(l))]
print('activation_source',sha256(a.encode()).hexdigest())
Path('activation-fragment.inc').write_text(
    cut(s,'struct ActivationShare {','bool pp_w8_neox_active')+
    'struct backend_context { int id=0; ActivationShare activation; K2Bridge common; };\n'+
    cut(a,'bool activation_share_enabled()', 'bool activation_matmul(')+
    cut(a,'struct ActivationGraphScope {','struct ActivationMatmulScope {')+
    cut(b,'static k2rt_dense_span_v1 k2_span(', '// No speculative retries.'))
d=Path(sys.argv[2])
s=(d/'../../graph/public/sim.cpp').read_text()
def change(old,new):
    global s
    if s.count(old)!=1:raise ValueError(old)
    s=s.replace(old,new)
change('struct K2Bridge {','''static k2rt_status via_root(k2rt_dense_q4* c,const k2rt_dense_group56* v,
                              const k2rt_group_roots56* p){
    assert(p && p->x.id==10 && p->x.owner==1 && p->y[0].id==20);
    assert(v->x.offset==64 && v->x.base==0x10000000 && v->y[0].offset==0x2000000);
    return run(c,v);
}
struct K2Bridge {
    struct {size_t capacity=0;} scratch;
    k2rt_dense_group56_api_v11 group_checked{{1,1,32,0,run},via_root};
    size_t group_attempts=0,group_misses=0,group_rx=0,group_ry=0,group_models=0;''')
change('struct Type {','struct K2Bridge;struct Type {K2Bridge* scratch=nullptr;')
change('struct Buffer { Type* type; void *base; size_t size; };',
       'struct Buffer { Type* type; void *base; size_t size;k2rt_dense_root_v1 scratch_root{};bool model_weights=false;};')
change('struct tensor_parts {','''struct Slot {
    kunlun::Weight* alias{}; bool original=false;struct {uint64_t id=0;} model;
    void operator=(kunlun::Weight* p){alias=p;}
    operator bool() const{return alias;}
    kunlun::Weight& operator*()const{return *alias;}
};
struct Model {
    static inline void* objects[4]{};
    int (*borrow_common)(const decltype(Slot::model)*,const void*,void**)=
       +[](const decltype(Slot::model)* t,const void* owner,void** r)->int{
          assert(owner==&kunlun::runtime_mutex() && t->id<=3 && !*r);
          *r=objects[t->id];return *r?0:1;
       };
};
Model& q4_model_api(){static Model m;return m;}
void q4_model_require(int rc,const char*){if(rc)throw std::runtime_error("model");}
struct tensor_parts {Buffer* model_owner{};''')
change('kunlun::Weight* common_weight[2]','Slot common_weight[2]')
change('    Fixture f(5632,1);',(d/'sim-extra.inc').read_text()+'\n    Fixture f(5632,1);')
change('assert(log56.size()==3&&!f.c.activation.input);','assert(log56.size()==3&&!f.c.activation.input&&f.c.common.duo_gu==2);')
Path('test.cpp').write_text(s)
PY
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I. -I"$layer" -I"$root/include" -I"$gg" test.cpp -o sim
./sim
