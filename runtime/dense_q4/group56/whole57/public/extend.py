# SPDX-License-Identifier: MIT
from pathlib import Path
import os
d=Path(os.environ['WHOLE57'])
src=Path('src/flash.inc')
s=src.read_text()
def change(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
change('struct FlashState {',(d/'scope.inc').read_text()+'''
struct FlashState {
    Block57 *bulk57=nullptr;
    size_t whole57_groups=0,whole57_slices=0;''')
change('if(visible57_calls)std::fprintf','''if(whole57_groups)std::fprintf(stderr,"K2RT_WHOLE57 pd=%d groups=%zu slices=%zu\\n",id,whole57_groups,whole57_slices);
        if(visible57_calls)std::fprintf''')
change('    if(use57 && (defer || phase_mode || !p.has_mask || p.q.ne[1]>128 ||','''    const char *whole_opt=std::getenv("K2RT_KL1_KV57_WHOLE");
    const bool whole=use57 && whole_opt && !std::strcmp(whole_opt,"1");
    if(use57 && (defer || phase_mode || !p.has_mask ||
        (p.q.ne[1]>128 && (!whole || !large_pp_enabled())) ||''')
change('    if(p.q.ne[1]>128 && large_pp_enabled()) {','''    if(s.bulk57 && (!whole || !s.bulk57->part(k,v,mask,p)))return false;
    if(p.q.ne[1]>128 && large_pp_enabled()) {
        Block57 batch{k,v,mask,p};
        Borrow57 scope(s.bulk57,whole?&batch:nullptr);''')
change('        return true;\n    }\n    bool profile=!defer','''        if(whole){
            require(batch.next==p.q.ne[1]);
            ++s.whole57_groups;
        }
        return true;
    }
    bool profile=!defer''')
change('        visible57(s,id,k,v,mask,pk,pv,p);','''        if(auto *batch=s.bulk57){
            bool first=batch->next==0;
            require(batch->consume(k,v,pk,pv,s.peaks->data(),p.q.ne[1]));
            if(first)visible57(s,id,k,v,batch->mask,pk,pv,batch->parent);
            ++s.whole57_slices;
        }else visible57(s,id,k,v,mask,pk,pv,p);''')
src.write_text(s)
