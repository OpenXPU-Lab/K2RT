# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,os
d=Path(os.environ['VISIBLE57'])
src=Path('src/flash.inc')
s=src.read_text()
if hashlib.sha256(s.encode()).hexdigest()!='276a44d7731c2d28093c5cc7c250d4d9e95834d2fcf0fb8c0d53beae0b0c4c65':raise ValueError('Flash source')
def sub(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
sub('    Kernel::Impl tp_max;', '''    Kernel::Impl tp_max,visible57_scan,visible57_reduce;
    std::unique_ptr<Buffer> visible57_partial;
    size_t visible57_calls=0,visible57_half=0,visible57_rows=0,visible57_m1=0;''')
sub('for(auto *s:{&tp_max,','''if(visible57_calls)std::fprintf(stderr,"K2RT_KV57 pd=%d calls=%zu rows=%zu half=%zu m1=%zu scan=%zu reduce=%zu\\n",
            id,visible57_calls,visible57_rows,visible57_half,visible57_m1,visible57_calls,visible57_calls);
        for(auto *s:{&visible57_scan,&visible57_reduce,&tp_max,''')
sub('// A missing optional image', (d/'visible57.inc').read_text()+'\n// A missing optional image')
sub('    kernel.impl_->id=id;select(id);','''    const char *opt57=std::getenv("K2RT_KL1_KV57");
    const bool use57=id==0 && opt57 && !std::strcmp(opt57,"1");
    if(use57 && (defer || phase_mode || !p.has_mask || p.q.ne[1]>128 ||
        p.q.ne[3]!=1 || p.mask.ne[2]!=1 || p.mask.ne[3]!=1 || p.max_bias!=0 ||
        ((uintptr_t(mask)|uintptr_t(p.mask.nb[1]))&3)))return false;
    kernel.impl_->id=id;select(id);''')
sub('    bool max_cached=kv_max_prepare(','''    if(use57){
        visible57(s,id,k,v,mask,pk,pv,p);
        stage("kv_visible57");
    }else{
    bool max_cached=kv_max_prepare(''')
sub('        if(phase_mode==1){','    }\n        if(phase_mode==1){')
sub('for(auto *p:{s.config.get(),','for(auto *p:{s.visible57_partial.get(),s.config.get(),')
src.write_text(s)
